"""Shared machinery for the three step runners.

Each step has a run_stepN.py that lists its stages in order and calls run_all
below. A stage is one of the pipeline scripts plus the files it is expected to
produce and the settings that define what it produces.

The point of the completion markers is that a file existing on disk does not
mean the script that writes it ever finished. Several stages here stream their
output over many minutes: build_labeled_move_tokens.py opens a parquet writer
and appends to it in a loop, so an interrupted run leaves a real parquet file
holding only the games it got through. Skipping that file because it exists
would train every later stage on a truncated dataset and report numbers that
look fine and are wrong.

So a stage is skipped only when a marker under the hypothesis' own artifacts
folder, artifacts/H1/.stamps/<name>.json here, says it finished:
the marker is written after the script exits successfully, and it records the
settings and the output sizes at that moment. If the settings in the script no
longer match the ones in the marker, the stage is stale and runs again, which
is what catches the case where someone edits MAX_PLIES and re-runs.

What this does not do is verify the bytes. The recorded sizes catch a truncated
or replaced file, but nothing here checksums gigabytes of parquet - that would
cost more than re-running the stage it is trying to skip. A marker means the
script finished and the outputs are the size they were then.
"""

import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import paths

STAMP_DIR = paths.ARTIFACTS / ".stamps"


class Stage:
    """One script in a step, with its outputs and the settings behind them."""

    def __init__(self, name, script, outputs, params=None, note=None):
        self.name = name
        self.script = script
        self.outputs = list(outputs)
        self.params = params or {}
        self.note = note


def read_constants(script_path, names):
    """Read simple top-level constants out of a script without importing it.

    Importing would run the module and pull in its dependencies, which is far
    more than is needed to compare a handful of numbers, so the assignments are
    read as text instead. Only literals are supported, which is all these
    scripts use for the settings that matter.
    """
    text = Path(script_path).read_text(encoding="utf-8")
    found = {}
    for name in names:
        match = re.search(rf"^{name}\s*=\s*(.+?)\s*(?:#.*)?$", text, flags=re.M)
        if not match:
            continue
        try:
            found[name] = json.loads(match.group(1).replace("_", ""))
        except (ValueError, TypeError):
            try:
                found[name] = eval(match.group(1), {"__builtins__": {}})  # noqa: S307
            except Exception:
                found[name] = match.group(1)
    return found


def stamp_path(name):
    return STAMP_DIR / f"{name}.json"


def output_state(outputs):
    """Size of each output that exists, keyed by name."""
    return {p.name: p.stat().st_size for p in outputs if p.exists()}


def stage_status(stage):
    """Decide whether a stage can be skipped, and say why if it cannot."""
    marker = stamp_path(stage.name)
    if not marker.exists():
        missing = [p for p in stage.outputs if not p.exists()]
        if not missing and stage.outputs:
            return "unmarked", ("outputs are present but no completion marker is, "
                                "so an earlier run may have been interrupted")
        return "missing", "not run yet"

    try:
        recorded = json.loads(marker.read_text(encoding="utf-8"))
    except ValueError:
        return "missing", "completion marker is unreadable"

    gone = [p.name for p in stage.outputs if not p.exists()]
    if gone:
        return "missing", f"output missing since it was marked done: {', '.join(gone)}"

    if recorded.get("params") != stage.params:
        before = recorded.get("params", {})
        changed = [k for k in set(before) | set(stage.params)
                   if before.get(k) != stage.params.get(k)]
        return "stale", f"settings changed since the last run: {', '.join(sorted(changed))}"

    now = output_state(stage.outputs)
    then = recorded.get("outputs", {})
    resized = [k for k in now if k in then and now[k] != then[k]]
    if resized:
        return "stale", f"output changed size since it was marked done: {', '.join(resized)}"

    return "done", recorded.get("finished_at", "")


def write_stamp(stage, seconds):
    STAMP_DIR.mkdir(parents=True, exist_ok=True)
    stamp_path(stage.name).write_text(
        json.dumps(
            {
                "stage": stage.name,
                "script": Path(stage.script).name,
                "finished_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ"),
                "elapsed_seconds": round(seconds, 1),
                "params": stage.params,
                "outputs": output_state(stage.outputs),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def clear_stamp(stage):
    marker = stamp_path(stage.name)
    if marker.exists():
        marker.unlink()


def run_all(step_title, stages, preflight=None):
    """Run the stages of one step in order, skipping the ones already done."""
    parser = argparse.ArgumentParser(description=step_title)
    parser.add_argument("--force", action="store_true",
                        help="re-run every stage even if it is marked done")
    parser.add_argument("--only", metavar="STAGE",
                        help="run just this stage (see --list for the names)")
    parser.add_argument("--list", action="store_true",
                        help="show the stages and their status, run nothing")
    args = parser.parse_args()

    selected = stages
    if args.only:
        selected = [s for s in stages if s.name == args.only]
        if not selected:
            names = ", ".join(s.name for s in stages)
            raise SystemExit(f"No stage called '{args.only}'. Stages: {names}")

    if args.list:
        print(step_title)
        for stage in stages:
            status, detail = stage_status(stage)
            line = f"  {stage.name:<14} {status:<9} {Path(stage.script).name}"
            print(f"{line}\n{'':<17}{detail}" if detail else line)
        return 0

    if preflight:
        problem = preflight()
        if problem:
            print(f"{step_title}\n\n{problem}")
            return 1

    paths.ensure_dirs()
    print(step_title)
    started = time.time()
    ran = skipped = 0

    for number, stage in enumerate(selected, 1):
        prefix = f"  [{number}/{len(selected)}] {stage.name}"
        status, detail = stage_status(stage)

        if status == "done" and not args.force:
            print(f"{prefix}: done {detail}, skipping")
            skipped += 1
            continue
        if status in ("unmarked", "stale"):
            print(f"{prefix}: re-running - {detail}")
        elif args.force and status == "done":
            print(f"{prefix}: forced")

        if stage.note:
            print(f"{'':<{len(prefix) - len(stage.name) - 1}} {stage.note}")

        # A stage that is about to re-run must not keep a marker claiming it
        # finished, in case it is interrupted again.
        clear_stamp(stage)

        t0 = time.time()
        result = subprocess.run([sys.executable, "-u", stage.script],
                                cwd=str(Path(stage.script).resolve().parent))
        elapsed = time.time() - t0

        if result.returncode != 0:
            print(f"\n{stage.script} failed with exit code {result.returncode}. "
                  f"Nothing after it was run, and the stage is left unmarked so "
                  f"the next run repeats it.")
            return result.returncode

        write_stamp(stage, elapsed)
        print(f"{prefix}: finished in {_duration(elapsed)}")
        ran += 1

    total = time.time() - started
    print(f"\n{step_title}: {ran} run, {skipped} skipped, {_duration(total)} total")
    return 0


def _duration(seconds):
    if seconds < 90:
        return f"{seconds:.0f}s"
    return f"{seconds / 60:.1f} min"
