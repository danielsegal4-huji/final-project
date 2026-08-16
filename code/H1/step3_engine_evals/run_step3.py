"""Runs step 3 of the H1 pipeline: engine-evaluation features.

Runs the four scripts below in order, skipping any that already finished.

    build_eval_lookup.py     stream the 21 GB eval database once -> the lookup
    build_eval_features.py   -> the per-ply evaluation sequences
    train_eval_by_n.py       models per N and variant -> results/H1/
    plot_eval_vs_tokens.py   -> the three-approach comparison figure

This step needs two things step 1 and step 2 do not: step 1's labeled game
table, and the Lichess evaluation database, which is a separate 21 GB download
described in code/dataset/README.md. The database is streamed, never unpacked.

build_eval_lookup.py is by far the longest stage here, since it reads the whole
compressed file. It writes a checkpoint every 80 million records and deletes it
on success, so a leftover checkpoint means an earlier run was interrupted; the
runner treats that as a reason to run the stage again rather than trust a
partial lookup. Everything after it reads the small lookup file instead, so the
21 GB download is only ever streamed once.

measure_eval_coverage.py is not part of this runner. It samples games and
streams the whole database to report how much of the opening the database
covers, which takes about 40 minutes and answers a question already answered:
results/H1/eval_coverage_by_ply.csv holds the numbers. Run it directly to redo
it.

Run:  python run_step3.py
      python run_step3.py --list      show what would run and why
      python run_step3.py --force     re-run everything
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402
import runner  # noqa: E402

ART = paths.ARTIFACTS
CHECKPOINT = ART / "eval_lookup_checkpoint.parquet"

STAGES = [
    runner.Stage(
        name="lookup",
        script=str(HERE / "build_eval_lookup.py"),
        outputs=[ART / "eval_lookup.parquet", ART / "eval_lookup_summary.json"],
        params=runner.read_constants(HERE / "build_eval_lookup.py", ["MAX_PLIES"]),
        note="reads the whole 21 GB database, hours rather than minutes",
    ),
    runner.Stage(
        name="features",
        script=str(HERE / "build_eval_features.py"),
        outputs=[ART / "eval_features.npz"],
        params=runner.read_constants(HERE / "build_eval_features.py", ["MAX_PLIES"]),
    ),
    runner.Stage(
        name="train",
        script=str(HERE / "train_eval_by_n.py"),
        outputs=[
            paths.RESULTS / "eval_metrics_by_n.csv",
            paths.RESULTS / "eval_evaluation_summary.json",
        ],
        params=runner.read_constants(
            HERE / "train_eval_by_n.py", ["N_GRID", "RANDOM_STATE"]
        ),
        note="trains both models across both variants, about an hour",
    ),
    runner.Stage(
        name="plot",
        script=str(HERE / "plot_eval_vs_tokens.py"),
        outputs=[paths.FIGURES / "h1_eval_vs_tokens_accuracy_vs_n.png"],
    ),
]


def preflight():
    if not paths.TOKENS_PARQUET.exists():
        return (
            f"Step 1 has not produced the labeled game table yet.\n"
            f"Run step 1 first:  cd ../step1_move_tokens && python run_step1.py"
        )
    if not paths.EVAL_ZST.exists():
        return (
            f"The evaluation database is not at {paths.EVAL_ZST}.\n"
            f"It is a separate 21 GB download, see code/dataset/README.md, or "
            f"set CHESS_EVAL_DIR to the folder holding it.\n"
            f"Steps 1 and 2 do not need it."
        )
    if CHECKPOINT.exists():
        # The lookup deletes this on success, so its presence means the last
        # attempt stopped early and the lookup on disk may be incomplete.
        print(f"Note: {CHECKPOINT.name} is present, so an earlier lookup run was "
              f"interrupted. That stage will run again.\n")
        runner.clear_stamp(STAGES[0])
    return None


if __name__ == "__main__":
    raise SystemExit(
        runner.run_all("Step 3: engine-evaluation features", STAGES, preflight)
    )
