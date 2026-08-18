"""H3 robustness: is the burn effect really just opening familiarity?

The rival explanation: a player who knows the line plays it quickly AND plays it
well, so speed is a symptom of preparation and preparation is what wins. If that
is the whole story, then inside a line that EVERYONE knows, burning clock should
stop predicting the result -- there is no familiarity left to vary.

The clock account predicts the opposite: running out of time is running out of
time, whatever line you are in, so the effect should survive inside common lines.

"Familiarity" is measured from the corpus itself rather than from opening names:
the frequency of a game's exact first-10-ply move sequence across all 1M games.
A line played by tens of thousands of people is one nearly everyone has seen; a
one-off sequence is not. This deliberately avoids the ECO/Opening columns, which
belong to H2.

Outputs: results/H3/familiarity_check.csv / .json
"""
from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import h3lib, paths  # noqa: E402

N = h3lib.N_PRIMARY
COL = f"burn_diff_{N}"
COMMENT_RE = re.compile(r"\{[^}]*\}")
MOVENUM_RE = re.compile(r"^\d+\.(\.\.)?$")
RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}


def prefix_of(moves: str) -> str:
    """First N plies as SAN, annotations stripped -- the same cleaning H1 uses."""
    toks = []
    for t in COMMENT_RE.sub(" ", str(moves)).split():
        if MOVENUM_RE.match(t) or t in RESULTS:
            continue
        toks.append(t)
        if len(toks) >= N:
            break
    return " ".join(toks)


def main() -> None:
    paths.ensure_dirs()
    t0 = time.time()
    cache = paths.ARTIFACTS / "line_frequency.csv.gz"
    if cache.exists():
        freq = pd.read_csv(cache)
        print(f"  reusing cached line frequencies ({len(freq):,} games)", flush=True)
        return _analyse(freq, t0)

    # Pass 1: how common is each opening line, across the WHOLE file.
    counts: Counter[str] = Counter()
    for chunk in pd.read_csv(paths.GAMES_CSV, chunksize=100_000, dtype=str, usecols=["Moves"]):
        counts.update(prefix_of(m) for m in chunk["Moves"].fillna(""))
    print(f"  pass 1: {len(counts):,} distinct {N}-ply lines ({time.time()-t0:.0f}s)", flush=True)

    # Pass 2: attach each analysed game's line frequency.
    ids, prefs = [], []
    for chunk in pd.read_csv(paths.GAMES_CSV, chunksize=100_000, dtype=str, usecols=["Site", "Moves"]):
        ids.extend(chunk["Site"].fillna("").str.rsplit("/", n=1).str[-1])
        prefs.extend(prefix_of(m) for m in chunk["Moves"].fillna(""))
    freq = pd.DataFrame({"game_id": ids, "line_freq": [counts[p] for p in prefs]})
    freq.to_csv(cache, index=False, compression="gzip")
    print(f"  pass 2 done ({time.time()-t0:.0f}s)", flush=True)
    return _analyse(freq, t0)


def _analyse(freq: pd.DataFrame, t0: float) -> None:

    df = h3lib.load().merge(freq, on="game_id", how="left")
    df = df[df.line_freq.notna()]
    hold = df[~df.is_fit]
    fit = df[df.is_fit]

    rows = {}
    for speed in h3lib.PRIMARY_SPEEDS:
        f_s, h_s = fit[fit.tc_class == speed], hold[hold.tc_class == speed]
        edges = h3lib.quintile_edges(f_s[COL].to_numpy())
        # Terciles of line popularity within this speed class, so every group is
        # populated. At 10 plies most sequences are near-unique, so absolute
        # thresholds do not work -- relative popularity is the usable measure.
        lo_c, hi_c = h_s.line_freq.quantile([1/3, 2/3])
        for label, mask in [("MOST-played third of lines", h_s.line_freq >= hi_c),
                            ("middle third", (h_s.line_freq >= lo_c) & (h_s.line_freq < hi_c)),
                            ("RAREST third of lines", h_s.line_freq < lo_c)]:
            s = h_s[mask]
            if len(s) < 2000:
                continue
            q = h3lib.assign_quintile(s[COL].to_numpy(), edges)
            y = s.white_won.to_numpy().astype(float)
            if (q == 0).sum() < 200 or (q == 4).sum() < 200:
                continue
            lo, hi = h3lib.bootstrap_ci(
                np.column_stack([q, y]),
                lambda r: (r[r[:, 0] == 4][:, 1].mean() - r[r[:, 0] == 0][:, 1].mean()))
            rows[f"{speed} | {label}"] = {
                "n": int(len(s)),
                "q1": float(y[q == 0].mean()), "q5": float(y[q == 4].mean()),
                "spread_pp": float(100 * (y[q == 4].mean() - y[q == 0].mean())),
                "ci95_pp": [100 * lo, 100 * hi],
                "median_line_freq": float(s.line_freq.median()),
                "mean_burn_tot": float(s[f"burn_tot_{N}"].mean()),
            }

    # Does familiarity actually predict speed at all?
    r = float(np.corrcoef(np.log10(hold.line_freq + 1), hold[f"burn_tot_{N}"])[0, 1])

    out = {"n_plies": N, "corr_log_line_freq_vs_total_burn": r, "by_group": rows}
    (paths.RESULTS / "familiarity_check.json").write_text(json.dumps(out, indent=2) + "\n")
    pd.DataFrame(rows).T.to_csv(paths.RESULTS / "familiarity_check.csv")

    print(f"\n  correlation(log line frequency, total opening burn) = {r:+.4f}")
    print("  (negative would mean: the more common the line, the less time players spend)\n")
    for k, v in rows.items():
        print(f"  {k:36s} n={v['n']:7,}  spread={v['spread_pp']:+6.2f} pp  "
              f"CI=[{v['ci95_pp'][0]:+6.2f}, {v['ci95_pp'][1]:+6.2f}]  burn={v['mean_burn_tot']:.3f}")
    print(f"\n  elapsed {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
