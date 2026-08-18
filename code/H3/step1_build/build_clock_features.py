"""H3 step 1: turn the raw movetext into one tidy row of clock features per game.

Reads data/lichess_full_1M.csv ONCE, read-only, in chunks. For every game that
survives the population filters it derives how much of its own clock each side
spent over the opening, for several definitions of "the opening", and writes a
single compressed table that every later H3 script reads.

Two conventions worth stating, because both are defensible-out-loud choices:

  * Think time per move = previous clock (same player) - current clock +
    increment. Clocks are absolute time REMAINING after each ply.

  * The FIRST move of each side is excluded. The clock reading after move 1 is
    the base time in a large share of games, so move 1's think time is not
    reliably measurable. Excluding it is the conservative choice: it can only
    weaken a measured effect, never manufacture one.

Burn is expressed as a FRACTION OF BASE TIME, not seconds, because five seconds
is trivial in 600+0 and decisive in 60+0. Normalising is what lets one axis be
shared across time controls.

Outputs: artifacts/H3/h3_clock_features.csv.gz
         results/H3/filter_attrition.csv   (every game dropped, and why)
"""
from __future__ import annotations

import hashlib
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths  # noqa: E402

CHUNK = 50_000
USE_COLS = ["Site", "Result", "WhiteElo", "BlackElo", "TimeControl", "Termination", "Moves"]

# Opening definitions to build, in plies. N plies = N/2 moves per side.
N_GRID = [4, 6, 10, 16, 20]

EVEN_ELO_WINDOW = 70      # matched to H1's EVEN_ELO_WINDOW so B3 is like-for-like
FIT_FRACTION = 0.70       # deterministic hash split, no stored list

CLK_RE = re.compile(r"\[%clk (\d+):(\d\d):(\d\d)\]")

RATING_EDGES = [0, 1200, 1400, 1600, 1800, 2000, 2200, 10_000]
RATING_LABELS = ["<1200", "1200-1399", "1400-1599", "1600-1799",
                 "1800-1999", "2000-2199", "2200+"]


def speed_class(base: int, inc: int) -> str:
    """Lichess speed classes: estimated duration = base + 40 * increment."""
    est = base + 40 * inc
    if est < 30:
        return "UltraBullet"
    if est < 180:
        return "Bullet"
    if est < 480:
        return "Blitz"
    if est < 1500:
        return "Rapid"
    return "Classical"


def in_fit_half(game_id: str) -> bool:
    """Deterministic 70/30 split on game ID.

    Same idiom as code/dataset/build_full_database.py -- reproducible with no
    stored list -- but a different salt, so this split is independent of the
    train/test bucket rule that selected the 1M sample in the first place.
    """
    h = hashlib.md5(("h3split:" + game_id).encode("utf-8")).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF < FIT_FRACTION


def outcome_four(result: str, termination: str) -> str:
    """The competing-risks outcome: who won, and by which channel.

    Termination is a CONSEQUENCE of how the clock was spent, so it must never
    become a conditioning variable. Folding it into the outcome instead keeps
    the later decomposition free of collider bias.
    """
    if termination == "Normal":
        return "white_board" if result == "1-0" else "black_board"
    if termination == "Time forfeit":
        return "white_flag" if result == "1-0" else "black_flag"
    return "other"


def build() -> None:
    paths.ensure_dirs()
    t0 = time.time()
    drop = Counter()
    kept_rows: list[tuple] = []
    max_m = max(N_GRID) // 2

    reader = pd.read_csv(paths.GAMES_CSV, chunksize=CHUNK, dtype=str,
                         usecols=USE_COLS, low_memory=False)

    total = 0
    for chunk in reader:
        total += len(chunk)
        for site, result, we, be, tc, term, moves in chunk.itertuples(index=False):
            # --- filter 1: decisive result (the label is "who won") ---
            if result not in ("1-0", "0-1"):
                drop["draw_or_unfinished"] += 1
                continue

            # --- filter 2: even ratings, matched to H1 ---
            try:
                wel, bel = int(we), int(be)
            except (TypeError, ValueError):
                drop["unparseable_elo"] += 1
                continue
            if abs(wel - bel) > EVEN_ELO_WINDOW:
                drop["rating_gap_over_70"] += 1
                continue

            # --- filter 3: a real clock, so Correspondence is excluded here ---
            tc = str(tc)
            if "+" not in tc:
                drop["no_parseable_timecontrol"] += 1
                continue
            base_s, inc_s = tc.split("+", 1)
            try:
                base, inc = int(base_s), int(inc_s)
            except ValueError:
                drop["no_parseable_timecontrol"] += 1
                continue
            if base <= 0:
                drop["zero_base_time"] += 1
                continue

            # --- filter 4: enough plies carrying a clock ---
            cl = [int(h) * 3600 + int(m) * 60 + int(s)
                  for h, m, s in CLK_RE.findall(str(moves))]
            w, b = cl[0::2], cl[1::2]
            if len(w) < max_m + 1 or len(b) < max_m + 1:
                drop["too_few_plies_with_clock"] += 1
                continue

            # --- think times, increment-corrected, move 1 excluded ---
            tw = [w[i - 1] - w[i] + inc for i in range(1, max_m + 1)]
            tb = [b[i - 1] - b[i] + inc for i in range(1, max_m + 1)]

            # --- filter 5: server rounding can produce negatives ---
            if min(tw) < 0 or min(tb) < 0:
                drop["negative_think_time"] += 1
                continue

            gid = str(site).rsplit("/", 1)[-1]
            if not gid:
                drop["blank_game_id"] += 1
                continue

            cw = np.cumsum(tw)
            cb = np.cumsum(tb)
            burns = []
            for n in N_GRID:
                m = n // 2
                burns.extend([cw[m - 1] / base, cb[m - 1] / base])

            mean_elo = (wel + bel) / 2
            kept_rows.append((
                gid, in_fit_half(gid), result == "1-0", wel, bel, wel - bel, mean_elo,
                base, inc, speed_class(base, inc), tc, str(term),
                outcome_four(result, str(term)), len(cl), *burns,
            ))

        if total % 250_000 == 0:
            print(f"  read {total:,}  kept {len(kept_rows):,}  ({time.time()-t0:.0f}s)", flush=True)

    burn_cols: list[str] = []
    for n in N_GRID:
        burn_cols += [f"burn_w_{n}", f"burn_b_{n}"]
    cols = ["game_id", "is_fit", "white_won", "white_elo", "black_elo", "rating_gap",
            "mean_elo", "tc_base", "tc_inc", "tc_class", "tc_raw", "termination",
            "outcome4", "n_plies_with_clock"] + burn_cols

    df = pd.DataFrame(kept_rows, columns=cols)
    for n in N_GRID:
        df[f"burn_diff_{n}"] = df[f"burn_w_{n}"] - df[f"burn_b_{n}"]
        df[f"burn_tot_{n}"] = df[f"burn_w_{n}"] + df[f"burn_b_{n}"]
    df["rating_band"] = pd.cut(df["mean_elo"], bins=RATING_EDGES,
                               labels=RATING_LABELS, right=False).astype(str)

    df.to_csv(paths.CLOCK_CSV, index=False, compression="gzip")

    # Attrition table -- the Setup subsection of the writeup needs this.
    order = ["draw_or_unfinished", "unparseable_elo", "rating_gap_over_70",
             "no_parseable_timecontrol", "zero_base_time",
             "too_few_plies_with_clock", "negative_think_time", "blank_game_id"]
    att = pd.DataFrame(
        [{"step": k, "games_dropped": drop.get(k, 0)} for k in order]
        + [{"step": "KEPT", "games_dropped": len(df)}]
    )
    att["pct_of_1M"] = (100 * att["games_dropped"] / total).round(3)
    att.to_csv(paths.ATTRITION_CSV, index=False)

    print(f"\nread {total:,} games, kept {len(df):,} ({100*len(df)/total:.1f}%)")
    print(att.to_string(index=False))
    print(f"\nfit={int(df.is_fit.sum()):,}  holdout={int((~df.is_fit).sum()):,}")
    print(f"-> {paths.CLOCK_CSV}")
    print(f"elapsed {time.time()-t0:.0f}s")


if __name__ == "__main__":
    build()
