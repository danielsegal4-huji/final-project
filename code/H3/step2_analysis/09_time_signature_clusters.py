"""H3: are there recognisable SHAPES of opening time use?

Everything so far treats the opening clock as one number -- how much you spent.
The clustering deck (02-Clustering) is about finding natural groupings without
labels, and there is an obvious unlabelled question here: two players can spend
the same total time in completely different ways. One thinks hard on move 2 and
then blitzes; another spreads it evenly. Does the SHAPE matter, once the total is
held constant?

Method, following the deck: k-means (p46-54), k chosen by the elbow method
(p55), on the per-move think-time profile of the first five moves. Each profile
is normalised to sum to 1, so clusters describe shape and not magnitude -- the
magnitude question is already answered by burn_diff. Euclidean distance on a
5-vector (p38: Euclidean is the natural metric for continuous coordinates).

Restricted to Blitz and Rapid. Bullet clocks are integer seconds over a 60s base,
so the per-move profile there is mostly zeros and ones and its "shape" is
quantisation noise, not behaviour.

Outputs: results/H3/time_signature_clusters.json / .csv
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import h3lib, paths  # noqa: E402

CLK = re.compile(r"\[%clk (\d+):(\d\d):(\d\d)\]")
MOVES = 5              # per side
SAMPLE = 400_000       # rows of the CSV to read; ample for k-means
SEED = h3lib.RANDOM_SEED


def kmeans(X: np.ndarray, k: int, seed: int, iters: int = 100):
    """k-means with k-means++ seeding (deck p56: plain random init is fragile)."""
    rng = np.random.default_rng(seed)
    C = np.empty((k, X.shape[1]))
    C[0] = X[rng.integers(len(X))]
    d2 = ((X - C[0]) ** 2).sum(1)
    for j in range(1, k):
        probs = d2 / d2.sum()
        C[j] = X[rng.choice(len(X), p=probs)]
        d2 = np.minimum(d2, ((X - C[j]) ** 2).sum(1))
    for _ in range(iters):
        dist = ((X[:, None, :] - C[None, :, :]) ** 2).sum(2)
        lab = dist.argmin(1)
        newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        if np.allclose(newC, C):
            break
        C = newC
    sse = float(((X - C[lab]) ** 2).sum())
    return lab, C, sse


def main() -> None:
    paths.ensure_dirs()
    t0 = time.time()
    rows = []
    for chunk in pd.read_csv(paths.GAMES_CSV, chunksize=100_000, dtype=str, nrows=SAMPLE,
                             usecols=["Result", "WhiteElo", "BlackElo", "TimeControl",
                                      "Termination", "Moves"]):
        for res, we, be, tc, term, mv in chunk.itertuples(index=False):
            if res not in ("1-0", "0-1") or "+" not in str(tc):
                continue
            base, inc = (int(v) for v in str(tc).split("+", 1))
            if base <= 0:
                continue
            est = base + 40 * inc
            speed = "Blitz" if 180 <= est < 480 else ("Rapid" if 480 <= est < 1500 else None)
            if speed is None:
                continue
            try:
                wel, bel = int(we), int(be)
            except (TypeError, ValueError):
                continue
            if abs(wel - bel) > 70:
                continue
            cl = [int(h) * 3600 + int(m) * 60 + int(s) for h, m, s in CLK.findall(str(mv))]
            w = cl[0::2]
            if len(w) < MOVES + 1:
                continue
            tw = np.array([w[i - 1] - w[i] + inc for i in range(1, MOVES + 1)], dtype=float)
            if tw.min() < 0 or tw.sum() <= 0:
                continue
            rows.append((speed, res == "1-0", str(term), tw.sum() / base, *(tw / tw.sum())))

    cols = ["speed", "white_won", "termination", "burn_total"] + [f"p{i+1}" for i in range(MOVES)]
    df = pd.DataFrame(rows, columns=cols)
    print(f"  {len(df):,} usable games ({time.time()-t0:.0f}s)")

    X = df[[f"p{i+1}" for i in range(MOVES)]].to_numpy()

    # --- elbow method (p55): SSE against k ---
    elbow = {}
    for k in range(2, 9):
        _, _, sse = kmeans(X, k, SEED)
        elbow[k] = sse
        print(f"    k={k}  SSE={sse:,.1f}")

    K = 4
    lab, C, _ = kmeans(X, K, SEED)
    df["cluster"] = lab

    out = {"n_games": int(len(df)), "moves_per_side": MOVES, "k": K,
           "elbow_sse_by_k": elbow, "seed": SEED,
           "centroids": {int(j): [round(v, 4) for v in C[j]] for j in range(K)},
           "clusters": {}}

    print(f"\n  === k={K} time-signature clusters (share of opening time per move) ===")
    for j in range(K):
        s = df[df.cluster == j]
        prof = ", ".join(f"{v:.2f}" for v in C[j])
        rec = {"n": int(len(s)), "share_pct": round(100 * len(s) / len(df), 2),
               "profile": [round(float(v), 4) for v in C[j]],
               "mean_burn_total": round(float(s.burn_total.mean()), 4),
               "white_win_pct": round(100 * float(s.white_won.mean()), 2),
               "time_forfeit_pct": round(100 * float((s.termination == "Time forfeit").mean()), 2)}
        for sp in ("Blitz", "Rapid"):
            ss = s[s.speed == sp]
            if len(ss) > 500:
                rec[f"white_win_pct_{sp}"] = round(100 * float(ss.white_won.mean()), 2)
        out["clusters"][int(j)] = rec
        print(f"    cluster {j}: n={len(s):6,} ({rec['share_pct']:5.2f}%)  profile [{prof}]  "
              f"burn={rec['mean_burn_total']:.3f}  White win {rec['white_win_pct']:.2f}%  "
              f"forfeit {rec['time_forfeit_pct']:.2f}%")

    # Does shape matter once magnitude is held fixed? Compare within burn quintiles.
    df["burn_q"] = pd.qcut(df.burn_total, 5, labels=False, duplicates="drop")
    within = {}
    for q in sorted(df.burn_q.dropna().unique()):
        s = df[df.burn_q == q]
        g = s.groupby("cluster", observed=True)["white_won"].mean() * 100
        within[int(q)] = {int(k2): round(float(v), 2) for k2, v in g.items()}
    out["white_win_pct_by_cluster_within_burn_quintile"] = within
    spreads = [max(v.values()) - min(v.values()) for v in within.values() if len(v) > 1]
    out["max_spread_within_burn_quintile_pp"] = round(float(max(spreads)), 2) if spreads else None

    (paths.RESULTS / "time_signature_clusters.json").write_text(json.dumps(out, indent=2) + "\n")
    df.groupby("cluster", observed=True)[["burn_total", "white_won"]].mean().to_csv(
        paths.RESULTS / "time_signature_clusters.csv")

    print("\n  === does SHAPE matter once TOTAL time is held fixed? ===")
    print("    White win % by cluster, within each total-burn quintile:")
    for q, v in within.items():
        line = "  ".join(f"c{k2}={val:5.2f}" for k2, val in sorted(v.items()))
        print(f"      burn quintile {q+1}: {line}   spread={max(v.values())-min(v.values()):.2f} pp")
    print(f"\n    largest spread across clusters within a quintile: "
          f"{out['max_spread_within_burn_quintile_pp']} pp")


if __name__ == "__main__":
    main()
