"""H3 step 2b: through WHICH channel does opening burn move the result?

This is the methodological core of the hypothesis.

The tempting analysis is to split the games by Termination and ask whether burn
still predicts the winner among games that ended normally. That analysis is
WRONG, and the script computes it anyway so the writeup can show why. Whether a
game ends on time is itself CAUSED by how the clock was spent, and is also
driven by unobserved player traits that affect the result. Termination is
therefore a post-treatment collider: conditioning on it opens a path that was
closed, and manufactures association.

The correct move is to keep Termination out of the conditioning set and put it
in the OUTCOME. Every game is retained and the outcome becomes four competing
categories:

    white_board  White won at the board (Normal)
    black_board  Black won at the board (Normal)
    white_flag   White won because Black ran out of time
    black_flag   Black won because White ran out of time

P(White wins) = P(white_board) + P(white_flag) exactly, so the total effect
decomposes additively across channels with nothing conditioned on.

Outputs: results/H3/channel_decomposition.csv
         results/H3/channel_decomposition.json
         results/H3/naive_stratification.csv   (the trap, for contrast)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import h3lib, paths  # noqa: E402

N = h3lib.N_PRIMARY
COL = f"burn_diff_{N}"
CATS = ["white_board", "black_board", "white_flag", "black_flag"]


def main() -> None:
    paths.ensure_dirs()
    df = h3lib.load()
    fit, hold = df[df.is_fit], df[~df.is_fit]

    dec_rows, naive_rows, summary = [], [], {}

    for speed in h3lib.PRIMARY_SPEEDS:
        f_s, h_s = fit[fit.tc_class == speed], hold[hold.tc_class == speed]
        edges = h3lib.quintile_edges(f_s[COL].to_numpy())
        q = h3lib.assign_quintile(h_s[COL].to_numpy(), edges)
        h_s = h_s.assign(quintile=q + 1)

        # ---------- the correct analysis: competing risks ----------
        for qi in range(1, 6):
            sub = h_s[h_s.quintile == qi]
            n = len(sub)
            row = {"speed": speed, "quintile": qi, "n": n}
            for c in CATS:
                row[c] = float((sub.outcome4 == c).mean())
            row["other"] = float((sub.outcome4 == "other").mean())
            row["white_wins"] = row["white_board"] + row["white_flag"]
            dec_rows.append(row)

        q1 = [r for r in dec_rows if r["speed"] == speed and r["quintile"] == 1][0]
        q5 = [r for r in dec_rows if r["speed"] == speed and r["quintile"] == 5][0]

        # bootstrap each channel's Q5-Q1 change
        codes = np.select([h_s.outcome4 == c for c in CATS], range(4), default=4)
        arr = np.column_stack([h_s.quintile.to_numpy(), codes])

        def make(ci):
            def stat(rows):
                a = rows[rows[:, 0] == 1][:, 1]
                b = rows[rows[:, 0] == 5][:, 1]
                if len(a) == 0 or len(b) == 0:
                    return np.nan
                return (b == ci).mean() - (a == ci).mean()
            return stat

        ch = {}
        for ci, c in enumerate(CATS):
            lo, hi = h3lib.bootstrap_ci(arr, make(ci))
            ch[c] = {"q1": q1[c], "q5": q5[c],
                     "delta_pp": 100 * (q5[c] - q1[c]),
                     "ci95_pp": [100 * lo, 100 * hi]}

        total = 100 * (q5["white_wins"] - q1["white_wins"])
        flag_ch = ch["white_flag"]["delta_pp"] - ch["black_flag"]["delta_pp"]
        summary[speed] = {
            "n_holdout": int(len(h_s)),
            "total_effect_on_P_white_wins_pp": total,
            "channels": ch,
            "share_of_total_from_flag_channel": (
                None if total == 0 else
                (ch["white_flag"]["delta_pp"]) / total),
            "board_channel_delta_pp": ch["white_board"]["delta_pp"],
        }

        # ---------- the trap, computed so the writeup can show it ----------
        for label, mask in [("Normal only", h_s.termination == "Normal"),
                            ("Time forfeit only", h_s.termination == "Time forfeit")]:
            s = h_s[mask]
            if len(s) < 1000:
                continue
            g = s.groupby("quintile", observed=True)["white_won"].agg(["mean", "size"])
            if 1 in g.index and 5 in g.index:
                naive_rows.append({
                    "speed": speed, "stratum": label,
                    "n": int(g["size"].sum()),
                    "q1_white_win": float(g.loc[1, "mean"]),
                    "q5_white_win": float(g.loc[5, "mean"]),
                    "spread_pp": float(100 * (g.loc[5, "mean"] - g.loc[1, "mean"])),
                })

    pd.DataFrame(dec_rows).to_csv(paths.RESULTS / "channel_decomposition.csv", index=False)
    pd.DataFrame(naive_rows).to_csv(paths.RESULTS / "naive_stratification.csv", index=False)
    (paths.RESULTS / "channel_decomposition.json").write_text(
        json.dumps({"n_plies": N, "by_speed": summary}, indent=2) + "\n")

    print("=== CORRECT: competing-risks decomposition (nothing conditioned on) ===")
    print("    change in each outcome's probability, Q1 -> Q5 (White slower)\n")
    hdr = f"  {'speed':7s} {'total ΔP(W wins)':>17s} {'ΔP(w_board)':>13s} {'ΔP(w_flag)':>12s} {'ΔP(b_board)':>13s} {'ΔP(b_flag)':>12s}"
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    for s, d in summary.items():
        c = d["channels"]
        print(f"  {s:7s} {d['total_effect_on_P_white_wins_pp']:+16.2f}  "
              f"{c['white_board']['delta_pp']:+12.2f} {c['white_flag']['delta_pp']:+11.2f} "
              f"{c['black_board']['delta_pp']:+12.2f} {c['black_flag']['delta_pp']:+11.2f}")
    print("\n  95% CIs on each channel:")
    for s, d in summary.items():
        for c in CATS:
            ci = d["channels"][c]["ci95_pp"]
            print(f"    {s:7s} {c:12s} Δ={d['channels'][c]['delta_pp']:+6.2f} pp  CI=[{ci[0]:+6.2f}, {ci[1]:+6.2f}]")

    print("\n=== THE TRAP: stratifying on Termination (post-treatment collider) ===")
    print(pd.DataFrame(naive_rows).to_string(index=False))


if __name__ == "__main__":
    main()
