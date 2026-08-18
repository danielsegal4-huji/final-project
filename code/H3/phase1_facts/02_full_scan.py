"""Phase 1, part B: ONE streaming pass over the whole 2.13 GB CSV.

Computes every whole-file number the Phase 1 report needs, so the file is read
exactly once: row count, structural problems, duplicate game IDs, and -- the
pivot number -- what fraction of games carry [%eval and [%clk annotations,
broken out by time-control category and rating band.

Read-only on the input. Writes JSON/CSV to notes/ only.
"""
from __future__ import annotations
import json, time, sys
from collections import Counter
import pandas as pd
import numpy as np

CSV = "data/lichess_full_1M.csv"
CHUNK = 50_000

def tc_category(tc: pd.Series) -> pd.Series:
    """Lichess speed classes: estimated duration = base + 40*increment."""
    parts = tc.str.split("+", n=1, expand=True)
    base = pd.to_numeric(parts[0], errors="coerce")
    inc  = pd.to_numeric(parts[1], errors="coerce") if parts.shape[1] > 1 else 0
    est = base + 40 * inc.fillna(0)
    out = pd.Series("Unknown", index=tc.index, dtype=object)
    out[est >= 1500] = "Classical"
    out[est < 1500]  = "Rapid"
    out[est < 480]   = "Blitz"
    out[est < 180]   = "Bullet"
    out[est < 30]    = "UltraBullet"
    out[tc == "-"]   = "Correspondence"
    return out

RATING_EDGES = [0, 1200, 1400, 1600, 1800, 2000, 2200, 10000]
RATING_LABELS = ["<1200", "1200-1399", "1400-1599", "1600-1799",
                 "1800-1999", "2000-2199", "2200+"]

def main() -> None:
    t0 = time.time()
    n_rows = 0
    ids: set[str] = set()
    n_id_blank = 0
    nulls = Counter()
    result_counts = Counter()
    term_counts = Counter()
    tc_counts = Counter()
    # (tc_category, rating_band) -> [n, n_eval, n_clk]
    cells: dict[tuple[str, str], np.ndarray] = {}
    term_by_tc = Counter()
    # eval density: plies annotated vs plies played, on eval games only
    eval_ply_sum = 0; clk_ply_sum_evalgames = 0; n_eval_games = 0
    n_eval_total = 0; n_clk_total = 0
    elo_missing = 0
    title_games = 0

    reader = pd.read_csv(CSV, chunksize=CHUNK, dtype=str, low_memory=False)
    for chunk in reader:
        n = len(chunk); n_rows += n

        for c in chunk.columns:
            nulls[c] += int(chunk[c].isna().sum())

        site = chunk["Site"].fillna("")
        gid = site.str.rsplit("/", n=1).str[-1]
        n_id_blank += int((gid == "").sum())
        ids.update(gid[gid != ""].tolist())

        result_counts.update(chunk["Result"].fillna("(null)").value_counts().to_dict())
        term_counts.update(chunk["Termination"].fillna("(null)").value_counts().to_dict())
        tc_raw = chunk["TimeControl"].fillna("")
        tc_counts.update(tc_raw.value_counts().head(40).to_dict())

        moves = chunk["Moves"].fillna("")
        has_eval = moves.str.contains("[%eval", regex=False)
        has_clk  = moves.str.contains("[%clk",  regex=False)
        n_eval_total += int(has_eval.sum()); n_clk_total += int(has_clk.sum())

        we = pd.to_numeric(chunk["WhiteElo"], errors="coerce")
        be = pd.to_numeric(chunk["BlackElo"], errors="coerce")
        elo_missing += int((we.isna() | be.isna()).sum())
        mean_elo = (we + be) / 2
        band = pd.cut(mean_elo, bins=RATING_EDGES, labels=RATING_LABELS, right=False)
        band = band.astype(object).fillna("(unknown)")

        cat = tc_category(tc_raw)
        term_by_tc.update(pd.Series(list(zip(cat, chunk["Termination"].fillna("(null)")))).value_counts().to_dict())

        df = pd.DataFrame({"cat": list(cat), "band": list(band),
                           "ev": has_eval.to_numpy(), "ck": has_clk.to_numpy()})
        g = df.groupby(["cat", "band"], observed=True).agg(
            n=("ev", "size"), n_eval=("ev", "sum"), n_clk=("ck", "sum"))
        for key, row in g.iterrows():
            a = cells.setdefault(key, np.zeros(3, dtype=np.int64))
            a += np.array([row["n"], row["n_eval"], row["n_clk"]], dtype=np.int64)

        if has_eval.any():
            sub = moves[has_eval]
            eval_ply_sum += int(sub.str.count(r"\[%eval").sum())
            clk_ply_sum_evalgames += int(sub.str.count(r"\[%clk").sum())
            n_eval_games += int(has_eval.sum())

        title_games += int((chunk["WhiteTitle"].notna() | chunk["BlackTitle"].notna()).sum())

        if n_rows % 250_000 == 0:
            print(f"  {n_rows:,} rows  ({time.time()-t0:.0f}s)  eval so far={n_eval_total:,}", flush=True)

    rows = [{"time_control": k[0], "rating_band": k[1],
             "n": int(v[0]), "n_eval": int(v[1]), "n_clk": int(v[2]),
             "eval_frac": round(v[1] / v[0], 5) if v[0] else None,
             "clk_frac":  round(v[2] / v[0], 5) if v[0] else None}
            for k, v in sorted(cells.items())]
    cov = pd.DataFrame(rows)
    cov.to_csv("notes/phase1_coverage_by_tc_band.csv", index=False)

    summary = {
        "n_rows": n_rows,
        "n_columns": len(nulls),
        "distinct_game_ids": len(ids),
        "duplicate_game_ids": n_rows - len(ids) - n_id_blank,
        "blank_game_ids": n_id_blank,
        "nulls_per_column": dict(nulls),
        "result_distribution": dict(result_counts),
        "termination_distribution": dict(term_counts),
        "games_with_eval": n_eval_total,
        "games_with_clk": n_clk_total,
        "eval_fraction_overall": round(n_eval_total / n_rows, 5),
        "clk_fraction_overall": round(n_clk_total / n_rows, 5),
        "mean_eval_plies_per_eval_game": round(eval_ply_sum / n_eval_games, 2) if n_eval_games else None,
        "mean_clk_plies_per_eval_game": round(clk_ply_sum_evalgames / n_eval_games, 2) if n_eval_games else None,
        "games_missing_an_elo": elo_missing,
        "games_with_a_titled_player": title_games,
        "top_time_controls": dict(tc_counts.most_common(20)),
        "termination_by_time_control": {f"{k[0]}|{k[1]}": v for k, v in term_by_tc.most_common(40)},
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    with open("notes/phase1_scan_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== HEADLINE ===")
    print(f"rows={n_rows:,}  distinct_ids={len(ids):,}  dups={summary['duplicate_game_ids']:,}")
    print(f"eval fraction OVERALL = {summary['eval_fraction_overall']:.4f}  ({n_eval_total:,} games)")
    print(f"clk  fraction OVERALL = {summary['clk_fraction_overall']:.4f}  ({n_clk_total:,} games)")
    print(f"elapsed {summary['elapsed_seconds']}s")

if __name__ == "__main__":
    main()
