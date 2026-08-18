"""Phase 1, part C: is the [%eval]-annotated subset a biased sample?

Games carry inline evals because a user asked Lichess to analyse them, so the
annotated subset is self-selected. This profiles annotated vs non-annotated
games on length, result, termination and rating, which is what decides whether
the subset can carry a hypothesis. Read-only; writes notes/ only.
"""
from __future__ import annotations
import json, time
import pandas as pd, numpy as np

CSV = "data/lichess_full_1M.csv"
CHUNK = 50_000
USE = ["Result","WhiteElo","BlackElo","TimeControl","Termination","Moves"]

acc = {True: dict(n=0, plies=0, elo=0.0, res=dict(), term=dict()),
       False: dict(n=0, plies=0, elo=0.0, res=dict(), term=dict())}
len_hist = {True: [], False: []}

t0=time.time()
for chunk in pd.read_csv(CSV, chunksize=CHUNK, dtype=str, usecols=USE, low_memory=False):
    moves = chunk["Moves"].fillna("")
    has_eval = moves.str.contains("[%eval", regex=False)
    # ply count: one [%clk per ply (99.7% of games carry clocks on every ply)
    plies = moves.str.count(r"\[%clk").to_numpy()
    we = pd.to_numeric(chunk["WhiteElo"], errors="coerce").to_numpy()
    be = pd.to_numeric(chunk["BlackElo"], errors="coerce").to_numpy()
    mean_elo = (we+be)/2
    for flag in (True, False):
        m = (has_eval == flag).to_numpy()
        if not m.any(): continue
        a = acc[flag]
        a["n"] += int(m.sum()); a["plies"] += int(plies[m].sum())
        a["elo"] += float(np.nansum(mean_elo[m]))
        for k,v in chunk.loc[m,"Result"].value_counts().items(): a["res"][k]=a["res"].get(k,0)+int(v)
        for k,v in chunk.loc[m,"Termination"].value_counts().items(): a["term"][k]=a["term"].get(k,0)+int(v)
        len_hist[flag].append(np.bincount(np.clip(plies[m],0,300), minlength=301))

out={}
for flag in (True, False):
    a=acc[flag]; label="with_eval" if flag else "without_eval"
    out[label]={
      "n_games": a["n"],
      "mean_plies": round(a["plies"]/a["n"],2),
      "mean_elo": round(a["elo"]/a["n"],1),
      "result_pct": {k: round(100*v/a["n"],2) for k,v in sorted(a["res"].items())},
      "termination_pct": {k: round(100*v/a["n"],2) for k,v in sorted(a["term"].items())},
    }
    h=np.sum(len_hist[flag],axis=0); c=np.cumsum(h)/h.sum()
    out[label]["ply_percentiles"]={p: int(np.searchsorted(c,p/100)) for p in (10,25,50,75,90)}
    out[label]["pct_reaching_ply_20"]=round(100*(1-c[19]),2)
    out[label]["pct_reaching_ply_40"]=round(100*(1-c[39]),2)
out["elapsed_seconds"]=round(time.time()-t0,1)
json.dump(out, open("notes/phase1_eval_bias.json","w"), indent=2)

for label in ("with_eval","without_eval"):
    d=out[label]; print(f"=== {label} ===")
    for k,v in d.items(): print(f"  {k}: {v}")
    print()
