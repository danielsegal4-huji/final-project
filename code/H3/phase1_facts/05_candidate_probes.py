"""Phase 3 feasibility probes. Two questions that decide whether whole
candidate families are viable:

  (a) Are there enough repeat players for any player-level question?
  (b) Does opening think-time carry any outcome signal at all?

Read-only. Probe (b) uses a 150k-row slice, which is ample for a go/no-go.
"""
from __future__ import annotations
import re, json, time
import numpy as np, pandas as pd
from collections import Counter

CSV="data/lichess_full_1M.csv"
CLK=re.compile(r"\[%clk (\d+):(\d\d):(\d\d)")
out={}

# ---------- (a) repeat players, whole file ----------
t0=time.time()
c=Counter()
for chunk in pd.read_csv(CSV, chunksize=200_000, dtype=str, usecols=["White","Black"]):
    c.update(chunk["White"].dropna()); c.update(chunk["Black"].dropna())
counts=np.array(list(c.values()))
out["players"]={
    "distinct_players": len(c),
    "appearances_total": int(counts.sum()),
    "mean_games_per_player": round(float(counts.mean()),2),
    "median_games_per_player": int(np.median(counts)),
    "players_with_1_game": int((counts==1).sum()),
    "players_with_ge_5": int((counts>=5).sum()),
    "players_with_ge_10": int((counts>=10).sum()),
    "players_with_ge_20": int((counts>=20).sum()),
    "players_with_ge_50": int((counts>=50).sum()),
    "max_games_by_one_player": int(counts.max()),
}
print("(a) repeat players:", json.dumps(out["players"], indent=2), f"[{time.time()-t0:.0f}s]")

# ---------- (b) opening think time vs outcome ----------
df=pd.read_csv(CSV, nrows=150_000, dtype=str,
               usecols=["Result","WhiteElo","BlackElo","TimeControl","Termination","Moves"])
def tc_cat(tc):
    if tc=="-" or "+" not in str(tc): return "Other"
    b,i=str(tc).split("+"); est=int(b)+40*int(i)
    return ("UltraBullet" if est<30 else "Bullet" if est<180 else
            "Blitz" if est<480 else "Rapid" if est<1500 else "Classical")

rows=[]
N_PLIES=10   # first 5 moves each side
for res,we,be,tc,term,mv in df.itertuples(index=False):
    if res not in ("1-0","0-1"): continue
    if "+" not in str(tc): continue
    base,inc=str(tc).split("+"); base=int(base); inc=int(inc)
    cl=[int(h)*3600+int(m)*60+int(s) for h,m,s in CLK.findall(str(mv))]
    if len(cl) < N_PLIES+2: continue
    w=cl[0::2]; b=cl[1::2]
    need=N_PLIES//2
    if len(w)<need+1 or len(b)<need+1: continue
    # time spent by each side over its first `need` moves after the first
    tw=sum(w[i-1]-w[i]+inc for i in range(1,need+1))
    tb=sum(b[i-1]-b[i]+inc for i in range(1,need+1))
    if tw<0 or tb<0: continue
    rows.append((tc_cat(tc), int(we), int(be), res=="1-0", tw, tb, base, term))

p=pd.DataFrame(rows, columns=["cat","we","be","white_won","tw","tb","base","term"])
p["gap"]=p.we-p.be
p["even"]=p.gap.abs()<=70
# share of base time burned in the opening, and the differential
p["burn_w"]=p.tw/p.base; p["burn_b"]=p.tb/p.base
p["burn_diff"]=p.burn_w-p.burn_b          # >0 => White spent more of its clock
out["probe_n_games"]=len(p)
out["probe_n_even"]=int(p.even.sum())

print(f"\n(b) usable games in 150k slice: {len(p):,}  (even-rated: {p.even.sum():,})")
print("\n  White win rate by White-minus-Black opening time burn, EVEN-RATED only:")
ev=p[p.even]
res_tbl={}
for cat in ["Bullet","Blitz","Rapid"]:
    s=ev[ev.cat==cat]
    if len(s)<500: continue
    q=pd.qcut(s.burn_diff, 5, labels=["Q1 (White fastest)","Q2","Q3","Q4","Q5 (White slowest)"], duplicates="drop")
    g=s.groupby(q, observed=True)["white_won"].agg(["mean","size"])
    g["mean"]=(100*g["mean"]).round(2)
    res_tbl[cat]=g.to_dict()
    print(f"\n    --- {cat} (n={len(s):,}) ---")
    print(g.rename(columns={"mean":"White win %","size":"n"}).to_string())
out["burn_diff_quintiles"]=res_tbl

# time-forfeit link
print("\n  Time-forfeit rate by opening burn quintile (even-rated, Blitz):")
s=ev[ev.cat=="Blitz"].copy()
s["tot_burn"]=(s.tw+s.tb)/s.base
q=pd.qcut(s.tot_burn,5,labels=["Q1 fast","Q2","Q3","Q4","Q5 slow"],duplicates="drop")
g=s.groupby(q,observed=True)["term"].apply(lambda x:(x=="Time forfeit").mean()*100).round(2)
print(g.to_string())
out["forfeit_by_burn_blitz"]=g.to_dict()

json.dump(out, open("notes/phase3_probes.json","w"), indent=2, default=str)
