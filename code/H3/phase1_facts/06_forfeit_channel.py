"""Does the opening-burn effect survive when games decided ON TIME are removed?

If burning clock in the opening only predicts losing via time forfeit, the
finding is mechanical and dull. If it still predicts losses among games that end
NORMALLY (checkmate/resignation), then early time pressure degrades subsequent
play -- a far less obvious claim. This decides the ranking.
"""
import re
import numpy as np, pandas as pd

CSV="data/lichess_full_1M.csv"
CLK=re.compile(r"\[%clk (\d+):(\d\d):(\d\d)")
df=pd.read_csv(CSV, nrows=400_000, dtype=str,
               usecols=["Result","WhiteElo","BlackElo","TimeControl","Termination","Moves"])
def cat(tc):
    b,i=str(tc).split("+"); est=int(b)+40*int(i)
    return ("UltraBullet" if est<30 else "Bullet" if est<180 else
            "Blitz" if est<480 else "Rapid" if est<1500 else "Classical")
rows=[]
for res,we,be,tc,term,mv in df.itertuples(index=False):
    if res not in ("1-0","0-1") or "+" not in str(tc): continue
    base,inc=str(tc).split("+"); base=int(base); inc=int(inc)
    if base==0: continue
    cl=[int(h)*3600+int(m)*60+int(s) for h,m,s in CLK.findall(str(mv))]
    w=cl[0::2]; b=cl[1::2]
    if len(w)<6 or len(b)<6: continue
    tw=sum(w[i-1]-w[i]+inc for i in range(1,6))
    tb=sum(b[i-1]-b[i]+inc for i in range(1,6))
    if tw<0 or tb<0: continue
    rows.append((cat(tc), int(we), int(be), res=="1-0", (tw-tb)/base, term, len(cl)))
p=pd.DataFrame(rows, columns=["cat","we","be","white_won","burn_diff","term","plies"])
ev=p[(p.we-p.be).abs()<=70]

print(f"even-rated decisive games: {len(ev):,}\n")
for label, sub in [("ALL games", ev),
                   ("NORMAL termination only (no time forfeit)", ev[ev.term=="Normal"]),
                   ("TIME FORFEIT only", ev[ev.term=="Time forfeit"])]:
    print(f"=== {label} (n={len(sub):,}) ===")
    for c in ["Bullet","Blitz","Rapid"]:
        s=sub[sub.cat==c]
        if len(s)<800: continue
        q=pd.qcut(s.burn_diff,5,labels=["Q1 fastest","Q2","Q3","Q4","Q5 slowest"],duplicates="drop")
        g=s.groupby(q,observed=True)["white_won"].agg(["mean","size"])
        spread=100*(g["mean"].iloc[0]-g["mean"].iloc[-1])
        print(f"  {c:7s} n={len(s):6,}  White win% Q1={100*g['mean'].iloc[0]:5.2f} -> Q5={100*g['mean'].iloc[-1]:5.2f}   spread={spread:5.2f} pp")
    print()
