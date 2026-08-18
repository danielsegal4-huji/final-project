"""Phase 1, part D: can per-move time spent actually be derived from [%clk]?

The clock strings are absolute time REMAINING after each ply, so time spent on a
ply = previous clock for that player - current clock + increment. This checks
that the arithmetic works and produces sane numbers. Small sample only.
"""
import re, pandas as pd, numpy as np

CSV="data/lichess_full_1M.csv"
df=pd.read_csv(CSV, nrows=30000, dtype=str, usecols=["TimeControl","Moves","Termination","Result"])
CLK=re.compile(r"\[%clk (\d+):(\d\d):(\d\d)")

def clocks(s):
    return [int(h)*3600+int(m)*60+int(sec) for h,m,sec in CLK.findall(s)]

def think_times(s, inc):
    c=clocks(s)
    w=c[0::2]; b=c[1::2]          # White plies, Black plies
    tw=[w[i-1]-w[i]+inc for i in range(1,len(w))]
    tb=[b[i-1]-b[i]+inc for i in range(1,len(b))]
    return tw,tb,c

ok=0; bad=0; neg=0; samples=[]
first10=[]
for tc,mv in zip(df["TimeControl"], df["Moves"].fillna("")):
    if "+" not in str(tc): continue
    base,inc=str(tc).split("+"); inc=int(inc)
    c=clocks(mv)
    if len(c)<6: continue
    tw,tb,_=think_times(mv,inc)
    allt=tw+tb
    if not allt: continue
    ok+=1
    if min(allt)<0: neg+=1
    # time spent over first 10 plies (5 per side)
    if len(tw)>=5 and len(tb)>=5:
        first10.append(sum(tw[:5])+sum(tb[:5]))
    if len(samples)<3: samples.append((tc,c[:6],tw[:4],tb[:4]))

print(f"games parsed: {ok:,}   games with a negative think-time: {neg:,} ({100*neg/max(ok,1):.2f}%)")
print(f"(negatives are expected where the server rounds or the increment is applied differently)")
print()
for tc,c,tw,tb in samples:
    print(f"  TC={tc}  first clocks={c}  White think={tw}  Black think={tb}")
print()
a=np.array(first10)
print(f"time spent in first 10 plies (both sides), n={len(a):,}")
print(f"  median={np.median(a):.1f}s  mean={a.mean():.1f}s  p90={np.percentile(a,90):.1f}s")
