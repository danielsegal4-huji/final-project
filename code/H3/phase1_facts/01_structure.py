"""Phase 1, part A: columns, dtypes, and the shape of the annotation strings.
Reads only the first rows -- nothing here touches the whole file."""
import pandas as pd, re, json

CSV = "data/lichess_full_1M.csv"

head = pd.read_csv(CSV, nrows=200, dtype=str, keep_default_na=False)
print("columns:", list(head.columns))
print("n_cols:", len(head.columns))
print()

# Inferred dtypes on a typed read (no dtype=str), for the report.
typed = pd.read_csv(CSV, nrows=20000)
print("--- inferred dtypes on 20k rows ---")
for c in typed.columns:
    nonnull = typed[c].notna().sum()
    print(f"  {c:18s} {str(typed[c].dtype):10s} nonnull={nonnull:6d}/20000")
print()

# What do the move-text annotations actually look like?
mv = head["Moves"]
has_eval = mv.str.contains(r"\[%eval", regex=True)
has_clk  = mv.str.contains(r"\[%clk",  regex=True)
print(f"first 200 rows: [%eval in {has_eval.sum()}, [%clk in {has_clk.sum()}")
print()
print("--- example WITH eval (first 400 chars) ---")
ex = mv[has_eval].iloc[0] if has_eval.any() else "(none)"
print(ex[:400])
print()
print("--- example WITHOUT eval (first 300 chars) ---")
ex2 = mv[~has_eval].iloc[0] if (~has_eval).any() else "(none)"
print(ex2[:300])
print()
# Distinct eval token forms, to catch mate scores.
forms = set()
for s in mv[has_eval].head(50):
    forms.update(re.findall(r"\[%eval ([^\]]+)\]", s)[:40])
print("sample eval token values:", sorted(forms)[:25])
print("mate-form tokens present:", sorted(f for f in forms if "#" in f)[:10])
