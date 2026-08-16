# H1: Predicting the winner from the first N opening moves

Can you tell who wins from the opening alone, and how many moves does it take?
Only games between players of similar strength are used, so the answer cannot
just be that the stronger player won.

Three methods, all pointing the same way: no. The opening barely predicts the
winner, and accuracy never levels off, so there is no small number of moves that
settles it.

## Setup

```bash
pip install pandas numpy scipy scikit-learn pyarrow joblib matplotlib zstandard chess
```

Put `lichess_full_1M.csv` in `data/` at the project root. Download link and
details: `code/dataset/README.md`.

Step 3 also needs the 21 GB evaluation database. Skip step 3 if you only want
the main result.

## Run

```bash
cd step1_move_tokens   && python run_step1.py    # ~25 min
cd step2_trees         && python run_step2.py    # ~10 min
cd step3_engine_evals  && python run_step3.py    # hours
```

In that order; each step builds on the one before. Options:

```bash
python run_step1.py --list        # what would run, and why
python run_step1.py --force       # run everything again
python run_step1.py --only train  # one stage
```

Finished stages are skipped on a re-run. A stage that was interrupted, or whose
settings changed, is never counted as finished, so it runs again rather than
leaving you with half-built data.

Individual scripts still work on their own if you just want to redraw a figure.

## The three steps

All three use the same 717,135 games and the same train/test split, so
differences come from the method, not the data. Baseline is 0.518: White wins
that often, so a model has to beat it.

1. **step1_move_tokens** - logistic regression, one feature per (ply, move).
2. **step2_trees** - decision tree and boosted trees on the same features, to
   test whether the signal is in move combinations.
3. **step3_engine_evals** - engine scores after each ply instead of the moves
   themselves. Capped at N=14, where the evaluation database still has coverage.

Test accuracy against the 0.518 baseline:

| N (plies) | Logreg | Single tree | Boosted | Engine evals |
|-----------|-------:|------------:|--------:|-------------:|
| 10 | 0.527 | 0.519 | 0.521 | 0.525 |
| 14 | 0.533 | 0.519 | 0.519 | 0.532 |
| 30 | 0.580 | 0.519 | 0.520 | - |
| 60 | 0.695 | 0.522 | 0.534 | - |

Only 53% of games reach ply 60, so deep-N numbers describe longer games only.
The evaluation database covers 90% of positions in plies 1-10 but 54% across
1-20, hence the N=14 cap in step 3.

## Where things go

```
code/H1/        this code
code/dataset/   the script that built the games CSV
data/           lichess_full_1M.csv, shared by every hypothesis
results/H1/     metrics tables
figures/H1/     the five figures
artifacts/H1/   cached intermediates, rebuilt by running the pipeline
```

Each hypothesis writes into its own subfolder, so H2 and H3 sit alongside
without clashing. Paths live in `paths.py`. `CHESS_DATA_DIR`, `CHESS_EVAL_DIR`
and `CHESS_OUT_DIR` override them.
