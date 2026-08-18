# H3: The opening's clock, not its moves

Does the opening decide the game — and if so, through the moves or through the clock?

H1 showed the opening's *moves* barely predict the winner. It also strips every `{...}`
comment out of the movetext before tokenising, which throws away the per-move clock
readings. This asks whether the signal missing from the opening's moves is in its time.

The answer is yes, and the mechanism is not the obvious one: burning clock early does not
produce worse positions, it produces lost games on time.

## Setup

```bash
pip install pandas numpy matplotlib
```

That is the whole dependency list. The models — logistic regression, AUC, the bootstrap —
are implemented directly on numpy in `h3lib.py`, so no scikit-learn, scipy or statsmodels
is needed.

Put `lichess_full_1M.csv` in `data/` at the project root. It is the same file H1 uses;
see `code/dataset/README.md` for how it was built. **H3 never writes to `data/`.**

## Run

```bash
python step1_build/build_clock_features.py          # ~90s, reads the 2 GB CSV once
python step2_analysis/01_headline_effect.py
python step2_analysis/02_channel_decomposition.py
python step2_analysis/03_baselines.py
python step2_analysis/04_increment_experiment.py
python step2_analysis/05_clock_vs_moves.py
python step2_analysis/06_familiarity_check.py       # ~60s, second pass over the CSV
python step3_figures/fig1_conditioned_win_rate.py
python step3_figures/fig2_channel_decomposition.py
python step3_figures/fig3_clock_vs_moves.py
python step3_figures/fig4_increment_experiment.py
```

Step 1 must run first; everything after it reads the table step 1 writes. The analysis
scripts are independent of each other. `03_baselines.py` also reads
`results/H1/metrics_by_n.csv`, so H1's results must be present for baseline B3.

## What each step does

**step1_build/build_clock_features.py** — the only script that touches the raw CSV. Clock
readings are absolute time *remaining*, so time spent on a move is the player's previous
clock minus their current clock plus the increment. Burn is stored as a fraction of base
time, because five seconds is trivial in a ten-minute game and decisive in a one-minute
one. Each side's first move is excluded: the clock after move 1 equals the base time in
many games, so its think time is unmeasurable, and excluding it can only weaken a measured
effect. Applies the population filters, writes an attrition table, and splits the games
70/30 by a hash of the game ID.

**01_headline_effect** — win rate by quintile of `burn_diff`, conditioned on speed class
and rating band, with bootstrap intervals. Quintile cut points come off the fit half.

**02_channel_decomposition** — the methodological core. Whether a game ends on time is
*caused* by how the clock was spent, so `Termination` is a post-treatment collider and
splitting the games on it is invalid. This puts termination in the outcome instead — four
competing categories, each player winning at the board or on the opponent's flag — so
nothing post-treatment is conditioned on. It also computes the invalid version, so the
writeup can quantify how badly it misleads.

**03_baselines** — B1 majority class, B2 rating gap, B3 H1's move tokens (read from H1's
own results, never recomputed), B4 per-speed base rate. Also checks whether the clock
effect is rating in disguise.

**04_increment_experiment** — 180+0 against 180+2. Same base time, different clock economy,
so a clock-management effect should shrink under increment. Quasi-experimental only:
players self-select into time controls, so covariate balance and a rating-band-matched
contrast are both reported.

**05_clock_vs_moves** — H3's single clock feature against H1's move tokens at matching N.

**06_familiarity_check** — the obvious objection: fast players are simply those who know
the line. Measures how common each game's exact ten-ply sequence is across all 1M games and
re-estimates the effect inside the most-played lines.

**phase1_facts/** — the earlier fact-finding that decided what H3 could be: annotation
coverage across the file, whether clocks parse, and the first signal probes.

## Results

Even-rated games (|Elo gap| ≤ 70), holdout half, ten plies. Fastest fifth of White openings
against the slowest:

| | White win % Q1 → Q5 | spread | of which, board channel |
|---|---|---:|---:|
| Bullet | 58.42 → 44.91 | −13.52 pp | +2.75 pp |
| Blitz | 56.31 → 47.21 | −9.10 pp | +0.18 pp (n.s.) |
| Rapid | 53.48 → 49.29 | −4.19 pp | +0.15 pp (n.s.) |

One clock feature reaches 0.5312 accuracy and 0.5407 AUC, against 0.5267 for H1's 2,521
move-token features and a 0.5152 majority baseline.

## Where things go

```
code/H3/        this code
data/           lichess_full_1M.csv, shared and read-only
artifacts/H3/   the clock table and the line-frequency cache
results/H3/     numbers quoted in the writeup
figures/H3/     the four figures
```

Paths resolve through `paths.py`; `CHESS_DATA_DIR` and `CHESS_OUT_DIR` override them, the
same convention H1 uses.
