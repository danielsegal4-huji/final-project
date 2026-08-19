# H2: Do winning openings vanish at high ratings?

Among lower-rated players, some openings may reliably win more (traps weaker
opponents fail to refute). We hypothesize this is a beginner phenomenon: as
rating rises and players know the theory, no opening stands out and win rates
flatten toward even.

We measure, within each rating band, how much win rates vary across openings,
and test whether that spread collapses at high ratings. Every statistical
tool below is from the course's own toolkit (`notes/09-stats26.md`): the
one-sample and two-sample proportion Z-test, the CI/hypothesis-test duality,
the Type I error rate, and the confounding/matching material.

## Setup

```bash
pip install pandas numpy scipy scikit-learn pyarrow joblib matplotlib zstandard chess
```

Put `lichess_full_1M.csv` in `data/` at the project root. Download link and
details: `code/dataset/README.md`.

## Run

```bash
cd step1_opening_dispersion   && python run_step1.py    # a few minutes
cd step2_robustness           && python run_step2.py    # a few seconds
```

In that order; step 2 reads step 1's outputs. Options:

```bash
python run_step1.py --list        # what would run, and why
python run_step1.py --force       # run everything again
python run_step1.py --only significance  # one stage
```

Finished stages are skipped on a re-run. A stage that was interrupted, or whose
settings changed, is never counted as finished, so it runs again rather than
leaving you with half-built data. Individual scripts still work on their own
if you just want to redraw a figure.

## The method

Games are restricted to decisive results with `|WhiteElo - BlackElo| <= 70`,
so the rating-gap confound is held fixed, and grouped into 200-Elo bands by
`(WhiteElo+BlackElo)/2`. For each opening in each band, a one-sample
proportion Z-test checks whether that opening's win rate differs from the
band's pooled rate; an opening is "significant" if its 95% CI excludes the
pooled rate. `S_b`, the fraction of tested openings flagged significant in
band `b`, is judged against the ~5% rate expected by chance alone (Type I
error) rather than against zero - that's the correction for small-sample
openings looking spuriously variable. Three independent opening granularities
give the same test three inputs to triangulate:

1. **ECO-3 code** (~500 codes) - primary.
2. **ECO family** (A-E, 5 codes) - coarse pole. Only 5 openings per band means
   `S_b` here moves in 20-point jumps from a single opening flipping
   significance - a real limitation, not a bug, visible in the figure.
3. **First-6-ply move prefix** - self-derived from `Moves`, independent of
   Lichess's own ECO labels, closest to the "traps" mechanism in the
   hypothesis.

The headline test compares `S_b` between the lowest and highest rating band
via a difference-in-proportions Z-test. Two robustness checks follow: a
matched-openings panel (restricting to openings eligible in every band, so
the comparison isn't confounded by which openings even get played at each
rating) and a sweep over four Elo-gap windows.

## Results (this run, 874,681 games kept from the 1M-game CSV)

Primary (ECO-3) headline test, lowest vs. highest rating band:

| | Low band (1000-1200) | High band (2200-2400) |
|---|---:|---:|
| Openings tested (K) | 126 | 184 |
| Fraction significant (S) | 0.103 | 0.076 |

Z = 0.81, p = 0.42 (not significant at the strict |gap|<=70 window) - but the
trend across all 7 bands is negative for all three granularities (Pearson r
between -0.49 and -0.54), and the matched-openings panel (113 openings common
to every band) shows the same direction: S = 0.106 -> 0.080. The gap-window
sweep shows the effect strengthens and becomes significant at wider windows
(p = 0.008 at |gap|<=150, p = 0.003 at |gap|<=300) - the direction is
consistent, but its statistical significance depends on how strictly the
rating-gap confound is controlled, which the writeup should discuss rather
than paper over.

## Where things go

```
code/H2/                    this code
code/dataset/                the script that built the games CSV
data/                        lichess_full_1M.csv, shared by every hypothesis
results/H2/                  significance tables and summaries
figures/H2/                  the one figure
artifacts/H2/                cached intermediates, rebuilt by running the pipeline
```

Each hypothesis writes into its own subfolder, so this sits alongside the
other hypotheses without clashing. Paths live in `paths.py`. `CHESS_DATA_DIR`
and `CHESS_OUT_DIR` override them.
