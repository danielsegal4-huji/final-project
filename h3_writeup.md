# H3: The opening's clock, not its moves

*Draft section for `writeup_group53.pdf`. Every figure quoted was produced by code in `code/H3/`;
numbers in `results/H3/`, plots in `figures/H3/`.*

## Problem description

H1 found no knee: the accuracy-vs-N curve never flattens, so ten plies of moves buy 0.85 points over
baseline and it is still climbing at ply 60 — the game is decided in the middlegame, not the opening.
That conclusion is about the moves. Each game also records how long both players took, and H1 deletes
those readings before tokenising. We ask whether the signal absent from the opening's moves is
present in its time. We expected the intuitive answer: players who burn clock early are struggling,
so they play worse and lose at the board. That is wrong, and how it fails is the finding.

## Solution

Think time is the previous clock minus the current clock plus the increment. The treatment is
`burn_diff`: White's share of its own base time over its first five moves, minus Black's. Normalising
matters — five seconds is trivial in a ten-minute game, decisive in a one-minute one. Each side's
first move is excluded: the clock after move 1 equals base time in many games.

Parameters. **Ten plies**: H1's reporting point, so the two are comparable, and early enough that
material imbalance is rare. **70 Elo**: copied from H1, not tuned, so the result cannot be restated
as "the stronger player won". **Bullet, Blitz, Rapid only**: Classical and UltraBullet are too thin
to split by rating. Models are unregularised logistic regressions fitted by IRLS.

## Evaluation

### Evaluation criteria

Four baselines: **B1** majority class, always White (H1's baseline too); **B2** rating gap alone,
testing whether the effect is rating in disguise; **B3** H1's move tokens at the same N, read from
its published metrics rather than recomputed; **B4** White win rate per speed class, guarding against
a composition artifact. Ground truth is the result Lichess recorded.

Every number comes from a holdout half no model choice touched; quintile cut points come from the fit
half, so bins are not a function of the data they score. Intervals are 2,000-resample
percentile bootstraps.

### Setup

679,737 games survive filtering; the largest exclusions are 243,712 outside the rating window and
38,732 draws. A hash of the game ID splits them 70/30 into 475,642 fit and 204,095 holdout, 202,316
in the three analysed speeds.

The obvious test — discard games that ended on time, see whether the effect survives — is invalid:
forfeiting is caused by how the clock was spent, so termination is a post-treatment collider
and conditioning on it opens a closed path. We put termination in the *outcome* instead: four
competing categories, each player winning at the board or on the opponent's flag. Every game is kept
and P(White wins) is the sum of White's two, so the effect decomposes additively with nothing
filtered.

### Results

**The clock predicts where the moves do not.** From the fastest to the slowest fifth of White
openings, White's win rate falls 13.52 points in Bullet (58.42% to 44.91%, CI [−14.59, −12.45]), 9.10
in Blitz (CI [−10.08, −8.06]) and 4.19 in Rapid (CI [−6.01, −2.36]). One clock feature reaches 0.5312
accuracy and 0.5407 AUC against 0.5152 (majority), 0.5257 (rating gap) and 0.5267 (H1's move
tokens) — 2,521 features against one — and leads at every N (Figure 3). Accuracy alone would hide
whether the model does anything: at the default threshold it names Black in 30.9% of games against
26.4%, 7.3% and 0.2% for H1's logistic regression, boosted trees and single tree, at a lower
false-positive rate (0.66 against 0.72).

**The reason is not the expected one.** Across the same quintiles White's chance of losing on time
rises 15.24 points in Bullet, 9.04 in Blitz and 3.96 in Rapid, while White's chance of winning at the
board changes by at most 2.75 and in Blitz and Rapid is indistinguishable from zero (+0.18, CI
[−0.80, +1.16]; +0.15, CI [−1.67, +1.91]). Slow opening play does not produce worse positions; in
Bullet it produces slightly better ones, +2.75, before a 16-point rise in flag risk overwhelms them.
The invalid analysis hides this: among Bullet games ending normally, slow play appears to help by
5.12 points, nearly double the correct estimate.

**Three rival explanations fail on measurement.** Not rating: `burn_diff` correlates with the rating
gap at r = −0.017 and its coefficient moves 0.97% when the gap is controlled. Not familiarity — the
objection that fast players know the line and so blunder less: measuring how common each game's
ten-ply sequence is across all million games, the penalty in the most-played third of lines matches
or exceeds the middle third (−14.73 against −12.74 in Bullet); familiarity does make players faster
(r = −0.11), but is not why they win. Not the shape of time use: k-means on the per-move profile
gives clusters differing by at most 2.23 points within a burn quintile — what counts is how much
time is gone, not when.

**A prediction that could have failed.** 180+0 and 180+2 share a base time, so only the clock economy
differs: a clock effect must shrink when time is refunded, a positional one would not. Naively
the penalty falls from 9.56 to 7.53, but the arms differ by 87 Elo and that difference of 2.03 is not
significant (CI [−0.82, +4.77]). Since players choose their time control we match on the propensity
to choose it — logistic regression on both ratings, nearest-neighbour within a 0.01 caliper. Matching
removes the imbalance entirely (87 Elo to 0.0, 61,602 pairs) and the shrinkage rises to 4.06 points,
CI [+0.69, +7.11]. The prediction holds.

### Visualization

Figure 1 conditions the headline on speed class and rating band, the three speeds aligned on shared
axes; the decline appears in every band, steepest in Bullet. Figure 2 is the decomposition — board
outcomes in blues, flag outcomes in oranges: the oranges cross, the blues do not. Figure 3 puts H3's
curve on H1's axes. Figure 4 shows the increment contrast band by band. Palettes are
colourblind-safe, quantities encoded by position and length, lines labelled directly, titles state the finding.

### Impediments

Clock resolution is one second, so Bullet's first five moves are mostly zeros and ones — attenuating
that estimate, not inflating it, and the reason clustering excludes Bullet. Server rounding
gave negative think times in 0.62% of games, dropped. The collider was the central obstacle, handled
by redefining the outcome rather than filtering. Propensity matching balances the arms on rating but
not on the unobserved. The familiarity test measures a line's popularity, not whether this player
knew it; with a median of two games per player, per-player history is unavailable.

One limitation bounds the claim: opening time may be a trait rather than a choice. Our design varies
the cost of thinking, not the player — slow openings are associated with losing and the association
runs through the clock, but we cannot say opening faster would make a given player win more.
