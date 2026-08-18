# H3: The opening's clock, not its moves

## Problem description

H1 looked for a knee in the accuracy curve and found none: ten plies of moves buy only 0.85 points
over the baseline, and the curve is still climbing at ply 60. Its conclusion was that the game is
decided in the middlegame, not the opening.

That conclusion is about the moves. But every game also records how long each player took, and H1
strips those clock readings out before it looks at anything. So we asked whether the time carries what the
moves do not. We expected a straightforward answer: players who burn clock early are probably
struggling, so they should play worse and lose at the board. That is wrong, and how it is wrong is
the finding.

## Solution

Lichess records the time each player has left after every move, so time spent is the previous reading
minus the current one, plus any increment. Our measure is `burn_diff`: the share of its own starting
time White spends on its first five moves, minus the same for Black. A share rather than seconds,
because five seconds means nothing in a ten-minute game and almost everything in a one-minute one.

Three choices need justifying. The opening is **ten plies**, where H1 reports its own headline, which
keeps the two comparable and is early enough that material imbalance is rare. Ratings must be within
**70 points**, copying H1's window rather than tuning our own, so nobody can restate the result as
"the stronger player won". We analyse **Bullet, Blitz and Rapid** only, since Classical and
UltraBullet are too thin to break down by rating as well. Models are unregularised logistic regressions.

## Evaluation

### Evaluation criteria

A result counts only if it beats four baselines on data the model has never seen. **B1** always
guesses White, H1's baseline too. **B2** uses the rating gap alone, telling us whether the clock
effect is really a rating effect in disguise. **B3** is H1's move-token model at the same depth, taken
from its published results rather than recomputed. **B4** is the White win rate per speed class,
guarding against composition effects. Ground truth is the recorded result.

Every number comes from a holdout half no modelling decision touched, and the quintile boundaries
come from the other half, so bins are not shaped by the data they score. Intervals are percentile
bootstraps over 2,000 resamples.

### Setup

679,737 games survive the filters, the largest exclusions being 243,712 outside the rating window
and 38,732 draws. A hash of the game ID splits them 70/30: 475,642 to fit on, 204,095 to report,
202,316 of those in the three speed classes we analyse.

The obvious test - discard the games that ended on time, see whether the effect survives - is
invalid. Running out of time is itself a consequence of how the clock was spent, so termination is a
post-treatment collider and conditioning on it opens a path that was closed. Instead we made it part of the outcome: each game falls into one
of four categories, White or Black winning, at the board or on the opponent's flag. Nothing is
discarded, and White's chance of winning is the sum of its two.

### Results

**The clock predicts where the moves do not.** Comparing the fastest fifth of White openings with the
slowest, White's win rate drops 13.52 points in Bullet, from 58.42% to 44.91% (CI [-14.59, -12.45]),
9.10 points in Blitz (CI [-10.08, -8.06]) and 4.19 in Rapid (CI [-6.01, -2.36]). A single clock
feature reaches 0.5312 accuracy and 0.5407 AUC, against 0.5152 for always guessing White, 0.5257 for
the rating gap and 0.5267 for H1's move tokens. The margin is modest, but H1 needed 2,521 features
where we use one, and the clock leads at every depth tested.

**The reason is not the one we expected.** Across those same quintiles, White's chance of losing on
time rises 15.24 points in Bullet, 9.04 in Blitz and 3.96 in Rapid, while its chance of winning at
the board barely moves - at most 2.75 points, and in Blitz and Rapid indistinguishable from zero.
Spending longer over the opening does not produce worse positions; in Bullet it produces slightly
better ones, swamped by a 16-point rise in flag risk. The invalid analysis hides this: among Bullet
games that ended normally, slow play appears to help by 5.12 points, nearly double the correct
figure.

**Two rival explanations fail when measured.** Not rating: `burn_diff` correlates with the rating gap
at only r = -0.017, and its coefficient shifts 0.97% when the gap is controlled for. Nor opening
familiarity - the objection that fast players simply know the line: inside the most-played third of
ten-ply sequences the penalty is as large as in the middle third (-14.73 against -12.74 in Bullet).

**A prediction that could have failed.** Games at 180+0 and 180+2 start with the same three minutes,
so only the clock economy differs: a clock-management penalty must shrink when time is handed back,
while a positional one would not move. Naively it falls from 9.56 to 7.53 points, but the two groups
differ by 87 Elo and that is not significant. Since players choose their time control, we matched on
how likely each was to choose it - a logistic regression on both ratings, nearest neighbours within a
0.01 caliper. Matching removes the rating gap entirely, 87 Elo to 0.0 across 61,602 pairs, and the
shrinkage grows to 4.06 points, CI [+0.69, +7.11]. The prediction holds.

### Visualization

Figure 1 breaks the headline down by speed class and rating band on shared axes; the decline appears
in every band, steepest in Bullet. Figure 2 is the decomposition, board outcomes in blues and flag
outcomes in oranges, where the oranges cross and the blues do not. Figure 3 puts our curve on H1's
axes, Figure 4 the increment comparison band by band. Palettes are colourblind-safe and every title
states the finding.

### Impediments

Clock readings are accurate only to the second, so in Bullet the first five moves are mostly zeros
and ones, blunting that estimate rather than inflating it. Server rounding produced negative think
times in 0.62% of games, which we drop. The collider was the real obstacle, handled by redefining the
outcome; propensity matching balances the increment groups on rating but not on the unobserved.

One limitation bounds what this licenses. Time spent in the opening may be a trait rather than a
choice: some players are simply slower. Our design varies the cost of thinking, not the player doing
it. So slow openings go together with losing and the connection runs through the clock - but we
cannot tell a given player that opening faster would win them more games.
