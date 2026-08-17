# 67978 — A Needle in a Data Haystack · Final Project

## Who and what

Course: 67978, Hebrew University. Instructor: Dafna Shahaf (dafna.shahaf@mail.huji.ac.il).
Group 53, subgroup 3. Three members: Tal Raiter, Tomer Kadosh (me), Daniel Segal.
Title: *Beyond the Rating: What Predicts a Chess Game's Outcome on Lichess?*

**Hard deadline: 22 August 2026.** The sheet in `course/projNeedle26.md` says Aug 2 with no
late days — that date is superseded; 22/08 is the live deadline.

## Deliverables (from course/projNeedle26.md — this is the authoritative spec)

Three files, group number in every filename. Points are deducted for non-compliance.

- `writeup_group53.pdf` — **6 pages, figures not counted**
- `noimages_group53.pdf` — identical document with images stripped, to prove the page count
- `code_group53.zip`

Required writeup structure: title · team info (name, email, CS id) · Domain · Data (size,
structure, source, issues/biases and what was done about them) · **then, for each problem**:
problem description → solution (method, algorithm, parameters *with justification*) →
Evaluation, which itself has five parts: Evaluation Criteria, Setup, Results, Visualization,
Impediments · Future Work · brief conclusion.

The Evaluation Criteria bullet asks how we made sure findings are not spurious, and — if there
is a prediction model — **what baselines** we compare against and **how ground truth was
obtained**. Treat baselines as mandatory, not optional.

Grading: execution and implementation **50%** · visualizations **25%** · ambition, creativity,
difficulty **15%** · writing **10%**.

No dataset restriction and no method restriction are imposed anywhere in the spec. Prefer
syllabus methods anyway — 50% is execution and every choice has to be defensible out loud.

A demo is **recommended, not required**. Streamlit is therefore an ambition play competing for
time against the 50%, not a requirement.

## Where things stand

The milestone (`course/milestone_53_3.md`) scored **100/100**. Feedback praised the topic, the
data description, and both charts, and asked to show it to next year's students. That milestone
covered only title, team, domain, data, and two sanity-check charts. **Nothing that carries real
grade weight has been graded yet.** Do not treat the 100 as evidence the analyses will hold up.

Delivered so far:

- Domain and problem framing
- Data section (1M-game sample, 2.13 GB, streamed from the ~90M-game May 2026 Lichess dump)
- Reality check 1 — rating histogram, bell-shaped, median 1655, honest spike at the 1500 default
- Reality check 2 — win rate vs rating gap, ~51% at parity rising to ~84% at a 500-point gap

Note: those two charts are *data sanity checks*, not results of a method. In the spec,
"Visualization" sits inside Evaluation and means visualize **your results**. Do not assume the
reality checks earn points against the 25%.

## The three hypotheses

**H1 (Tal) — how few moves predict the winner?** Claims a "knee": the first few moves carry most
of the predictive signal. Restricted to evenly-rated games (both players within ~70 Elo) so the
result cannot be explained by a rating gap; predict the winner from the first N opening moves;
find where the accuracy-vs-N curve flattens.

**H2 (Daniel) — do winning openings vanish at high ratings?** Claims that reliably-winning
openings are a beginner phenomenon. Within each rating band, measure the spread of win rates
across openings, and test whether that spread collapses as rating rises.

**H3 (mine) — UNDEFINED. This is the open work.**

Constraints on H3:
- Must stay inside the opening-phase framing the milestone already commits to publicly.
- Must not overlap H1 or H2. Between them they claim: first-N SAN moves, ECO code and opening
  name, both Elo values, rating gap, and the result.
- Must fit roughly **1.3–1.5 pages** of text. Six pages minus domain, data, future work and
  conclusion, split three ways. A question needing three pages of caveats is disqualified on
  format alone.
- Must have a stated success criterion and a way to show the finding is not chance.
- Must produce at least one visualization worth grading.
- Must be executable in about four working days.

The milestone's Problem Description says the project proceeds "through two hypotheses." That
sentence needs editing when H3 lands. Match the existing voice exactly — the lecturer already
praised it.

## Open questions blocking H3

Unanswered as of this writing. Ask me rather than assuming:

- Is the 1M sample parsed into a tidy table yet, or still raw PGN?
- Are per-move clock readings parsed into numbers, or still `{[%clk ...]}` comments in the
  move text?
- Has the separate non-overlapping test batch actually been extracted, or is it still a plan?
- Which variables do H1 and H2 *implementations* consume — specifically clock/time-per-move,
  TimeControl category, Termination reason, colour, player identity, date/time?
- Is anything in the project graph-based? The syllabus leans hard on community detection and
  link analysis, and the 15% ambition score notices a graph course project with no graph.
- Does "opening phase" mean strictly the move sequence, or anything happening *during* the
  opening — e.g. clock burn in the first 10 moves? This single answer determines what H3 can be.
- Which methods has the professor genuinely covered in class, not just uploaded slides for?

## Data

Lichess public database (database.lichess.org), May 2026 file, ~90M games, ~30 GB compressed
and >200 GB unpacked. Read as a stream, stopping after 1,000,000 games (2.13 GB). Selection is
by a fixed rule on game ID, so it is reproducible and a disjoint test batch can be carved out.

Fields kept: both usernames, both ratings, rating deltas, result, opening name, ECO code, time
control, termination, date and time, player titles, and full move list with clock readings.

The file contains **no engine evaluation of move quality** — that is a separate Lichess release.
Do not propose anything requiring centipawn loss unless that separate dataset is downloaded.

## Course visualization principles

The visualization material names six principles used as the rubric for visuals: Scale,
Conditioning, Perception, Transformations, Context, Smoothing. The one gap identified in the
milestone charts was **conditioning** — plots should be broken out by relevant subgroups such as
game type, not shown only in aggregate. Apply this to every H3 figure.

## Reference material in `course/`

Converted from the originals, which were misnamed: most were zip archives of per-page
`.jpeg` + `.txt`, three were plain UTF-8 text with a `.pdf` extension. Slide decks carry
`## Page N` headers — **always cite the page number** when quoting.

| File | What it is |
|---|---|
| `projNeedle26.md` | Project instructions. Authoritative on requirements and grading. |
| `milestone_53_3.md` | Our submitted milestone. Not an instruction sheet. |
| `Evaluations26.md` | Evaluation and experimentation lecture, 81 slides. |
| `stats26.md` | Empirical frameworks and experiments. |
| `Visualization-long26.md` | Visualization lecture. |
| `03Community26.md` | Community detection, 61 slides. |
| `4-Link26.md` | Link analysis — PageRank, HITS. |
| `RecSys26.md` | Recommender systems, 56 slides. |
| `06TextViz1.md` | Text mining and visualization, 84 slides. |
| `lecture2..6.md` | Lecture transcripts. |
| `מחט_בערימת_דאטה.md` | Full Hebrew course summary by Tali Fridman. |
| `cheat_sheet.md`, `Midterm_Quiz_.md`, `HW2_67978_2026.md` | Coursework. |
| `projPassword.md`, `Reel_Patterns_no_ids.md`, `projEnron.md` | Prior-year projects. |

**Prior-year projects are for calibrating scope and depth only.** Do not mimic their structure,
reuse their questions, or copy their framing. If something resembles one of them, say so and
drop it.

**Known loss in conversion:** diagram-heavy slides had their images discarded. If a slide's text
looks like a caption with no substance, the content was visual — say so instead of guessing, and
rasterise the original with
`pdftoppm -jpeg -r 80 -f START -l END input.pdf /tmp/out_`.

## How to work with me

- Be brutally honest. If a question is weak, confounded, or unanswerable with our data, say it
  directly. Do not soften it and do not reassure.
- Never invent data, columns, or results. If unsure whether a field exists, ask.
- Write results and interpretation **only** from numbers I actually paste back after running the
  code. No estimated or plausible-looking values, ever.
- Assume the grader asks "so what?" — every claim needs a defensible answer.
- Do not ask checkpoint questions mid-task. Flag a concern once, then continue.
- Batch clarifying questions into a single block rather than dribbling them out.
- Never put prose or explanations inside triple backticks. Those are for runnable code only.
- Respond in English.
