# The dataset

`lichess_full_1M.csv` - 1,000,000 rated games from the Lichess database for
May 2026. 2.13 GB, one row per game. Every hypothesis uses it.

`build_full_database.py` is what produced it. You do not need to run it; just
download the CSV.

## Get it

Take `lichess_full_1M.csv` from the project Google Drive folder:

<https://drive.google.com/drive/folders/1Mv8i_8PBQ2sio7p3GbsKEmz4pLzOBVIc?usp=sharing>

Put it in `data/` at the project root. Set `CHESS_DATA_DIR` if you keep it
elsewhere. Drive will warn it cannot virus-scan a file this large.

## Columns

```
Event, Site, Date, Round, White, Black, Result, UTCDate, UTCTime,
WhiteElo, BlackElo, WhiteRatingDiff, BlackRatingDiff, WhiteTitle, BlackTitle,
ECO, Opening, TimeControl, Termination, Moves
```

`Moves` includes clock readings: `1. d4 { [%clk 0:00:30] } 1... Nf6 ...`.
`Result` is `1-0`, `0-1` or `1/2-1/2`. `ECO` and `Opening` are per game, not per
player.

## Rebuilding it instead

Only needed for a different sample size or month.

1. Get `lichess_db_standard_rated_2026-05.pgn.zst` from
   <https://database.lichess.org/> (29.7 GB compressed).
2. Do not unpack it. The script streams it.
3. Put it next to the script, or edit `SRC` at the top, then:

```bash
pip install zstandard
python build_full_database.py 1000000 lichess_full_1M.csv
```

Writes the CSV and `train_ids.txt` beside itself. Takes a few hours.

Games are picked by hashing the game ID into 100 buckets. Buckets 0-79 are the
pool this file draws from; 80-99 are reserved so a later test set cannot overlap
it. A second hash keeps about one game in five, spreading the sample across the
whole month. Both are fixed functions of the ID, so a re-run reproduces the same
file. Buckets 80-99 have never been used.

## Engine evaluation database

Only step 3 of H1 needs this, and only once.

Get `lichess_db_eval.jsonl.zst` from <https://database.lichess.org/>. About
21 GB compressed, 119 GB unpacked, so do not unpack it. Put it in
`lichess_evaluations/` at the project root, or set `CHESS_EVAL_DIR`.

One JSON record per position, keyed by FEN, holding an engine score in
centipawns. It only holds positions users asked to have analyzed, so it covers
common openings far better than rare ones. Measure coverage before relying on
it: `code/H1/step3_engine_evals/measure_eval_coverage.py`.

## Known issues

- Ratings pile up at 1500, where new accounts start.
- The higher-rated player wins about 51% of the time when ratings are within 25
  points and about 84% at a gap of 500, so any question about what predicts the
  result has to hold the gap fixed or it just measures the gap.
- One month, one site. It describes Lichess in May 2026, not chess.
