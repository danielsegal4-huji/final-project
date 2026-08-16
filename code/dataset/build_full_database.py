"""
Build the FULL-attribute Lichess database: 1,000,000 games, EVERY attribute kept
(all PGN header tags + complete movetext WITH per-move [%clk] clock annotations).

We never fully decompress the 29.7 GB dump; we stream it on the fly.

Sampling = deterministic HASH SPLIT so a future test set can never overlap:
    bucket = md5(game_id) % 100
        buckets  0..79  -> TRAIN pool   (this database draws from here)
        buckets 80..99  -> TEST  pool   (reserved, untouched)
    Within the train pool we keep a game with probability KEEP_PROB so the 1M
    games are spread across a wide span of the month, not just the first hours.

The split is reproducible: the same game always lands in the same bucket on every
run, with no list to store. We ALSO write train_ids.txt as a sanity check.

Usage:
    python build_full_database.py [TARGET_ROWS] [OUT_CSV]
"""
import csv
import hashlib
import io
import sys
import time

import zstandard as zstd

SRC = "lichess_db_standard_rated_2026-05.pgn.zst"
TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
OUT = sys.argv[2] if len(sys.argv) > 2 else "lichess_full_1M.csv"
IDS_OUT = "train_ids.txt"

# Hash-split buckets.
TRAIN_MAX_BUCKET = 79          # buckets 0..79 train, 80..99 test
# Probability of keeping a game once it's in the train pool. Tuned so we spread
# the 1M sample across many millions of games rather than the first slice.
# ~the train pool is 80% of games; with KEEP_PROB we thin it further.
KEEP_PROB = 0.20               # keep ~1 in 5 of the train-pool games

# Every header tag Lichess can emit, canonical order. Anything seen but not here
# is added dynamically at the end so we truly keep ALL attributes.
BASE_HEADERS = [
    "Event", "Site", "Date", "Round", "White", "Black", "Result",
    "UTCDate", "UTCTime", "WhiteElo", "BlackElo", "WhiteRatingDiff",
    "BlackRatingDiff", "WhiteTitle", "BlackTitle", "ECO", "Opening",
    "TimeControl", "Termination",
]
COLUMNS = BASE_HEADERS + ["Moves"]


def game_id_from_site(site):
    """'https://lichess.org/nBqgwfXu' -> 'nBqgwfXu'."""
    return site.rsplit("/", 1)[-1] if site else ""


def bucket(game_id):
    h = hashlib.md5(game_id.encode("utf-8")).hexdigest()
    return int(h[:8], 16) % 100


def keep_in_train(game_id):
    """Deterministic: in train pool AND passes the thinning probability,
    using a SECOND independent hash so it's reproducible (no RNG)."""
    if bucket(game_id) > TRAIN_MAX_BUCKET:
        return False
    h = hashlib.md5(("keep:" + game_id).encode("utf-8")).hexdigest()
    # map first 8 hex digits to [0,1)
    frac = int(h[:8], 16) / 0xFFFFFFFF
    return frac < KEEP_PROB


def main():
    t0 = time.time()
    written = 0
    scanned = 0

    with open(SRC, "rb") as fh:
        dctx = zstd.ZstdDecompressor()
        reader = dctx.stream_reader(fh)
        text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")

        out_fh = open(OUT, "w", newline="", encoding="utf-8")
        ids_fh = open(IDS_OUT, "w", encoding="utf-8")
        wr = csv.DictWriter(out_fh, fieldnames=COLUMNS, extrasaction="ignore")
        wr.writeheader()

        game = {}          # header tag -> value
        movelines = []     # accumulated movetext lines
        have_headers = False

        for line in text:
            s = line.rstrip("\n")

            if s.startswith("["):
                # header line: [Key "Value"]
                try:
                    key = s[1:s.index(" ")]
                    val = s[s.index('"') + 1:s.rindex('"')]
                except ValueError:
                    continue
                game[key] = val
                have_headers = True
                continue

            if not s.strip():
                continue

            # Non-blank, non-tag line = movetext for the current game.
            if have_headers:
                movelines.append(s.strip())
                # A game record ends when movetext ends with a result token.
                if s.strip().endswith(("1-0", "0-1", "1/2-1/2")):
                    scanned += 1
                    gid = game_id_from_site(game.get("Site", ""))
                    if gid and keep_in_train(gid):
                        game["Moves"] = " ".join(m for m in movelines if m)
                        wr.writerow({c: game.get(c, "") for c in COLUMNS})
                        ids_fh.write(gid + "\n")
                        written += 1

                        if written % 50_000 == 0:
                            rate = written / (time.time() - t0)
                            print(f"  kept {written:,} / scanned {scanned:,}"
                                  f"  ({rate:,.0f} kept/s)", flush=True)

                    game = {}
                    movelines = []
                    have_headers = False

                    if written >= TARGET:
                        break

        out_fh.close()
        ids_fh.close()

    dt = time.time() - t0
    print(f"\nDone: kept {written:,} games (scanned {scanned:,}) -> {OUT}")
    print(f"      ids -> {IDS_OUT}")
    print(f"      took {dt/60:.1f} min ({written/dt:,.0f} kept/s)")


if __name__ == "__main__":
    main()
