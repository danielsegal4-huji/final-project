"""Shared locations for the H1 code.

Every script resolves its inputs and outputs through this module rather than
hardcoding relative paths, so the three steps can sit in separate folders and
still agree on where the dataset, the cached intermediates and the results are.

The layout assumed here:

    code/
        dataset/    the script that built the games CSV
        H1/         this file and the three step folders
    data/           lichess_full_1M.csv (see the dataset README to obtain it)
    results/H1/     metrics tables and summaries
    figures/H1/     the plots
    artifacts/H1/   cached intermediates, rebuilt by running the pipeline

Only code lives under code/, so the outputs and the datasets sit beside it
rather than inside it. Each hypothesis writes into its own subfolder of results,
figures and artifacts, named after its code folder, so nothing collides. The
games CSV is shared, so it is not nested. Everything is resolved from this
file's own location, so the scripts work wherever the project is unpacked.

The datasets are not shipped with the code and are large. Set CHESS_DATA_DIR or
CHESS_EVAL_DIR to point at them if they live somewhere else, and CHESS_OUT_DIR
to write the outputs somewhere other than the project root.
"""

import os
from pathlib import Path

H1_CODE = Path(__file__).resolve().parent
CODE = H1_CODE.parent
PROJECT = CODE.parent

# This hypothesis owns a subfolder of each output directory, named after the
# code folder, so H2 and H3 can write alongside without clashing.
HYPOTHESIS = H1_CODE.name

# Outputs. CHESS_OUT_DIR moves all of them together.
OUT = Path(os.environ.get("CHESS_OUT_DIR", PROJECT))
ARTIFACTS = OUT / "artifacts" / HYPOTHESIS
RESULTS = OUT / "results" / HYPOTHESIS
FIGURES = OUT / "figures" / HYPOTHESIS

# The games CSV is shared by every hypothesis, so it sits at the project root.
DATA = Path(os.environ.get("CHESS_DATA_DIR", PROJECT / "data"))
GAMES_CSV = DATA / "lichess_full_1M.csv"

# The engine evaluation database, only needed by the third approach and only once.
EVAL_DIR = Path(os.environ.get("CHESS_EVAL_DIR", PROJECT / "lichess_evaluations"))
EVAL_ZST = EVAL_DIR / "lichess_db_eval.jsonl.zst"

# Step 1 intermediates that steps 2 and 3 read as well.
TOKENS_PARQUET = ARTIFACTS / "h1_labeled_move_tokens.parquet"
FEATURE_MATRIX = ARTIFACTS / "bag_of_moves_matrix.npz"
FEATURE_VOCAB = ARTIFACTS / "bag_of_moves_vocab.json"
LABELS = ARTIFACTS / "labels.npy"
RATING_GAP = ARTIFACTS / "rating_gap.npy"
SPLIT_INDICES = ARTIFACTS / "models" / "split_indices.npz"
MODELS = ARTIFACTS / "models"


def ensure_dirs():
    """Create the output folders if they are not there yet."""
    for d in (ARTIFACTS, RESULTS, FIGURES, MODELS):
        d.mkdir(parents=True, exist_ok=True)
