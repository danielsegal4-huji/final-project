"""Runs step 1 of the H1 pipeline: logistic regression on move tokens.

Runs the four scripts below in order, skipping any that already finished. Each
can still be run on its own if you only want that piece.

    build_labeled_move_tokens.py     the games CSV -> the labeled opening table
    build_bag_of_moves_features.py   -> the feature matrix, vocabulary, labels
    train_and_evaluate_by_n.py       one model per N -> results/H1/
    profile_game_lengths.py          how many games reach each depth
    plot_accuracy_vs_n.py            -> figures/H1/h1_accuracy_vs_n.png

profile_game_lengths.py is included because the accuracy figure annotates how
much of the population survives to each N, and it reads that file. The figure
still builds without it, just without the annotation.

Expect about 25 minutes the first time, nearly all of it in training. Later
runs skip what is already done.

Run:  python run_step1.py
      python run_step1.py --list      show what would run and why
      python run_step1.py --force     re-run everything
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402
import runner  # noqa: E402

ART = paths.ARTIFACTS

STAGES = [
    runner.Stage(
        name="tokens",
        script=str(HERE / "build_labeled_move_tokens.py"),
        outputs=[paths.TOKENS_PARQUET],
        params=runner.read_constants(
            HERE / "build_labeled_move_tokens.py",
            ["EVEN_ELO_WINDOW", "MAX_PLIES", "MIN_PLIES"],
        ),
        note="streams the 2 GB CSV, a few minutes",
    ),
    runner.Stage(
        name="features",
        script=str(HERE / "build_bag_of_moves_features.py"),
        outputs=[
            ART / "bag_of_moves_matrix.npz",
            ART / "bag_of_moves_vocab.json",
            ART / "labels.npy",
            ART / "rating_gap.npy",
            ART / "feature_build_summary.json",
        ],
        params=runner.read_constants(
            HERE / "build_bag_of_moves_features.py", ["MAX_N"]
        ),
    ),
    runner.Stage(
        name="train",
        script=str(HERE / "train_and_evaluate_by_n.py"),
        outputs=[
            paths.RESULTS / "metrics_by_n.csv",
            paths.RESULTS / "confusion_at_selected_n.json",
            paths.RESULTS / "evaluation_summary.json",
            paths.SPLIT_INDICES,
        ],
        params=runner.read_constants(
            HERE / "train_and_evaluate_by_n.py",
            ["N_GRID", "TEST_FRACTION", "RANDOM_STATE", "CONFUSION_N"],
        ),
        note="trains 17 models, about 23 minutes the first time",
    ),
    runner.Stage(
        name="coverage",
        script=str(HERE / "profile_game_lengths.py"),
        outputs=[paths.RESULTS / "game_length_coverage.csv"],
        note="measures how many games reach each depth; the figure notes it",
    ),
    runner.Stage(
        name="plot",
        script=str(HERE / "plot_accuracy_vs_n.py"),
        outputs=[paths.FIGURES / "h1_accuracy_vs_n.png"],
    ),
]


def preflight():
    if not paths.GAMES_CSV.exists():
        return (
            f"The games CSV is not at {paths.GAMES_CSV}.\n"
            f"See code/dataset/README.md for the download link, or set "
            f"CHESS_DATA_DIR to the folder holding it."
        )
    return None


if __name__ == "__main__":
    raise SystemExit(
        runner.run_all("Step 1: logistic regression on move tokens", STAGES, preflight)
    )
