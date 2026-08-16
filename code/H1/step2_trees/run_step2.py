"""Runs step 2 of the H1 pipeline: decision tree and boosted trees.

Runs the four scripts below in order, skipping any that already finished.

    train_trees_by_n.py       both tree models per N -> results/H1/
    plot_tree_vs_logreg.py    -> the three-model comparison figure
    plot_lift_over_baseline.py    -> points above the baseline
    plot_confusion_at_n10.py  -> what each model predicts at N=10

This step reuses step 1's features, labels and train/test split, so step 1 has
to have run first. Expect about 10 minutes the first time.

Two scripts here are deliberately left out because they answer a question
rather than feed the pipeline: robustness_check_trees.py re-fits loosened trees
at N=40 to show the flat result is not a pruning artifact, and
profile_boosted_fit_time.py was used to size the boosted model. Run either
directly if you want its output.

Run:  python run_step2.py
      python run_step2.py --list      show what would run and why
      python run_step2.py --force     re-run everything
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import paths  # noqa: E402
import runner  # noqa: E402

STAGES = [
    runner.Stage(
        name="train",
        script=str(HERE / "train_trees_by_n.py"),
        outputs=[
            paths.RESULTS / "tree_metrics_by_n.csv",
            paths.RESULTS / "tree_confusion_at_selected_n.json",
            paths.RESULTS / "tree_evaluation_summary.json",
        ],
        params=runner.read_constants(
            HERE / "train_trees_by_n.py",
            ["N_GRID", "CONFUSION_N", "BOOST_TRAIN_SUBSAMPLE", "MAX_BOOST_FEATURES"],
        ),
        note="trains 17 single trees and 17 boosted models, about 10 minutes",
    ),
    runner.Stage(
        name="plot_compare",
        script=str(HERE / "plot_tree_vs_logreg.py"),
        outputs=[paths.FIGURES / "h1_tree_vs_logreg_accuracy_vs_n.png"],
    ),
    runner.Stage(
        name="plot_lift",
        script=str(HERE / "plot_lift_over_baseline.py"),
        outputs=[paths.FIGURES / "h1_lift_over_baseline.png"],
    ),
    runner.Stage(
        name="plot_confusion",
        script=str(HERE / "plot_confusion_at_n10.py"),
        outputs=[paths.FIGURES / "h1_confusion_at_n10.png"],
    ),
]


def preflight():
    needed = {
        "feature matrix": paths.FEATURE_MATRIX,
        "labels": paths.LABELS,
        "train/test split": paths.SPLIT_INDICES,
    }
    missing = [name for name, path in needed.items() if not path.exists()]
    if missing:
        return (
            f"Step 1 has not produced the {', '.join(missing)} yet.\n"
            f"Run step 1 first:  cd ../step1_move_tokens && python run_step1.py"
        )
    return None


if __name__ == "__main__":
    raise SystemExit(
        runner.run_all("Step 2: decision tree and boosted trees", STAGES, preflight)
    )
