
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = PROJECT_ROOT / "dataset" / "processed" / "include50_sequences" / "train"
OUTPUT_DIR = PROJECT_ROOT / "models"
OUTPUT_FILE = OUTPUT_DIR / "include50_svm_cross_validation.json"

C_VALUES = [0.01, 0.1, 0.3, 1.0, 3.0]
N_SPLITS = 5
RANDOM_STATE = 42

# Keep pose, both hands, and the four landmark-presence flags.
# Exclude face landmarks.
SELECTED_FRAME_INDICES = np.concatenate([
    np.arange(0, 132),
    np.arange(1536, 1666),
])


def sequence_to_features(features):
    """Convert a variable-length sequence into mean and std features."""
    features = np.asarray(features, dtype=np.float32)

    if features.ndim != 2 or features.shape[1] != 1666:
        raise ValueError(
            f"Expected sequence shape (frames, 1666), got {features.shape}"
        )

    mean_features = np.mean(features, axis=0)
    std_features = np.std(features, axis=0)

    return np.concatenate([mean_features, std_features])


def load_training_data():
    files = sorted(TRAIN_DIR.rglob("*.npz"))

    if not files:
        raise FileNotFoundError(f"No NPZ files found in {TRAIN_DIR}")

    X = []
    y = []

    for file_path in files:
        with np.load(file_path, allow_pickle=True) as data:
            sequence = data["features"]
            label = str(data["label"].item())

        pooled_features = sequence_to_features(sequence)
        X.append(pooled_features)
        y.append(label)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)

    # Apply the same pose + hands + presence selection used in
    # the earlier feature comparison and regularization experiments.
    selected_indices = np.concatenate([
        SELECTED_FRAME_INDICES,
        SELECTED_FRAME_INDICES + 1666,
    ])

    X = X[:, selected_indices]

    return X, y


def main():
    print("Loading training sequences...")
    X, y = load_training_data()

    print(f"Training sequences: {len(y)}")
    print(f"Number of classes: {len(np.unique(y))}")
    print(f"Selected feature dimensions: {X.shape[1]}")

    class_counts = {
        label: int(np.sum(y == label))
        for label in np.unique(y)
    }

    minimum_class_count = min(class_counts.values())

    if minimum_class_count < N_SPLITS:
        raise ValueError(
            f"5-fold CV requires at least 5 samples per class. "
            f"Smallest class has {minimum_class_count}."
        )

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    results = []

    for c_value in C_VALUES:
        print(f"\nRunning cross-validation for C={c_value}...")

        model = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(
                kernel="rbf",
                C=c_value,
                class_weight="balanced",
            )),
        ])

        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring={
                "accuracy": "accuracy",
                "macro_f1": "f1_macro",
            },
            return_train_score=True,
            n_jobs=1,
        )

        fold_results = []

        for fold_index in range(N_SPLITS):
            fold_result = {
                "fold": fold_index + 1,
                "train_accuracy": float(
                    scores["train_accuracy"][fold_index]
                ),
                "validation_accuracy": float(
                    scores["test_accuracy"][fold_index]
                ),
                "train_macro_f1": float(
                    scores["train_macro_f1"][fold_index]
                ),
                "validation_macro_f1": float(
                    scores["test_macro_f1"][fold_index]
                ),
            }

            fold_results.append(fold_result)

            print(
                f"  Fold {fold_index + 1}: "
                f"accuracy={fold_result['validation_accuracy']:.4f}, "
                f"macro F1={fold_result['validation_macro_f1']:.4f}"
            )

        validation_accuracies = scores["test_accuracy"]
        validation_f1_scores = scores["test_macro_f1"]

        result = {
            "C": c_value,
            "folds": fold_results,
            "mean_validation_accuracy": float(
                np.mean(validation_accuracies)
            ),
            "std_validation_accuracy": float(
                np.std(validation_accuracies, ddof=1)
            ),
            "mean_validation_macro_f1": float(
                np.mean(validation_f1_scores)
            ),
            "std_validation_macro_f1": float(
                np.std(validation_f1_scores, ddof=1)
            ),
            "mean_train_accuracy": float(
                np.mean(scores["train_accuracy"])
            ),
            "mean_train_macro_f1": float(
                np.mean(scores["train_macro_f1"])
            ),
        }

        results.append(result)

        print(
            f"  Mean accuracy: "
            f"{result['mean_validation_accuracy']:.4f} "
            f"+/- {result['std_validation_accuracy']:.4f}"
        )
        print(
            f"  Mean macro F1: "
            f"{result['mean_validation_macro_f1']:.4f} "
            f"+/- {result['std_validation_macro_f1']:.4f}"
        )

    results.sort(
        key=lambda item: item["mean_validation_macro_f1"],
        reverse=True,
    )

    output = {
        "experiment": "5-fold stratified SVM cross-validation",
        "training_sequences": int(len(y)),
        "number_of_classes": int(len(np.unique(y))),
        "feature_dimensions": int(X.shape[1]),
        "feature_groups": "pose, left hand, right hand, presence flags",
        "folds": N_SPLITS,
        "random_state": RANDOM_STATE,
        "C_values": C_VALUES,
        "ranking_metric": "mean_validation_macro_f1",
        "results": results,
        "limitations": [
            "Cross-validation uses random video-level stratification.",
            "Signer-independent evaluation is not possible because "
            "signer IDs are unavailable.",
            "Fold validation scores are not results from the held-out "
            "INCLUDE-50 test split.",
        ],
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\nCross-validation ranking:")
    for rank, result in enumerate(results, start=1):
        print(
            f"{rank}. C={result['C']}: "
            f"macro F1={result['mean_validation_macro_f1']:.4f} "
            f"+/- {result['std_validation_macro_f1']:.4f}"
        )

    print(f"\nResults saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
