
from pathlib import Path
import json

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ai_engine.train_baseline import load_split


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "dataset" / "processed" / "include50_sequences"
MODEL_DIR = PROJECT_ROOT / "models"

TRAIN_DIR = DATASET_ROOT / "train"
VALIDATION_DIR = DATASET_ROOT / "validation"

OUTPUT_PATH = MODEL_DIR / "include50_svm_regularization_results.json"

# Pose + hands + presence flags.
# The pooled vector contains 1666 means followed by 1666 standard deviations.
FRAME_INDICES = np.concatenate([
    np.arange(0, 132),
    np.arange(1536, 1666),
])

FEATURE_INDICES = np.concatenate([
    FRAME_INDICES,
    FRAME_INDICES + 1666,
])

# Lower C means stronger regularization.
C_VALUES = [0.01, 0.1, 0.3, 1.0, 3.0]


def create_model(c_value):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=c_value,
            class_weight="balanced"
        ))
    ])


def main():
    print("SignConnect AI - SVM Regularization Experiment")
    print("=" * 55)

    # Load training and validation only.
    X_train, y_train = load_split(TRAIN_DIR)
    X_val, y_val = load_split(VALIDATION_DIR)

    # Apply the same pose-and-hands features as the previous experiment.
    X_train = X_train[:, FEATURE_INDICES]
    X_val = X_val[:, FEATURE_INDICES]

    print("\nDataset summary")
    print("-" * 55)
    print(f"Training sequences:   {len(X_train)}")
    print(f"Validation sequences: {len(X_val)}")
    print(f"Feature dimensions:   {X_train.shape[1]}")

    results = []

    for c_value in C_VALUES:
        print(f"\nTraining SVM with C={c_value}")
        print("-" * 40)

        model = create_model(c_value)
        model.fit(X_train, y_train)

        train_predictions = model.predict(X_train)
        val_predictions = model.predict(X_val)

        train_accuracy = accuracy_score(y_train, train_predictions)
        train_macro_f1 = f1_score(
            y_train,
            train_predictions,
            average="macro",
            zero_division=0
        )

        val_accuracy = accuracy_score(y_val, val_predictions)
        val_macro_f1 = f1_score(
            y_val,
            val_predictions,
            average="macro",
            zero_division=0
        )

        result = {
            "C": c_value,
            "training_accuracy": float(train_accuracy),
            "training_macro_f1": float(train_macro_f1),
            "validation_accuracy": float(val_accuracy),
            "validation_macro_f1": float(val_macro_f1),
            "accuracy_gap": float(train_accuracy - val_accuracy),
            "macro_f1_gap": float(train_macro_f1 - val_macro_f1),
        }

        results.append(result)

        print(
            f"Training accuracy:   {train_accuracy:.4f} "
            f"({train_accuracy * 100:.2f}%)"
        )
        print(f"Training macro F1:   {train_macro_f1:.4f}")
        print(
            f"Validation accuracy: {val_accuracy:.4f} "
            f"({val_accuracy * 100:.2f}%)"
        )
        print(f"Validation macro F1: {val_macro_f1:.4f}")
        print(f"Accuracy gap:        {train_accuracy - val_accuracy:.4f}")

    # Sort by validation macro F1 for inspection.
    ranked_results = sorted(
        results,
        key=lambda item: item["validation_macro_f1"],
        reverse=True
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    output = {
        "experiment": "SVM regularization comparison",
        "features": "pose + hands + presence flags",
        "feature_dimensions": int(X_train.shape[1]),
        "training_sequences": int(len(X_train)),
        "validation_sequences": int(len(X_val)),
        "test_set_used": False,
        "results": results,
        "ranked_by_validation_macro_f1": ranked_results,
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\nFinal comparison")
    print("=" * 75)
    print(
        f"{'C':>8} {'Train Acc':>12} {'Val Acc':>12} "
        f"{'Train F1':>12} {'Val F1':>12} {'F1 Gap':>10}"
    )

    for item in results:
        print(
            f"{item['C']:>8.2f} "
            f"{item['training_accuracy']:>12.4f} "
            f"{item['validation_accuracy']:>12.4f} "
            f"{item['training_macro_f1']:>12.4f} "
            f"{item['validation_macro_f1']:>12.4f} "
            f"{item['macro_f1_gap']:>10.4f}"
        )

    print("\nResults saved to:")
    print(OUTPUT_PATH)

    print("\nThe test dataset was not used.")


if __name__ == "__main__":
    main()
