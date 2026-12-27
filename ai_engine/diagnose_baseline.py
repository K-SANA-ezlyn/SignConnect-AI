
from pathlib import Path
import json

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from ai_engine.train_baseline import load_split


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "dataset" / "processed" / "include50_sequences"
MODEL_DIR = PROJECT_ROOT / "models"

TRAIN_DIR = DATASET_ROOT / "train"
VALIDATION_DIR = DATASET_ROOT / "validation"

MODEL_PATH = MODEL_DIR / "include50_svm_body_hands.joblib"
OUTPUT_PATH = MODEL_DIR / "include50_model_diagnostics.json"

# Pose + left hand + right hand + presence flags.
# The pooled feature vector contains means followed by standard deviations.
FRAME_INDICES = np.concatenate([
    np.arange(0, 132),
    np.arange(1536, 1666),
])

FEATURE_INDICES = np.concatenate([
    FRAME_INDICES,
    FRAME_INDICES + 1666,
])


def main():
    print("SignConnect AI - Model Diagnostics")
    print("=" * 48)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)

    X_train, y_train = load_split(TRAIN_DIR)
    X_val, y_val = load_split(VALIDATION_DIR)

    # Select exactly the same features used during model training.
    X_train = X_train[:, FEATURE_INDICES]
    X_val = X_val[:, FEATURE_INDICES]

    print("\nFeature dimensions:", X_train.shape[1])

    # Evaluate on training data to check for overfitting.
    train_predictions = model.predict(X_train)

    train_accuracy = accuracy_score(y_train, train_predictions)
    train_macro_f1 = f1_score(
        y_train,
        train_predictions,
        average="macro",
        zero_division=0,
    )

    # Evaluate on validation data.
    val_predictions = model.predict(X_val)

    val_accuracy = accuracy_score(y_val, val_predictions)
    val_macro_f1 = f1_score(
        y_val,
        val_predictions,
        average="macro",
        zero_division=0,
    )

    print("\nTraining performance")
    print("-" * 48)
    print(f"Accuracy: {train_accuracy:.4f} ({train_accuracy * 100:.2f}%)")
    print(f"Macro F1: {train_macro_f1:.4f}")

    print("\nValidation performance")
    print("-" * 48)
    print(f"Accuracy: {val_accuracy:.4f} ({val_accuracy * 100:.2f}%)")
    print(f"Macro F1: {val_macro_f1:.4f}")

    print("\nPerformance gap")
    print("-" * 48)
    print(f"Accuracy gap: {train_accuracy - val_accuracy:.4f}")
    print(f"Macro F1 gap: {train_macro_f1 - val_macro_f1:.4f}")

    # Per-class validation report.
    classes = sorted(set(y_train))
    report = classification_report(
        y_val,
        val_predictions,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )

    print("\nPer-class validation performance")
    print("-" * 48)
    print(f"{'Class':<25} {'F1':>8} {'Support':>9}")

    for label in classes:
        class_result = report[label]
        print(
            f"{label:<25} "
            f"{class_result['f1-score']:>8.3f} "
            f"{int(class_result['support']):>9}"
        )

    # Find the most common incorrect class predictions.
    matrix = confusion_matrix(y_val, val_predictions, labels=classes)

    confusion_pairs = []

    for true_index, true_label in enumerate(classes):
        for predicted_index, predicted_label in enumerate(classes):
            count = int(matrix[true_index, predicted_index])

            if true_index != predicted_index and count > 0:
                confusion_pairs.append({
                    "actual": true_label,
                    "predicted": predicted_label,
                    "count": count,
                })

    confusion_pairs.sort(key=lambda item: item["count"], reverse=True)
    top_confusions = confusion_pairs[:15]

    print("\nMost common incorrect predictions")
    print("-" * 48)

    if not top_confusions:
        print("No incorrect predictions.")
    else:
        for item in top_confusions:
            print(
                f"Actual: {item['actual']} | "
                f"Predicted: {item['predicted']} | "
                f"Count: {item['count']}"
            )

    results = {
        "model": "INCLUDE-50 pose-and-hands SVM",
        "feature_dimensions": int(X_train.shape[1]),
        "training_sequences": int(len(X_train)),
        "validation_sequences": int(len(X_val)),
        "training_accuracy": float(train_accuracy),
        "training_macro_f1": float(train_macro_f1),
        "validation_accuracy": float(val_accuracy),
        "validation_macro_f1": float(val_macro_f1),
        "accuracy_gap": float(train_accuracy - val_accuracy),
        "macro_f1_gap": float(train_macro_f1 - val_macro_f1),
        "validation_classification_report": report,
        "top_confusions": top_confusions,
        "test_set_used": False,
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nDiagnostics saved to:")
    print(OUTPUT_PATH)

    print("\nThe test dataset was not used.")


if __name__ == "__main__":
    main()
