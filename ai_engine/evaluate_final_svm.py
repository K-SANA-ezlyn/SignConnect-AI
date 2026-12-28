
import json
from pathlib import Path

import joblib
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "dataset" / "processed" / "include50_sequences"
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODEL_DIR / "include50_svm_final_c3.joblib"
RESULTS_PATH = MODEL_DIR / "include50_svm_final_test_metrics.json"

C_VALUE = 3.0

# Pose, left hand, right hand, and presence flags.
FRAME_INDICES = np.concatenate([
    np.arange(0, 132),
    np.arange(1536, 1666),
])

FEATURE_INDICES = np.concatenate([
    FRAME_INDICES,
    FRAME_INDICES + 1666,
])


def sequence_to_features(features):
    features = np.asarray(features, dtype=np.float32)

    if features.ndim != 2 or features.shape[1] != 1666:
        raise ValueError(
            f"Expected shape (frames, 1666), got {features.shape}"
        )

    mean_features = np.mean(features, axis=0)
    std_features = np.std(features, axis=0)

    pooled = np.concatenate([mean_features, std_features])

    return pooled[FEATURE_INDICES]


def load_split(split_name):
    split_dir = DATA_DIR / split_name
    files = sorted(split_dir.rglob("*.npz"))

    if not files:
        raise FileNotFoundError(
            f"No NPZ files found in {split_dir}"
        )

    X = []
    y = []

    for file_path in files:
        with np.load(file_path, allow_pickle=True) as data:
            features = data["features"]
            label = str(data["label"].item())

        X.append(sequence_to_features(features))
        y.append(label)

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y),
    )


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading training and validation data...")
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("validation")

    X_combined = np.concatenate([X_train, X_val], axis=0)
    y_combined = np.concatenate([y_train, y_val], axis=0)

    print(f"Training sequences: {len(y_train)}")
    print(f"Validation sequences: {len(y_val)}")
    print(f"Combined sequences: {len(y_combined)}")
    print(f"Training classes: {len(np.unique(y_combined))}")
    print(f"Feature dimensions: {X_combined.shape[1]}")

    print("\nTraining final SVM with C=3.0...")

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=C_VALUE,
            class_weight="balanced",
        )),
    ])

    model.fit(X_combined, y_combined)

    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")

    # The test split is loaded only after model training is complete.
    print("\nLoading held-out test data...")
    X_test, y_test = load_split("test")

    print(f"Test sequences: {len(y_test)}")
    print(f"Test classes represented: {len(np.unique(y_test))}")

    print("\nEvaluating on the held-out test set...")
    predictions = model.predict(X_test)

    all_model_classes = sorted(np.unique(y_combined).tolist())
    observed_test_classes = sorted(np.unique(y_test).tolist())

    missing_test_classes = sorted(
        set(all_model_classes) - set(observed_test_classes)
    )

    accuracy = accuracy_score(y_test, predictions)

    # Calculate macro F1 only over classes actually represented
    # in the test split. Predictions of missing classes still count
    # as errors for the true test class.
    macro_f1 = f1_score(
        y_test,
        predictions,
        labels=observed_test_classes,
        average="macro",
        zero_division=0,
    )

    report_text = classification_report(
        y_test,
        predictions,
        labels=observed_test_classes,
        target_names=observed_test_classes,
        zero_division=0,
    )

    report_dict = classification_report(
        y_test,
        predictions,
        labels=observed_test_classes,
        target_names=observed_test_classes,
        output_dict=True,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=all_model_classes,
    )

    predicted_classes = sorted(np.unique(predictions).tolist())

    results = {
        "model": "SVM RBF",
        "C": C_VALUE,
        "feature_groups": "pose, left hand, right hand, presence flags",
        "feature_dimensions": int(X_combined.shape[1]),
        "training_sequences": int(len(y_train)),
        "validation_sequences": int(len(y_val)),
        "final_training_sequences": int(len(y_combined)),
        "test_sequences": int(len(y_test)),
        "training_classes": all_model_classes,
        "test_classes_present": observed_test_classes,
        "missing_test_classes": missing_test_classes,
        "test_accuracy": float(accuracy),
        "test_macro_f1_observed_classes": float(macro_f1),
        "classification_report": report_dict,
        "confusion_matrix_labels": all_model_classes,
        "confusion_matrix": matrix.tolist(),
        "predicted_classes": predicted_classes,
        "predicted_classes_not_present_in_test": sorted(
            set(predicted_classes) - set(observed_test_classes)
        ),
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\n" + "=" * 55)
    print("FINAL TEST RESULTS")
    print("=" * 55)

    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Test macro F1 (observed classes): {macro_f1:.4f}")

    print(
        f"\nClasses represented in test: "
        f"{len(observed_test_classes)}"
    )

    print(f"Missing test classes: {missing_test_classes}")

    print("\nPer-class classification report:")
    print(report_text)

    print(f"\nMetrics saved to: {RESULTS_PATH}")
    print(f"Final model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
