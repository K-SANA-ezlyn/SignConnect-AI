
from pathlib import Path
import json

import joblib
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

METRICS_PATH = MODEL_DIR / "include50_feature_comparison.json"
BODY_HANDS_MODEL_PATH = MODEL_DIR / "include50_svm_body_hands.joblib"

# Original per-frame feature layout:
# Pose:          0:132
# Face:        132:1536
# Left hand:  1536:1599
# Right hand: 1599:1662
# Flags:      1662:1666
#
# Each pooled vector contains:
# First 1666 values: temporal means
# Next 1666 values: temporal standard deviations

FULL_FEATURE_INDICES = np.arange(3332)

BODY_HANDS_FRAME_INDICES = np.concatenate([
    np.arange(0, 132),       # Pose
    np.arange(1536, 1666),   # Both hands and presence flags
])

BODY_HANDS_FEATURE_INDICES = np.concatenate([
    BODY_HANDS_FRAME_INDICES,
    BODY_HANDS_FRAME_INDICES + 1666,
])


def create_model():
    """Create the same SVM pipeline for each experiment."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced"
        ))
    ])


def evaluate_variant(name, indices, X_train, y_train, X_val, y_val):
    """Train and evaluate one feature configuration."""
    print(f"\nExperiment: {name}")
    print("-" * 48)

    train_features = X_train[:, indices]
    validation_features = X_val[:, indices]

    print(f"Feature dimensions: {train_features.shape[1]}")

    model = create_model()
    model.fit(train_features, y_train)

    predictions = model.predict(validation_features)

    accuracy = accuracy_score(y_val, predictions)
    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    print(f"Validation accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Validation macro F1: {macro_f1:.4f}")

    return model, {
        "feature_configuration": name,
        "feature_dimensions": int(train_features.shape[1]),
        "validation_accuracy": float(accuracy),
        "validation_macro_f1": float(macro_f1),
    }


def main():
    print("SignConnect AI - Feature Ablation Experiment")
    print("=" * 52)

    # Load the same training and validation data used by the baseline.
    # The test split is deliberately not loaded.
    X_train, y_train = load_split(TRAIN_DIR)
    X_val, y_val = load_split(VALIDATION_DIR)

    if set(y_train) != set(y_val):
        raise ValueError(
            "Training and validation class labels do not match."
        )

    results = []

    # Experiment 1: all features.
    _, full_result = evaluate_variant(
        "Full features (pose + face + hands + flags)",
        FULL_FEATURE_INDICES,
        X_train,
        y_train,
        X_val,
        y_val
    )
    results.append(full_result)

    # Experiment 2: pose + hands + presence flags, without face.
    body_hands_model, body_hands_result = evaluate_variant(
        "Pose + hands + presence flags (no face)",
        BODY_HANDS_FEATURE_INDICES,
        X_train,
        y_train,
        X_val,
        y_val
    )
    results.append(body_hands_result)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(body_hands_model, BODY_HANDS_MODEL_PATH)

    comparison = {
        "experiment": "INCLUDE-50 feature ablation",
        "training_sequences": int(len(X_train)),
        "validation_sequences": int(len(X_val)),
        "test_set_used": False,
        "classifier": "RBF SVM, C=1.0, class_weight=balanced",
        "pooling": "temporal mean and standard deviation",
        "results": results,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(comparison, file, indent=4)

    print("\nComparison summary")
    print("=" * 52)

    for result in results:
        print(f"\n{result['feature_configuration']}")
        print(f"  Accuracy: {result['validation_accuracy']:.4f}")
        print(f"  Macro F1: {result['validation_macro_f1']:.4f}")

    print("\nSaved comparison metrics:")
    print(METRICS_PATH)

    print("\nSaved pose-and-hands model:")
    print(BODY_HANDS_MODEL_PATH)

    print("\nThe test dataset was not used.")


if __name__ == "__main__":
    main()
