
from pathlib import Path
import json

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "dataset" / "processed" / "include50_sequences"
MODEL_DIR = PROJECT_ROOT / "models"

TRAIN_DIR = DATASET_ROOT / "train"
VALIDATION_DIR = DATASET_ROOT / "validation"

MODEL_PATH = MODEL_DIR / "include50_svm_baseline.joblib"
METRICS_PATH = MODEL_DIR / "include50_svm_baseline_metrics.json"


def read_label(data):
    """Read a label stored as a NumPy scalar."""
    value = data["label"].item()

    if isinstance(value, bytes):
        value = value.decode("utf-8")

    return str(value)


def sequence_to_features(sequence):
    """
    Convert a variable-length landmark sequence into a fixed-size vector.

    For every landmark feature, calculate its mean and standard deviation
    across the video frames.
    """
    if sequence.ndim != 2:
        raise ValueError(
            f"Expected a 2D sequence, received shape {sequence.shape}"
        )

    if sequence.shape[0] == 0:
        raise ValueError("Sequence contains no frames.")

    if not np.isfinite(sequence).all():
        raise ValueError("Sequence contains NaN or infinite values.")

    mean_features = np.mean(sequence, axis=0)
    std_features = np.std(sequence, axis=0)

    return np.concatenate([mean_features, std_features]).astype(np.float32)


def load_split(split_directory):
    """Load all NPZ sequences from one dataset split."""
    files = sorted(split_directory.rglob("*.npz"))

    if not files:
        raise FileNotFoundError(
            f"No NPZ files found in: {split_directory}"
        )

    features = []
    labels = []

    print(f"\nLoading {split_directory.name}: {len(files)} sequences")

    for index, file_path in enumerate(files, start=1):
        with np.load(file_path, allow_pickle=False) as data:
            sequence = data["features"].astype(np.float32)
            label = read_label(data)

        features.append(sequence_to_features(sequence))
        labels.append(label)

        if index % 100 == 0 or index == len(files):
            print(f"  Loaded {index}/{len(files)}")

    return np.asarray(features), np.asarray(labels)


def main():
    print("SignConnect AI - INCLUDE-50 SVM Baseline")
    print("=" * 48)

    # Load training and validation data only.
    X_train, y_train = load_split(TRAIN_DIR)
    X_validation, y_validation = load_split(VALIDATION_DIR)

    print("\nDataset summary")
    print("-" * 48)
    print(f"Training sequences:   {len(X_train)}")
    print(f"Validation sequences: {len(X_validation)}")
    print(f"Training classes:     {len(np.unique(y_train))}")
    print(f"Feature dimensions:   {X_train.shape[1]}")

    train_classes = set(y_train)
    validation_classes = set(y_validation)

    unknown_classes = validation_classes - train_classes

    if unknown_classes:
        raise ValueError(
            f"Validation contains unknown training labels: {unknown_classes}"
        )

    if len(train_classes) != 50:
        raise ValueError(
            f"Expected 50 training classes, found {len(train_classes)}."
        )

    # Scaling is fitted on training data only because it is inside
    # the sklearn Pipeline.
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced"
        ))
    ])

    print("\nTraining SVM classifier...")
    model.fit(X_train, y_train)
    print("Training complete.")

    print("\nEvaluating on validation data...")
    predictions = model.predict(X_validation)

    accuracy = accuracy_score(y_validation, predictions)
    macro_f1 = f1_score(
        y_validation,
        predictions,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        y_validation,
        predictions,
        labels=sorted(train_classes),
        output_dict=True,
        zero_division=0
    )

    print("\nValidation results")
    print("-" * 48)
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nPer-class results")
    print(classification_report(
        y_validation,
        predictions,
        labels=sorted(train_classes),
        zero_division=0
    ))

    # Save the model and metrics.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    metrics = {
        "model": "SVM with RBF kernel",
        "feature_method": "temporal mean and standard deviation",
        "training_sequences": int(len(X_train)),
        "validation_sequences": int(len(X_validation)),
        "number_of_classes": int(len(train_classes)),
        "feature_dimensions": int(X_train.shape[1]),
        "validation_accuracy": float(accuracy),
        "validation_macro_f1": float(macro_f1),
        "classification_report": report,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nSaved files")
    print("-" * 48)
    print(f"Model:   {MODEL_PATH}")
    print(f"Metrics: {METRICS_PATH}")
    print("\nThe test dataset was not used.")


if __name__ == "__main__":
    main()
