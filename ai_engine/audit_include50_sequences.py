
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SEQUENCE_ROOT = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "include50_sequences"
)

REPORT_ROOT = PROJECT_ROOT / "dataset" / "annotations"
REPORT_ROOT.mkdir(parents=True, exist_ok=True)

EXPECTED_FEATURES = 1666
EXPECTED_FILES = 943

SPLITS = ["train", "validation", "test"]


def read_scalar(data, key, default=""):
    if key not in data:
        return default

    value = data[key]

    if isinstance(value, np.ndarray):
        if value.size == 1:
            return value.item()
        return str(value.tolist())

    return value


def audit_sequence(file_path):

    relative_path = file_path.relative_to(SEQUENCE_ROOT)

    # Correct: the first directory is the dataset split.
    split_folder = relative_path.parts[0]

    result = {
        "file": str(relative_path),
        "split_folder": split_folder,
        "label": "",
        "frames": 0,
        "feature_dimensions": 0,
        "finite_features": False,
        "valid_timestamps": False,
        "left_hand_presence": 0.0,
        "right_hand_presence": 0.0,
        "either_hand_presence": 0.0,
        "pose_presence": 0.0,
        "face_presence": 0.0,
        "status": "FAIL",
        "issue": ""
    }

    try:
        with np.load(file_path, allow_pickle=False) as data:

            required_keys = [
                "features",
                "timestamps",
                "label",
                "dataset_split"
            ]

            missing = [
                key for key in required_keys
                if key not in data
            ]

            if missing:
                result["issue"] = (
                    "Missing keys: " + ", ".join(missing)
                )
                return result

            features = data["features"]
            timestamps = data["timestamps"]

            label = str(read_scalar(data, "label"))
            stored_split = str(
                read_scalar(data, "dataset_split")
            )

            result["label"] = label

            if features.ndim != 2:
                result["issue"] = "Features are not 2D"
                return result

            frames, dimensions = features.shape

            result["frames"] = frames
            result["feature_dimensions"] = dimensions

            if frames == 0:
                result["issue"] = "Empty sequence"
                return result

            if dimensions != EXPECTED_FEATURES:
                result["issue"] = (
                    f"Expected {EXPECTED_FEATURES} features, "
                    f"found {dimensions}"
                )
                return result

            if not np.isfinite(features).all():
                result["issue"] = "NaN or infinite features"
                return result

            result["finite_features"] = True

            if timestamps.ndim != 1:
                result["issue"] = "Invalid timestamp dimensions"
                return result

            if len(timestamps) != frames:
                result["issue"] = (
                    "Timestamp count does not match frame count"
                )
                return result

            if (
                not np.isfinite(timestamps).all()
                or np.any(np.diff(timestamps) < 0)
            ):
                result["issue"] = "Invalid timestamps"
                return result

            result["valid_timestamps"] = True

            if stored_split != split_folder:
                result["issue"] = (
                    f"Split mismatch: stored={stored_split}, "
                    f"folder={split_folder}"
                )
                return result

            # Last four features:
            # pose, face, left hand, right hand.
            presence = features[:, -4:]

            result["pose_presence"] = float(
                np.mean(presence[:, 0] > 0.5)
            )

            result["face_presence"] = float(
                np.mean(presence[:, 1] > 0.5)
            )

            result["left_hand_presence"] = float(
                np.mean(presence[:, 2] > 0.5)
            )

            result["right_hand_presence"] = float(
                np.mean(presence[:, 3] > 0.5)
            )

            result["either_hand_presence"] = float(
                np.mean(
                    (presence[:, 2] > 0.5)
                    | (presence[:, 3] > 0.5)
                )
            )

            result["status"] = "PASS"

    except Exception as error:
        result["issue"] = str(error)

    return result


def main():

    if not SEQUENCE_ROOT.exists():
        print("ERROR: Sequence folder not found:")
        print(SEQUENCE_ROOT)
        return

    records = []

    for split in SPLITS:

        split_folder = SEQUENCE_ROOT / split

        if not split_folder.exists():
            print(f"WARNING: Missing split folder: {split}")
            continue

        files = sorted(split_folder.rglob("*.npz"))

        print(f"Auditing {split}: {len(files)} files")

        for index, file_path in enumerate(files, start=1):

            records.append(audit_sequence(file_path))

            if index % 100 == 0:
                print(f"  Checked {index}/{len(files)}")

    if not records:
        print("ERROR: No NPZ sequences found.")
        return

    report = pd.DataFrame(records)

    audit_path = (
        REPORT_ROOT / "include50_sequence_audit.csv"
    )

    report.to_csv(audit_path, index=False)

    valid = report[report["status"] == "PASS"]

    class_counts = (
        valid.groupby(["split_folder", "label"])
        .size()
        .reset_index(name="sequence_count")
        .sort_values(["split_folder", "label"])
    )

    class_path = (
        REPORT_ROOT / "include50_class_counts.csv"
    )

    class_counts.to_csv(class_path, index=False)

    print("\n========== DATASET AUDIT ==========")

    print(f"Total files found: {len(report)}")
    print(f"Expected files: {EXPECTED_FILES}")
    print(f"Valid sequences: {len(valid)}")
    print(f"Failed sequences: {len(report) - len(valid)}")

    print("\nSequences by split:")
    print(
        report.groupby("split_folder").size().to_string()
    )

    print("\nUnique labels:")
    print(valid["label"].nunique())

    print("\nFrame statistics:")
    if not valid.empty:
        print(
            valid["frames"].describe().round(2).to_string()
        )

        print("\nHand detection coverage:")
        print(
            valid[
                [
                    "left_hand_presence",
                    "right_hand_presence",
                    "either_hand_presence"
                ]
            ].describe().round(3).to_string()
        )

        low_hand = valid[
            valid["either_hand_presence"] < 0.50
        ]

        print(
            "\nSequences with hand detection below 50%: "
            f"{len(low_hand)}"
        )

        print("\nClass counts per split:")
        print(
            class_counts.groupby("split_folder")
            .size()
            .to_string()
        )

    if not report[report["status"] == "FAIL"].empty:
        print("\nFailure reasons:")
        print(
            report[report["status"] == "FAIL"]["issue"]
            .value_counts()
            .to_string()
        )

    print("\nReports saved:")
    print(audit_path)
    print(class_path)

    if len(report) != EXPECTED_FILES:
        print(
            "\nWARNING: File count differs from "
            f"expected count of {EXPECTED_FILES}."
        )


if __name__ == "__main__":
    main()
