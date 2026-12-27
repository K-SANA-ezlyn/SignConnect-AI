
from pathlib import Path
import os
import re
import time
import traceback

import cv2
import numpy as np
import pandas as pd

from detection.holistic_tracking import HolisticTracker
from preprocessing.landmark_extractor import LandmarkExtractor


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PLAN_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "annotations"
    / "include50_download_plan.csv"
)

VIDEO_ROOT = (
    PROJECT_ROOT
    / "dataset"
    / "raw"
    / "videos"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "include50_sequences"
)

REPORT_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "annotations"
    / "include50_extraction_report.csv"
)

FEATURE_COUNT = 1666
FEATURE_VERSION = "v1_1666"

# Save progress every 10 videos.
CHECKPOINT_INTERVAL = 10


# ============================================================
# COLUMN HELPERS
# ============================================================

def find_column(dataframe, possible_names, required=True):

    columns = {
        str(column).strip().lower(): column
        for column in dataframe.columns
    }

    for name in possible_names:
        if name.lower() in columns:
            return columns[name.lower()]

    if required:
        raise ValueError(
            f"Missing required column.\n"
            f"Tried: {possible_names}\n"
            f"Available: {list(dataframe.columns)}"
        )

    return None


def safe_relative_path(value):

    value = str(value).replace("\\", "/").strip()
    path = Path(value)

    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe video path: {value}")

    return path


def safe_folder_name(value):

    value = str(value).strip()

    value = re.sub(
        r'[<>:"/\\|?*]',
        "_",
        value
    )

    value = value.strip(" .")

    return value or "unknown"


# ============================================================
# OUTPUT PATH
# ============================================================

def get_output_path(split, relative_video_path):

    split = safe_folder_name(split)

    output_relative_path = relative_video_path.with_suffix(".npz")

    return OUTPUT_ROOT / split / output_relative_path


# ============================================================
# RESUME CHECK
# ============================================================

def existing_sequence_is_valid(output_path):

    if not output_path.exists():
        return False

    try:
        with np.load(output_path, allow_pickle=False) as data:

            features = data["features"]
            timestamps = data["timestamps"]

            if features.ndim != 2:
                return False

            if features.shape[1] != FEATURE_COUNT:
                return False

            if features.shape[0] == 0:
                return False

            if len(timestamps) != features.shape[0]:
                return False

            if not np.isfinite(features).all():
                return False

            if not np.isfinite(timestamps).all():
                return False

            if str(data["feature_version"].item()) != FEATURE_VERSION:
                return False

        return True

    except Exception:
        return False


# ============================================================
# SAVE REPORT
# ============================================================

def save_report(records):

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    dataframe = pd.DataFrame(records)

    dataframe.to_csv(
        REPORT_FILE,
        index=False
    )


# ============================================================
# EXTRACT ONE VIDEO
# ============================================================

def extract_video(
    video_path,
    output_path,
    label,
    parent_label,
    split
):

    capture = None
    tracker = None

    features_list = []
    timestamps = []
    frame_indices = []

    frames_with_pose = 0
    frames_with_face = 0
    frames_with_left_hand = 0
    frames_with_right_hand = 0
    frames_with_any_landmarks = 0

    actual_fps = 0.0
    fps_used = 30.0
    width = 0
    height = 0

    try:

        if not video_path.exists():
            raise FileNotFoundError(
                f"Video not found: {video_path}"
            )

        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            raise RuntimeError(
                "OpenCV could not open this video."
            )

        actual_fps = float(
            capture.get(cv2.CAP_PROP_FPS)
        )

        width = int(
            capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        # Use 30 FPS only if the video metadata is invalid.
        if np.isfinite(actual_fps) and actual_fps > 0:
            fps_used = actual_fps

        tracker = HolisticTracker()
        extractor = LandmarkExtractor()

        frame_index = 0

        while True:

            success, frame = capture.read()

            if not success:
                break

            # Process frame using the existing MediaPipe tracker.
            _, results = tracker.process(frame)

            # Extract the existing 1666-feature representation.
            feature_vector = extractor.extract(results)

            if feature_vector.shape != (FEATURE_COUNT,):
                raise ValueError(
                    f"Unexpected feature shape: "
                    f"{feature_vector.shape}"
                )

            if not np.isfinite(feature_vector).all():
                raise ValueError(
                    f"Non-finite feature values at frame {frame_index}"
                )

            features_list.append(feature_vector)

            # Timestamps are relative to the beginning of the video.
            timestamps.append(frame_index / fps_used)

            frame_indices.append(frame_index)

            # Track landmark detection coverage.
            pose_found = results.pose_landmarks is not None
            face_found = results.face_landmarks is not None
            left_found = results.left_hand_landmarks is not None
            right_found = results.right_hand_landmarks is not None

            frames_with_pose += int(pose_found)
            frames_with_face += int(face_found)
            frames_with_left_hand += int(left_found)
            frames_with_right_hand += int(right_found)

            if pose_found or face_found or left_found or right_found:
                frames_with_any_landmarks += 1

            frame_index += 1

        if frame_index == 0:
            raise RuntimeError(
                "No frames could be decoded from this video."
            )

        # Convert collected data into NumPy arrays.
        features_array = np.stack(
            features_list
        ).astype(np.float32)

        timestamps_array = np.asarray(
            timestamps,
            dtype=np.float32
        )

        frame_indices_array = np.asarray(
            frame_indices,
            dtype=np.int32
        )

        detection_ratio = (
            frames_with_any_landmarks / frame_index
        )

        # Create output folder.
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # Write to a temporary file first.
        # Replace the final file only after saving succeeds.
        temporary_path = output_path.with_name(
            output_path.name + ".part"
        )

        with open(temporary_path, "wb") as file:

            np.savez_compressed(
                file,

                features=features_array,
                timestamps=timestamps_array,
                frame_indices=frame_indices_array,

                label=np.array(str(label)),
                parent_label=np.array(str(parent_label)),
                dataset_split=np.array(str(split)),

                source_video=np.array(str(video_path)),

                feature_version=np.array(FEATURE_VERSION),
                feature_count=np.array(FEATURE_COUNT),

                fps_original=np.array(actual_fps, dtype=np.float32),
                fps_used=np.array(fps_used, dtype=np.float32),

                width=np.array(width, dtype=np.int32),
                height=np.array(height, dtype=np.int32),

                frame_count=np.array(frame_index, dtype=np.int32),

                frames_with_pose=np.array(
                    frames_with_pose,
                    dtype=np.int32
                ),

                frames_with_face=np.array(
                    frames_with_face,
                    dtype=np.int32
                ),

                frames_with_left_hand=np.array(
                    frames_with_left_hand,
                    dtype=np.int32
                ),

                frames_with_right_hand=np.array(
                    frames_with_right_hand,
                    dtype=np.int32
                ),

                frames_with_any_landmarks=np.array(
                    frames_with_any_landmarks,
                    dtype=np.int32
                ),

                detection_ratio=np.array(
                    detection_ratio,
                    dtype=np.float32
                )
            )

        os.replace(
            temporary_path,
            output_path
        )

        status = (
            "SUCCESS"
            if frames_with_any_landmarks > 0
            else "REVIEW"
        )

        details = (
            "Sequence extracted successfully."
            if status == "SUCCESS"
            else "No landmarks detected in any frame."
        )

        return {
            "status": status,
            "frame_count": frame_index,
            "feature_count": FEATURE_COUNT,
            "fps": actual_fps,
            "width": width,
            "height": height,
            "frames_with_pose": frames_with_pose,
            "frames_with_face": frames_with_face,
            "frames_with_left_hand": frames_with_left_hand,
            "frames_with_right_hand": frames_with_right_hand,
            "frames_with_any_landmarks": frames_with_any_landmarks,
            "detection_ratio": detection_ratio,
            "output_file": str(output_path),
            "details": details
        }

    except Exception as error:

        return {
            "status": "FAIL",
            "frame_count": len(features_list),
            "feature_count": FEATURE_COUNT,
            "fps": actual_fps,
            "width": width,
            "height": height,
            "frames_with_pose": frames_with_pose,
            "frames_with_face": frames_with_face,
            "frames_with_left_hand": frames_with_left_hand,
            "frames_with_right_hand": frames_with_right_hand,
            "frames_with_any_landmarks": frames_with_any_landmarks,
            "detection_ratio": (
                frames_with_any_landmarks / len(features_list)
                if features_list else 0.0
            ),
            "output_file": str(output_path),
            "details": str(error)
        }

    finally:

        if capture is not None:
            capture.release()

        if tracker is not None:
            tracker.close()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("SIGNCONNECT AI")
    print("INCLUDE-50 DATASET LANDMARK EXTRACTION")
    print("=" * 65)

    if not PLAN_FILE.exists():
        raise FileNotFoundError(
            f"Download plan not found:\n{PLAN_FILE}"
        )

    if not VIDEO_ROOT.exists():
        raise FileNotFoundError(
            f"Videos folder not found:\n{VIDEO_ROOT}"
        )

    plan = pd.read_csv(PLAN_FILE)

    path_column = find_column(
        plan,
        ["video_path"]
    )

    split_column = find_column(
        plan,
        ["dataset_split", "split"]
    )

    label_column = find_column(
        plan,
        ["label"],
        required=False
    )

    parent_column = find_column(
        plan,
        ["parent_label"],
        required=False
    )

    total = len(plan)

    print(f"\nVideos in plan: {total}")
    print(f"Feature dimensions: {FEATURE_COUNT}")
    print(f"Output directory: {OUTPUT_ROOT}")
    print("\nStarting extraction...\n")

    records = []

    success_count = 0
    review_count = 0
    failed_count = 0
    skipped_count = 0

    start_time = time.time()

    for index, row in plan.iterrows():

        try:

            relative_video_path = safe_relative_path(
                row[path_column]
            )

            split = str(row[split_column]).strip()

            if split not in ["train", "validation", "test"]:
                raise ValueError(
                    f"Unexpected dataset split: {split}"
                )

            label = (
                str(row[label_column])
                if label_column is not None
                else relative_video_path.parent.name
            )

            parent_label = (
                str(row[parent_column])
                if parent_column is not None
                else (
                    relative_video_path.parts[0]
                    if len(relative_video_path.parts) > 1
                    else "unknown"
                )
            )

            video_path = (
                VIDEO_ROOT
                / split
                / relative_video_path
            )

            output_path = get_output_path(
                split,
                relative_video_path
            )

            base_record = {
                "dataset_split": split,
                "label": label,
                "parent_label": parent_label,
                "video_path": str(relative_video_path)
            }

            # Resume support: skip valid existing sequences.
            if existing_sequence_is_valid(output_path):

                result = {
                    "status": "SKIPPED",
                    "frame_count": None,
                    "feature_count": FEATURE_COUNT,
                    "fps": None,
                    "width": None,
                    "height": None,
                    "frames_with_pose": None,
                    "frames_with_face": None,
                    "frames_with_left_hand": None,
                    "frames_with_right_hand": None,
                    "frames_with_any_landmarks": None,
                    "detection_ratio": None,
                    "output_file": str(output_path),
                    "details": "Valid sequence already exists."
                }

                skipped_count += 1

            else:

                result = extract_video(
                    video_path=video_path,
                    output_path=output_path,
                    label=label,
                    parent_label=parent_label,
                    split=split
                )

                if result["status"] == "SUCCESS":
                    success_count += 1

                elif result["status"] == "REVIEW":
                    review_count += 1

                else:
                    failed_count += 1

            record = base_record.copy()
            record.update(result)

            records.append(record)

            print(
                f"[{index + 1}/{total}] "
                f"{result['status']}: "
                f"{relative_video_path}"
            )

            # Save report periodically.
            if (index + 1) % CHECKPOINT_INTERVAL == 0:
                save_report(records)

        except Exception as error:

            failed_count += 1

            records.append({
                "dataset_split": str(row[split_column]),
                "label": (
                    str(row[label_column])
                    if label_column is not None
                    else "unknown"
                ),
                "parent_label": (
                    str(row[parent_column])
                    if parent_column is not None
                    else "unknown"
                ),
                "video_path": str(row[path_column]),
                "status": "FAIL",
                "details": str(error),
                "output_file": ""
            })

            print(
                f"[{index + 1}/{total}] FAIL: {error}"
            )

        if (index + 1) % CHECKPOINT_INTERVAL == 0:
            print(
                f"\nProgress: {index + 1}/{total}"
                f" | Success: {success_count}"
                f" | Review: {review_count}"
                f" | Failed: {failed_count}"
                f" | Skipped: {skipped_count}\n"
            )

    # Final report.
    save_report(records)

    elapsed = time.time() - start_time

    print("\n" + "=" * 65)
    print("LANDMARK EXTRACTION FINISHED")
    print("=" * 65)

    print(f"Total videos: {total}")
    print(f"Successfully extracted: {success_count}")
    print(f"Needs review: {review_count}")
    print(f"Failed: {failed_count}")
    print(f"Skipped existing sequences: {skipped_count}")

    print(
        f"Time taken: {elapsed / 60:.1f} minutes"
    )

    print(f"\nSequences folder:\n{OUTPUT_ROOT}")
    print(f"\nExtraction report:\n{REPORT_FILE}")

    print("\nFeature dimensions per frame:", FEATURE_COUNT)

    print("=" * 65)


if __name__ == "__main__":
    main()
