
from pathlib import Path
import pandas as pd
import cv2
import math
import time


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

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

REPORT_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "annotations"
    / "include50_video_validation.csv"
)


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def find_column(dataframe, possible_names, required=True):
    """Find a column without depending on capitalization."""

    columns = {
        str(column).strip().lower(): column
        for column in dataframe.columns
    }

    for name in possible_names:
        if name.lower() in columns:
            return columns[name.lower()]

    if required:
        raise ValueError(
            f"Could not find a required column.\n"
            f"Tried: {possible_names}\n"
            f"Available columns: {list(dataframe.columns)}"
        )

    return None


def safe_relative_path(value):
    """Convert a dataset video path into a safe relative path."""

    value = str(value).replace("\\", "/").strip()
    path = Path(value)

    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe video path: {value}")

    return path


# --------------------------------------------------
# VALIDATE ONE VIDEO
# --------------------------------------------------

def validate_video(video_path, expected_size=None):

    result = {
        "file_exists": False,
        "actual_size_bytes": None,
        "expected_size_bytes": expected_size,
        "size_matches": None,
        "video_opens": False,
        "first_frame_decodes": False,
        "middle_frame_decodes": None,
        "last_frame_decodes": None,
        "frame_count": None,
        "fps": None,
        "width": None,
        "height": None,
        "duration_seconds": None,
        "validation_status": "FAIL",
        "details": ""
    }

    if not video_path.exists():
        result["details"] = "Video file does not exist."
        return result

    result["file_exists"] = True
    result["actual_size_bytes"] = video_path.stat().st_size

    if expected_size is not None:
        result["size_matches"] = (
            result["actual_size_bytes"] == expected_size
        )

        if not result["size_matches"]:
            result["details"] = "File size does not match archive metadata."
            return result

    if result["actual_size_bytes"] == 0:
        result["details"] = "File is empty."
        return result

    capture = cv2.VideoCapture(str(video_path))

    try:
        if not capture.isOpened():
            result["details"] = "OpenCV could not open the video."
            return result

        result["video_opens"] = True

        frame_count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = float(
            capture.get(cv2.CAP_PROP_FPS)
        )

        width = int(
            capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        result["frame_count"] = frame_count
        result["fps"] = fps if math.isfinite(fps) else None
        result["width"] = width
        result["height"] = height

        if fps > 0 and math.isfinite(fps) and frame_count > 0:
            result["duration_seconds"] = frame_count / fps

        # Test the first frame.
        success, frame = capture.read()

        if not success or frame is None:
            result["details"] = "Could not decode the first frame."
            return result

        result["first_frame_decodes"] = True

        # Test a frame around the middle.
        if frame_count > 2:
            middle_index = frame_count // 2
            capture.set(cv2.CAP_PROP_POS_FRAMES, middle_index)

            success, frame = capture.read()

            result["middle_frame_decodes"] = (
                success and frame is not None
            )

            # Test a frame near the end.
            last_index = max(0, frame_count - 2)
            capture.set(cv2.CAP_PROP_POS_FRAMES, last_index)

            success, frame = capture.read()

            result["last_frame_decodes"] = (
                success and frame is not None
            )

        issues = []

        if frame_count <= 0:
            issues.append("Invalid frame count")

        if not math.isfinite(fps) or fps <= 0:
            issues.append("Invalid FPS")

        if width <= 0 or height <= 0:
            issues.append("Invalid resolution")

        if result["middle_frame_decodes"] is False:
            issues.append("Middle frame could not be decoded")

        if result["last_frame_decodes"] is False:
            issues.append("Last frame could not be decoded")

        if issues:
            result["validation_status"] = "REVIEW"
            result["details"] = "; ".join(issues)
        else:
            result["validation_status"] = "PASS"
            result["details"] = "Video opened and sampled frames decoded."

    except Exception as error:
        result["details"] = f"Validation error: {error}"

    finally:
        capture.release()

    return result


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 55)
    print("SIGNCONNECT AI - VIDEO VALIDATION")
    print("=" * 55)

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
        ["video_path", "member_name", "path"]
    )

    split_column = find_column(
        plan,
        ["dataset_split", "split"]
    )

    size_column = find_column(
        plan,
        [
            "original_size",
            "original_size_bytes",
            "file_size",
            "size_bytes",
            "uncompressed_size"
        ],
        required=False
    )

    print(f"Videos in download plan: {len(plan)}")
    print(f"Video root: {VIDEO_ROOT}")
    print("\nStarting validation...\n")

    results = []
    start_time = time.time()

    for index, row in plan.iterrows():

        video_relative_path = safe_relative_path(
            row[path_column]
        )

        split = str(row[split_column]).strip()

        video_path = VIDEO_ROOT / split / video_relative_path

        expected_size = None

        if size_column is not None and pd.notna(row[size_column]):
            expected_size = int(row[size_column])

        validation = validate_video(
            video_path,
            expected_size
        )

        record = {
            "dataset_split": split,
            "video_path": str(video_relative_path),
            "full_path": str(video_path),
            "expected_size_bytes": expected_size
        }

        record.update(validation)
        results.append(record)

        current = index + 1
        status = validation["validation_status"]

        print(
            f"[{current}/{len(plan)}] "
            f"{status}: {video_relative_path}"
        )

        # Save progress periodically.
        if current % 25 == 0:
            pd.DataFrame(results).to_csv(
                REPORT_FILE,
                index=False
            )

    report = pd.DataFrame(results)

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report.to_csv(
        REPORT_FILE,
        index=False
    )

    elapsed = time.time() - start_time

    print("\n" + "=" * 55)
    print("VALIDATION FINISHED")
    print("=" * 55)

    print(f"Total videos checked: {len(report)}")

    print(
        "PASS:",
        (report["validation_status"] == "PASS").sum()
    )

    print(
        "REVIEW:",
        (report["validation_status"] == "REVIEW").sum()
    )

    print(
        "FAIL:",
        (report["validation_status"] == "FAIL").sum()
    )

    print(f"Time taken: {elapsed / 60:.1f} minutes")
    print(f"\nReport saved to:\n{REPORT_FILE}")


if __name__ == "__main__":
    main()
