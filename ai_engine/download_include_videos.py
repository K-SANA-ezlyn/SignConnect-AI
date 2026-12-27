
import shutil
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
from remotezip import RemoteZip


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PLAN_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "annotations"
    / "include50_download_plan.csv"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "dataset"
    / "raw"
    / "videos"
)

STATUS_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "annotations"
    / "include50_download_status.csv"
)

FAILED_ARCHIVES_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "annotations"
    / "include50_failed_archives.csv"
)


# ============================================================
# ZENODO SETTINGS
# ============================================================

RECORD_ID = "4010759"

VIDEO_MAX_RETRIES = 3
VIDEO_RETRY_WAIT_SECONDS = 10

ARCHIVE_MAX_ATTEMPTS = 5
ARCHIVE_RETRY_DELAYS = [15, 30, 60, 120]

EXTRA_SPACE_GB = 1


# ============================================================
# BUILD DIRECT ARCHIVE URLS
# ============================================================

def get_archive_urls(plan):

    print("Building direct Zenodo archive URLs...")

    archive_keys = plan["archive_key"].dropna().unique()

    archive_urls = {
        key: (
            f"https://zenodo.org/records/{RECORD_ID}/files/"
            f"{quote(str(key), safe='')}?download=1"
        )
        for key in archive_keys
    }

    print(f"Prepared {len(archive_urls)} archive URLs.")

    return archive_urls


# ============================================================
# OUTPUT PATH
# ============================================================

def get_output_path(row):

    relative_path = (
        Path(str(row["dataset_split"]))
        / Path(str(row["video_path"]))
    )

    destination = (OUTPUT_ROOT / relative_path).resolve()

    if not destination.is_relative_to(OUTPUT_ROOT.resolve()):
        raise RuntimeError(
            f"Unsafe video path: {row['video_path']}"
        )

    return destination


# ============================================================
# SAVE REPORTS
# ============================================================

def save_csv_safely(records, destination):

    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = destination.with_name(
        destination.stem + ".tmp" + destination.suffix
    )

    pd.DataFrame(records).to_csv(
        temporary_path,
        index=False
    )

    temporary_path.replace(destination)


def save_status(records):

    save_csv_safely(records, STATUS_PATH)


def save_failed_archives(records):

    save_csv_safely(records, FAILED_ARCHIVES_PATH)


# ============================================================
# OPEN REMOTE ARCHIVE WITH RETRIES
# ============================================================

def open_remote_archive(archive_key, archive_url):

    last_error = None

    for attempt in range(1, ARCHIVE_MAX_ATTEMPTS + 1):

        remote_zip = None

        try:

            print(
                f"\nArchive opening attempt "
                f"{attempt}/{ARCHIVE_MAX_ATTEMPTS}"
            )

            remote_zip = RemoteZip(archive_url, timeout=(15, 60))

            # Force ZIP directory loading inside the retry block.
            remote_zip.infolist()

            print("Archive opened successfully:", archive_key)

            return remote_zip

        except Exception as error:

            last_error = error

            print("Archive opening failed:", error)

            if remote_zip is not None:

                try:
                    remote_zip.close()
                except Exception:
                    pass

            if attempt < ARCHIVE_MAX_ATTEMPTS:

                delay_index = min(
                    attempt - 1,
                    len(ARCHIVE_RETRY_DELAYS) - 1
                )

                wait_seconds = ARCHIVE_RETRY_DELAYS[delay_index]

                print(
                    f"Waiting {wait_seconds} seconds "
                    f"before retrying..."
                )

                time.sleep(wait_seconds)

    raise RuntimeError(
        f"Could not open archive after "
        f"{ARCHIVE_MAX_ATTEMPTS} attempts. "
        f"Last error: {last_error}"
    )


# ============================================================
# DOWNLOAD ONE VIDEO
# ============================================================

def download_video(
    remote_zip,
    member_name,
    destination,
    expected_size
):

    temporary_path = destination.with_name(
        destination.name + ".part"
    )

    last_error = None

    for attempt in range(1, VIDEO_MAX_RETRIES + 1):

        try:

            print(
                f"Video attempt {attempt}/{VIDEO_MAX_RETRIES}"
            )

            file_data = remote_zip.read(member_name)

            if len(file_data) != expected_size:

                raise ValueError(
                    f"Size mismatch. Expected {expected_size}, "
                    f"received {len(file_data)} bytes."
                )

            destination.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            temporary_path.write_bytes(file_data)

            if temporary_path.stat().st_size != expected_size:

                raise ValueError(
                    "Temporary file size verification failed."
                )

            temporary_path.replace(destination)

            return True, None

        except Exception as error:

            last_error = str(error)

            print("Video download error:", last_error)

            if temporary_path.exists():
                temporary_path.unlink()

            if attempt < VIDEO_MAX_RETRIES:

                print(
                    f"Retrying in "
                    f"{VIDEO_RETRY_WAIT_SECONDS} seconds..."
                )

                time.sleep(VIDEO_RETRY_WAIT_SECONDS)

    return False, last_error or "Unknown download error."


# ============================================================
# MAIN DOWNLOAD PROCESS
# ============================================================

def main():

    print("Loading download plan...")

    if not PLAN_PATH.exists():

        raise FileNotFoundError(
            f"Download plan not found: {PLAN_PATH}"
        )

    plan = pd.read_csv(PLAN_PATH)

    required_columns = {
        "archive_key",
        "member_name",
        "dataset_split",
        "video_path",
        "file_size_bytes"
    }

    missing_columns = required_columns.difference(plan.columns)

    if missing_columns:

        raise RuntimeError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    if len(plan) != 943:

        raise RuntimeError(
            f"Expected 943 videos, found {len(plan)}."
        )

    if plan["video_path"].duplicated().any():

        raise RuntimeError(
            "Duplicate video paths found."
        )

    if plan[list(required_columns)].isna().any().any():

        raise RuntimeError(
            "Download plan contains missing values."
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    total_videos = len(plan)

    # --------------------------------------------------------
    # CHECK EXISTING DOWNLOADS FIRST
    # --------------------------------------------------------

    print("\nChecking existing downloads...")

    pending_by_archive = {}

    status_records = []

    failed_archive_records = []

    skipped_count = 0

    processed_count = 0

    for _, row in plan.iterrows():

        destination = get_output_path(row)

        expected_size = int(row["file_size_bytes"])

        relative_name = (
            f"{row['dataset_split']}/{row['video_path']}"
        )

        if destination.exists():

            actual_size = destination.stat().st_size

            if actual_size == expected_size:

                skipped_count += 1

                processed_count += 1

                print(
                    f"Already complete "
                    f"({processed_count}/{total_videos}): "
                    f"{relative_name}"
                )

                status_records.append({
                    "video_path": row["video_path"],
                    "dataset_split": row["dataset_split"],
                    "archive_key": row["archive_key"],
                    "status": "SKIPPED_ALREADY_COMPLETE",
                    "details": "Existing file size matches plan."
                })

                continue

            print(
                "Incorrect file size. Replacing:",
                relative_name
            )

            destination.unlink()

        archive_key = row["archive_key"]

        pending_by_archive.setdefault(
            archive_key,
            []
        ).append(row)

    save_status(status_records)

    pending_count = sum(
        len(rows)
        for rows in pending_by_archive.values()
    )

    print("\nAlready complete:", skipped_count)

    print("Videos remaining:", pending_count)

    # --------------------------------------------------------
    # CHECK DISK SPACE FOR REMAINING VIDEOS
    # --------------------------------------------------------

    if pending_count:

        pending_bytes = sum(
            int(row["file_size_bytes"])
            for rows in pending_by_archive.values()
            for row in rows
        )

        required_bytes = (
            pending_bytes + EXTRA_SPACE_GB * (1024 ** 3)
        )

        free_bytes = shutil.disk_usage(
            OUTPUT_ROOT
        ).free

        print(
            f"\nSpace needed: "
            f"{required_bytes / (1024 ** 3):.2f} GB"
        )

        print(
            f"Available: "
            f"{free_bytes / (1024 ** 3):.2f} GB"
        )

        if free_bytes < required_bytes:

            raise RuntimeError(
                "Not enough disk space. Download cancelled."
            )

    archive_urls = get_archive_urls(plan)

    downloaded_count = 0

    failed_count = 0

    # --------------------------------------------------------
    # PROCESS ONLY ARCHIVES WITH PENDING VIDEOS
    # --------------------------------------------------------

    for archive_key, rows in pending_by_archive.items():

        archive_url = archive_urls.get(archive_key)

        print("\n====================================")
        print("Opening archive:", archive_key)
        print("Remaining videos:", len(rows))
        print("====================================")

        # Check archive URL.
        if not archive_url:

            error_message = "Missing archive URL."

            failed_archive_records.append({
                "archive_key": archive_key,
                "status": "FAILED",
                "details": error_message
            })

            for row in rows:

                processed_count += 1
                failed_count += 1

                status_records.append({
                    "video_path": row["video_path"],
                    "dataset_split": row["dataset_split"],
                    "archive_key": archive_key,
                    "status": "FAILED_MISSING_URL",
                    "details": error_message
                })

            save_status(status_records)
            save_failed_archives(failed_archive_records)

            continue

        # Open archive with retries.
        try:

            remote_zip = open_remote_archive(
                archive_key,
                archive_url
            )

        except Exception as error:

            error_message = str(error)

            print("\nArchive unavailable:", archive_key)
            print("Reason:", error_message)

            for row in rows:

                processed_count += 1
                failed_count += 1

                status_records.append({
                    "video_path": row["video_path"],
                    "dataset_split": row["dataset_split"],
                    "archive_key": archive_key,
                    "status": "FAILED_ARCHIVE_OPEN",
                    "details": error_message
                })

            failed_archive_records.append({
                "archive_key": archive_key,
                "status": "FAILED_AFTER_RETRIES",
                "details": error_message
            })

            save_status(status_records)
            save_failed_archives(failed_archive_records)

            # Continue to the next archive.
            continue

        # ----------------------------------------------------
        # PROCESS VIDEOS IN THIS ARCHIVE
        # ----------------------------------------------------

        try:

            with remote_zip:

                archive_members = {
                    info.filename: info
                    for info in remote_zip.infolist()
                    if not info.is_dir()
                }

                for row in rows:

                    destination = get_output_path(row)

                    expected_size = int(
                        row["file_size_bytes"]
                    )

                    member_name = str(row["member_name"])

                    relative_name = (
                        f"{row['dataset_split']}/"
                        f"{row['video_path']}"
                    )

                    processed_count += 1

                    print("\n------------------------------------")

                    print(
                        f"Progress: "
                        f"{processed_count}/{total_videos}"
                    )

                    print("Video:", relative_name)

                    # Check archive member.
                    if member_name not in archive_members:

                        failed_count += 1

                        error_message = (
                            f"Member not found: {member_name}"
                        )

                        print("FAILED:", error_message)

                        status_records.append({
                            "video_path": row["video_path"],
                            "dataset_split": row["dataset_split"],
                            "archive_key": archive_key,
                            "status": "FAILED_MEMBER_NOT_FOUND",
                            "details": error_message
                        })

                        save_status(status_records)

                        continue

                    destination.parent.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    # Download video.
                    success, error_message = download_video(
                        remote_zip,
                        member_name,
                        destination,
                        expected_size
                    )

                    if success:

                        downloaded_count += 1

                        print(
                            "Verified and saved:",
                            destination.name
                        )

                        status_records.append({
                            "video_path": row["video_path"],
                            "dataset_split": row["dataset_split"],
                            "archive_key": archive_key,
                            "status": "DOWNLOADED",
                            "details": "File size verified."
                        })

                    else:

                        failed_count += 1

                        print(
                            "FAILED:",
                            relative_name,
                            error_message
                        )

                        status_records.append({
                            "video_path": row["video_path"],
                            "dataset_split": row["dataset_split"],
                            "archive_key": archive_key,
                            "status": "FAILED_VIDEO_DOWNLOAD",
                            "details": error_message
                        })

                    save_status(status_records)

        except Exception as error:

            error_message = str(error)

            print(
                "\nUnexpected archive processing error:",
                error_message
            )

            failed_archive_records.append({
                "archive_key": archive_key,
                "status": "FAILED_DURING_PROCESSING",
                "details": error_message
            })

            save_status(status_records)
            save_failed_archives(failed_archive_records)

            # Continue to the next archive.
            continue

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    save_status(status_records)

    save_failed_archives(failed_archive_records)

    remaining = (
        total_videos
        - skipped_count
        - downloaded_count
    )

    print("\n====================================")
    print("DOWNLOAD RUN FINISHED")
    print("====================================")

    print("Total videos:", total_videos)

    print("Already complete:", skipped_count)

    print("Downloaded this run:", downloaded_count)

    print("Failed this run:", failed_count)

    print("Not completed:", remaining)

    print("\nVideos folder:")
    print(OUTPUT_ROOT)

    print("\nStatus report:")
    print(STATUS_PATH)

    print("\nFailed archives report:")
    print(FAILED_ARCHIVES_PATH)

    if remaining > 0:

        print(
            "\nSome videos remain. Run this script again later. "
            "Completed files will be skipped."
        )

    else:

        print(
            "\nAll planned videos are present by file-size check."
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
