
import json
from pathlib import Path
import urllib.request

import pandas as pd
from remotezip import RemoteZip


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MAP_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "annotations"
    / "include50_archive_map.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "annotations"
    / "include50_download_plan.csv"
)

API_URL = "https://zenodo.org/api/records/4010759"


def normalize_path(path):
    return str(path).replace("\\", "/").strip().lstrip("/").casefold()


def main():
    print("Loading verified archive mapping...")

    mapping = pd.read_csv(MAP_PATH)

    if not (mapping["match_status"] == "MATCHED").all():
        raise RuntimeError(
            "Some videos are not uniquely matched. Download cancelled."
        )

    print("Getting Zenodo archive URLs...")

    request = urllib.request.Request(
        API_URL,
        headers={"User-Agent": "SignConnectAI"}
    )

    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.loads(response.read().decode("utf-8"))

    archive_urls = {
        item["key"]: item["links"]["self"]
        for item in data["files"]
        if item["key"].lower().endswith(".zip")
    }

    plan_rows = []

    grouped = mapping.groupby("archive_key")

    for archive_key, group in grouped:
        print(f"\nChecking sizes: {archive_key}")

        archive_url = archive_urls.get(archive_key)

        if not archive_url:
            raise RuntimeError(
                f"Archive URL not found: {archive_key}"
            )

        with RemoteZip(archive_url) as remote_zip:
            file_index = {
                normalize_path(info.filename): info
                for info in remote_zip.infolist()
                if not info.is_dir()
            }

            for _, row in group.iterrows():
                video_path = row["video_path"]
                normalized = normalize_path(video_path)

                info = file_index.get(normalized)

                if info is None:
                    raise RuntimeError(
                        f"File missing from archive: {video_path}"
                    )

                plan_rows.append({
                    "video_path": video_path,
                    "label": row["label"],
                    "dataset_split": row["dataset_split"],
                    "archive_key": archive_key,
                    "member_name": info.filename,
                    "file_size_bytes": info.file_size,
                    "compressed_size_bytes": info.compress_size
                })

    plan = pd.DataFrame(plan_rows)

    if len(plan) != len(mapping):
        raise RuntimeError(
            "Plan record count does not match manifest."
        )

    if plan["video_path"].duplicated().any():
        raise RuntimeError("Duplicate video paths in download plan.")

    plan.to_csv(OUTPUT_PATH, index=False)

    total_original = int(plan["file_size_bytes"].sum())
    total_compressed = int(plan["compressed_size_bytes"].sum())

    print("\n========== DOWNLOAD PLAN ==========")
    print("Videos:", len(plan))
    print(f"Original total: {total_original / (1024**3):.2f} GB")
    print(f"Compressed total: {total_compressed / (1024**3):.2f} GB")

    print("\nVideos by split:")
    print(plan["dataset_split"].value_counts().to_string())

    print("\nPlan saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
