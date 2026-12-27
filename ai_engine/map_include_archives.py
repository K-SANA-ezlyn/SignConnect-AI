
import json
import urllib.request
from pathlib import Path

import pandas as pd
from remotezip import RemoteZip


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "dataset" / "annotations" / "include50_manifest.csv"
OUTPUT_PATH = PROJECT_ROOT / "dataset" / "annotations" / "include50_archive_map.csv"

API_URL = "https://zenodo.org/api/records/4010759"


def normalize_path(path):
    """Normalize ZIP and manifest paths for reliable comparison."""
    path = str(path).replace("\\", "/").strip()

    while path.startswith("./"):
        path = path[2:]

    return path.lstrip("/").casefold()


def main():
    print("Loading INCLUDE-50 manifest...")

    manifest = pd.read_csv(MANIFEST_PATH)

    target_paths = {
        normalize_path(path)
        for path in manifest["video_path"].dropna()
    }

    print("Unique target video paths:", len(target_paths))

    print("\nGetting archive information from Zenodo...")

    request = urllib.request.Request(
        API_URL,
        headers={"User-Agent": "SignConnectAI"}
    )

    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.loads(response.read().decode("utf-8"))

    archives = [
        file for file in data["files"]
        if file["key"].lower().endswith(".zip")
    ]

    print("ZIP archives found:", len(archives))

    matches = {}
    errors = []

    for index, archive in enumerate(archives, start=1):
        archive_name = archive["key"]
        archive_url = archive["links"]["self"]

        print(
            f"\n[{index}/{len(archives)}] Inspecting: {archive_name}"
        )

        try:
            with RemoteZip(archive_url) as remote_zip:
                archive_paths = {
                    normalize_path(name): name
                    for name in remote_zip.namelist()
                }

            found = target_paths.intersection(archive_paths.keys())

            for path in found:
                matches.setdefault(path, []).append(archive_name)

            print("Matching videos:", len(found))

        except Exception as error:
            print("ERROR:", error)
            errors.append({
                "archive": archive_name,
                "error": str(error)
            })

    print("\nBuilding archive map...")

    output_rows = []

    for _, row in manifest.iterrows():
        original_path = row["video_path"]
        normalized = normalize_path(original_path)
        found_archives = matches.get(normalized, [])

        if len(found_archives) == 1:
            status = "MATCHED"
        elif len(found_archives) > 1:
            status = "MULTIPLE_MATCHES"
        else:
            status = "NOT_FOUND"

        output_rows.append({
            "video_path": original_path,
            "label": row["label"],
            "dataset_split": row["dataset_split"],
            "archive_key": ";".join(found_archives),
            "match_status": status
        })

    result = pd.DataFrame(output_rows)
    result.to_csv(OUTPUT_PATH, index=False)

    print("\n========== RESULTS ==========")
    print("Manifest records:", len(result))
    print("Matched:", (result["match_status"] == "MATCHED").sum())
    print(
        "Multiple matches:",
        (result["match_status"] == "MULTIPLE_MATCHES").sum()
    )
    print("Not found:", (result["match_status"] == "NOT_FOUND").sum())
    print("Archive scan errors:", len(errors))

    print("\nMapping saved to:")
    print(OUTPUT_PATH)

    if errors:
        error_path = (
            PROJECT_ROOT
            / "dataset"
            / "annotations"
            / "archive_scan_errors.csv"
        )

        pd.DataFrame(errors).to_csv(error_path, index=False)
        print("\nScan errors saved to:", error_path)


if __name__ == "__main__":
    main()
