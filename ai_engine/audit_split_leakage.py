
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "dataset" / "processed" / "include50_sequences"
OUTPUT_FILE = PROJECT_ROOT / "models" / "include50_split_leakage_audit.json"

SPLITS = ["train", "validation", "test"]


def sequence_hash(features):
    """Hash the extracted landmark sequence exactly."""
    features = np.ascontiguousarray(features)
    digest = hashlib.sha256()
    digest.update(str(features.shape).encode("utf-8"))
    digest.update(features.tobytes())
    return digest.hexdigest()


def main():
    source_video_splits = defaultdict(set)
    sequence_hash_splits = defaultdict(set)

    source_video_files = defaultdict(list)
    sequence_hash_files = defaultdict(list)

    split_counts = {}

    for split in SPLITS:
        split_dir = DATA_DIR / split
        files = sorted(split_dir.rglob("*.npz"))

        split_counts[split] = len(files)
        print(f"Scanning {split}: {len(files)} sequences")

        for file_path in files:
            with np.load(file_path, allow_pickle=True) as data:
                features = data["features"]

                if "source_video" in data:
                    source_video = str(data["source_video"].item())
                else:
                    source_video = ""

            if source_video:
                source_video_splits[source_video].add(split)
                source_video_files[source_video].append({
                    "split": split,
                    "file": str(file_path.relative_to(PROJECT_ROOT)),
                })

            digest = sequence_hash(features)
            sequence_hash_splits[digest].add(split)

            sequence_hash_files[digest].append({
                "split": split,
                "file": str(file_path.relative_to(PROJECT_ROOT)),
            })

    source_video_overlaps = {
        source: files
        for source, files in source_video_files.items()
        if len(source_video_splits[source]) > 1
    }

    exact_sequence_overlaps = {
        digest: files
        for digest, files in sequence_hash_files.items()
        if len(sequence_hash_splits[digest]) > 1
    }

    results = {
        "split_counts": split_counts,
        "unique_source_videos": len(source_video_splits),
        "source_video_overlap_count": len(source_video_overlaps),
        "source_video_overlaps": source_video_overlaps,
        "unique_sequence_hashes": len(sequence_hash_splits),
        "exact_sequence_overlap_count": len(exact_sequence_overlaps),
        "exact_sequence_overlaps": exact_sequence_overlaps,
        "limitations": [
            "This audit detects repeated source_video identifiers.",
            "This audit detects byte-identical extracted feature sequences.",
            "It does not detect visually similar videos or shared signers.",
            "It cannot establish signer-independent evaluation.",
        ],
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nSPLIT LEAKAGE AUDIT")
    print("=" * 40)
    print(f"Source video overlaps: {len(source_video_overlaps)}")
    print(f"Exact sequence overlaps: {len(exact_sequence_overlaps)}")

    if source_video_overlaps:
        print("\nSource videos appearing in multiple splits:")
        for source, files in source_video_overlaps.items():
            print(f"\n{source}")
            for item in files:
                print(f"  {item['split']}: {item['file']}")

    if exact_sequence_overlaps:
        print("\nIdentical sequences appearing in multiple splits:")
        for digest, files in exact_sequence_overlaps.items():
            print(f"\nHash: {digest}")
            for item in files:
                print(f"  {item['split']}: {item['file']}")

    print(f"\nFull audit saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
