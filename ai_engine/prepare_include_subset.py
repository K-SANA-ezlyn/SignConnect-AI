
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_DIR = PROJECT_ROOT / "dataset" / "raw" / "include_metadata"
OUTPUT_DIR = PROJECT_ROOT / "dataset" / "annotations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

files = [
    ("train", "train-00000-of-00001.parquet"),
    ("validation", "val-00000-of-00001.parquet"),
    ("test", "test-00000-of-00001.parquet"),
]

all_data = []

for split, filename in files:
    path = METADATA_DIR / filename

    df = pd.read_parquet(path)
    df["dataset_split"] = split

    all_data.append(df)

combined = pd.concat(all_data, ignore_index=True)

# Keep only INCLUDE-50 records
subset = combined[combined["include_50"] == True].copy()

# Remove accidental duplicate video paths, if any
subset = subset.drop_duplicates(
    subset=["video_path", "dataset_split"]
)

# Save complete subset manifest
manifest_path = OUTPUT_DIR / "include50_manifest.csv"
subset.to_csv(manifest_path, index=False)

print("\n========== INCLUDE-50 MANIFEST ==========")

print("Total video records:", len(subset))
print("Unique labels:", subset["label"].nunique())
print("Unique video paths:", subset["video_path"].nunique())

print("\nRecords by split:")
print(subset["dataset_split"].value_counts())

print("\nRecords by category:")
print(subset["parent_label"].value_counts().sort_index())

print("\nVideos required by category:")
for category in sorted(subset["parent_label"].unique()):
    count = len(subset[subset["parent_label"] == category])
    print(f"{category}: {count} videos")

print("\nManifest saved to:")
print(manifest_path)

print("\n========================================")
