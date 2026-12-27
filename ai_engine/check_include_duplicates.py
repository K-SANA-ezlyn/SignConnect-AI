
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

CSV_PATH = ROOT / "dataset" / "annotations" / "include50_manifest.csv"

df = pd.read_csv(CSV_PATH)

print("\n========== DATASET INTEGRITY CHECK ==========")

# Check whether a video occurs in multiple splits
split_counts = df.groupby("video_path")["dataset_split"].nunique()

cross_split = split_counts[split_counts > 1]

print("\nVideos appearing in multiple splits:", len(cross_split))

if len(cross_split):
    print(cross_split)
else:
    print("No cross-split duplicates found.")

# Check duplicate records
duplicates = df[df.duplicated("video_path", keep=False)]

print("\nDuplicate video records:", len(duplicates))

if len(duplicates):
    print(duplicates[
        ["label", "video_path", "dataset_split"]
    ].to_string(index=False))

# Check number of samples per sign
print("\nSamples per sign:")
print(df.groupby("label").size().sort_values())

print("\n=============================================")
