
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_DIR = PROJECT_ROOT / "dataset" / "raw" / "include_metadata"

files = {
    "train": METADATA_DIR / "train-00000-of-00001.parquet",
    "validation": METADATA_DIR / "val-00000-of-00001.parquet",
    "test": METADATA_DIR / "test-00000-of-00001.parquet",
}

all_data = []

print("\n========== INCLUDE DATASET INSPECTION ==========\n")

for split, file_path in files.items():

    if not file_path.exists():
        print(f"ERROR: Missing file: {file_path}")
        continue

    df = pd.read_parquet(file_path)
    df["dataset_split"] = split

    all_data.append(df)

    print(f"\n{split.upper()} DATA")
    print("-" * 45)
    print("Rows:", len(df))
    print("Columns:", list(df.columns))

    print("\nFirst 3 records:")
    print(df.head(3).to_string(index=False))

if all_data:

    combined = pd.concat(all_data, ignore_index=True)

    print("\n========== COMBINED DATASET ==========")
    print("Total records:", len(combined))

    if "include_50" in combined.columns:

        print("\nINCLUDE-50 distribution:")
        print(combined["include_50"].value_counts(dropna=False))

        subset = combined[
            combined["include_50"].astype(str).str.lower()
            .isin(["true", "1"])
        ]

        print("\nINCLUDE-50 records:", len(subset))

        if "label" in subset.columns:
            print("\nAvailable INCLUDE-50 labels:")
            print(sorted(subset["label"].dropna().unique()))

    else:
        print("\nWARNING: No 'include_50' column found.")

    print("\n======================================")

else:
    print("No metadata files could be read.")
