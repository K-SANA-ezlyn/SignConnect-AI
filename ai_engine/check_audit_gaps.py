
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent.parent

report_path = (
    root / "dataset" / "annotations"
    / "include50_sequence_audit.csv"
)

df = pd.read_csv(report_path)

valid = df[df["status"] == "PASS"]

train_labels = set(
    valid[valid["split_folder"] == "train"]["label"]
)

validation_labels = set(
    valid[valid["split_folder"] == "validation"]["label"]
)

test_labels = set(
    valid[valid["split_folder"] == "test"]["label"]
)

print("\nMISSING TEST LABELS:")
print(sorted(train_labels - test_labels))

print("\nMISSING VALIDATION LABELS:")
print(sorted(train_labels - validation_labels))

print("\nLOW HAND DETECTION SEQUENCES:")
low = valid[valid["either_hand_presence"] < 0.50]

print(
    low[
        ["file", "label", "either_hand_presence"]
    ].to_string(index=False)
)

print("\nTEST CLASS COUNTS:")
print(
    valid[valid["split_folder"] == "test"]
    .groupby("label")
    .size()
    .sort_values()
    .to_string()
)
