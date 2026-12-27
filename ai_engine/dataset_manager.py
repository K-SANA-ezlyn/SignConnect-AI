
import numpy as np

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_ROOT / "dataset" / "processed" / "sequences"
)


def list_sequences():

    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(DATASET_DIR.glob("*.npz"))

    if not files:
        print("\nNo dataset recordings found.")
        return []

    print("\n========== SIGNCONNECT DATASET ==========\n")

    for index, file in enumerate(files, start=1):

        try:
            with np.load(file, allow_pickle=False) as data:

                features = data["features"]
                label = str(data["label"].item())

                print(f"{index}. {file.name}")
                print(f"   Sign: {label}")
                print(f"   Frames: {features.shape[0]}")
                print(f"   Features per frame: {features.shape[1]}")

        except Exception as error:
            print(f"{index}. {file.name}")
            print(f"   ERROR: {error}")

        print()

    return files


def inspect_sequence(files):

    if not files:
        return

    choice = input(
        "Enter recording number to inspect: "
    ).strip()

    try:
        index = int(choice) - 1

        if index < 0 or index >= len(files):
            print("Invalid recording number.")
            return

        selected_file = files[index]

        with np.load(
            selected_file,
            allow_pickle=False
        ) as data:

            features = data["features"]
            timestamps = data["timestamps"]
            label = str(data["label"].item())

            print("\n========== RECORDING DETAILS ==========")

            print("Filename:", selected_file.name)
            print("Label:", label)
            print("Feature shape:", features.shape)
            print("Data type:", features.dtype)

            if "feature_count" in data:
                print(
                    "Stored feature count:",
                    int(data["feature_count"].item())
                )

            actual_count = features.shape[1]

            print("Actual feature count:", actual_count)

            if actual_count == 1666:
                print("Feature dimensions: CORRECT")
            else:
                print("Feature dimensions: CHECK REQUIRED")

            if len(timestamps) > 0:
                duration = (
                    timestamps[-1] - timestamps[0]
                )

                print("Duration:", round(float(duration), 2), "seconds")

                print(
                    "Average capture rate:",
                    round(len(timestamps) / max(duration, 0.001), 2),
                    "FPS"
                )

                print(
                    "Timestamps increasing:",
                    bool(np.all(np.diff(timestamps) >= 0))
                )

            print(
                "All feature values finite:",
                bool(np.isfinite(features).all())
            )

            print("=======================================")

    except ValueError:
        print("Please enter a valid number.")

    except Exception as error:
        print("Inspection failed:", error)


def main():

    print("\nSIGNCONNECT AI - DATASET MANAGER")

    files = list_sequences()

    if files:
        inspect_sequence(files)


if __name__ == "__main__":
    main()
