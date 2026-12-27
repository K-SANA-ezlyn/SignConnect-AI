
import cv2
import numpy as np
import re
import time

from pathlib import Path
from datetime import datetime

from ai_engine.detection.holistic_tracking import HolisticTracker
from ai_engine.preprocessing.landmark_extractor import LandmarkExtractor


DATASET_DIR = Path("dataset/processed/sequences")


def main():

    label = input("Enter ISL sign label (example: HELLO): ").strip()

    if not label:
        print("ERROR: A sign label is required.")
        return

    safe_label = re.sub(r"[^A-Za-z0-9_-]", "_", label)

    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        print("ERROR: Could not open webcam.")
        return

    tracker = HolisticTracker()
    extractor = LandmarkExtractor()

    sequence = []
    timestamps = []

    recording = False
    start_time = None

    print("\nSIGNCONNECT AI DATASET RECORDER")
    print("--------------------------------")
    print("Sign label:", label)
    print("Press R to start recording.")
    print("Press S to save the recorded sequence.")
    print("Press Q to quit without saving.")

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Camera frame unavailable.")
                break

            frame = cv2.flip(frame, 1)

            frame, results = tracker.process(frame)

            features = extractor.extract(results)

            if recording:

                sequence.append(features.copy())

                timestamps.append(
                    time.perf_counter() - start_time
                )

            status = "RECORDING" if recording else "READY"

            cv2.putText(
                frame,
                f"Sign: {label}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Status: {status}",
                (15, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255) if recording else (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Frames: {len(sequence)}",
                (15, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "SignConnect AI - Dataset Recorder",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            # Start recording
            if key == ord("r") and not recording:

                sequence = []
                timestamps = []

                recording = True
                start_time = time.perf_counter()

                print("Recording started...")

            # Stop and save
            elif key == ord("s") and recording:

                recording = False

                if len(sequence) < 10:
                    print("Sequence too short. Not saved.")
                    sequence = []
                    timestamps = []
                    continue

                features_array = np.asarray(
                    sequence,
                    dtype=np.float32
                )

                timestamps_array = np.asarray(
                    timestamps,
                    dtype=np.float64
                )

                filename = (
                    f"{safe_label}_"
                    f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.npz"
                )

                save_path = DATASET_DIR / filename

                np.savez_compressed(
                    save_path,
                    features=features_array,
                    timestamps=timestamps_array,
                    label=np.array(label),
                    feature_version=np.array("v1_1666"),
                    feature_count=np.array(1666)
                )

                print("\nSequence saved!")
                print("Location:", save_path)
                print("Frames:", len(sequence))
                print("Features per frame:", features_array.shape[1])

                sequence = []
                timestamps = []

            # Exit
            elif key == ord("q"):
                print("Exiting recorder.")
                break

    finally:

        tracker.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
