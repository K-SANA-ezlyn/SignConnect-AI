
import cv2

from ai_engine.detection.holistic_tracking import HolisticTracker
from ai_engine.preprocessing.landmark_extractor import LandmarkExtractor


def main():

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        print("ERROR: Camera unavailable")
        return

    tracker = HolisticTracker()
    extractor = LandmarkExtractor()

    print("SIGNCONNECT AI - FEATURE EXTRACTION")
    print("Press Q to exit.")

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Camera frame unavailable")
                break

            frame = cv2.flip(frame, 1)

            frame, results = tracker.process(frame)

            features = extractor.extract(results)

            cv2.putText(
                frame,
                f"Features extracted: {len(features)}",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "SignConnect AI - Feature Extraction",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        tracker.close()
        camera.release()
        cv2.destroyAllWindows()

        print("Feature extraction stopped.")


if __name__ == "__main__":
    main()
