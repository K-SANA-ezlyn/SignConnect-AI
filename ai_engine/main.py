
import cv2

from ai_engine.camera.camera_test import main as camera_test
from ai_engine.detection.hand_detection import HandDetector


def run_signconnect():

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        print("Camera unavailable!")
        camera.release()
        return

    detector = HandDetector()

    print("SIGNCONNECT AI STARTED")
    print("Hand tracking activated.")
    print("Press Q to exit.")

    try:
        while True:

            success, frame = camera.read()

            if not success:
                print("Unable to read camera frame.")
                break

            # Mirror the webcam
            frame = cv2.flip(frame, 1)

            # Detect hands
            frame, results, hand_count = detector.detect(frame)

            # Display hand count
            cv2.putText(
                frame,
                f"Hands detected: {hand_count}",
                (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "SIGNCONNECT AI - LIVE TRACKING",
                (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

            cv2.imshow(
                "SignConnect AI",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        detector.close()
        camera.release()
        cv2.destroyAllWindows()

        print("SignConnect AI stopped.")


if __name__ == "__main__":
    run_signconnect()
