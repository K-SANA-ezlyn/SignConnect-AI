
import cv2


def main():
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        print("Camera 0 unavailable. Trying default camera backend...")
        camera.release()
        camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Could not open webcam.")
        return

    print("SIGNCONNECT AI")
    print("Camera connected successfully!")
    print("Press Q to close the camera.")

    while True:
        success, frame = camera.read()

        if not success:
            print("ERROR: Unable to capture frame.")
            break

        frame = cv2.flip(frame, 1)

        cv2.putText(
            frame,
            "SIGNCONNECT AI",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

        cv2.imshow("SignConnect AI - Webcam", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()

    print("Camera stopped successfully.")


if __name__ == "__main__":
    main()
