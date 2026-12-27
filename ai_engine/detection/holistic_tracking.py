
import cv2
import mediapipe as mp


class HolisticTracker:

    def __init__(self):

        self.mp_holistic = mp.solutions.holistic
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_face_mesh = mp.solutions.face_mesh

        self.tracker = self.mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            refine_face_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

    def process(self, frame):

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        rgb.flags.writeable = False

        results = self.tracker.process(rgb)

        rgb.flags.writeable = True

        # Draw body landmarks
        if results.pose_landmarks:
            self.mp_draw.draw_landmarks(
                frame,
                results.pose_landmarks,
                self.mp_holistic.POSE_CONNECTIONS
            )

        # Draw left hand
        if results.left_hand_landmarks:
            self.mp_draw.draw_landmarks(
                frame,
                results.left_hand_landmarks,
                self.mp_holistic.HAND_CONNECTIONS
            )

        # Draw right hand
        if results.right_hand_landmarks:
            self.mp_draw.draw_landmarks(
                frame,
                results.right_hand_landmarks,
                self.mp_holistic.HAND_CONNECTIONS
            )

        # Draw facial contours
        if results.face_landmarks:
            self.mp_draw.draw_landmarks(
                frame,
                results.face_landmarks,
                self.mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None
            )

        return frame, results

    def close(self):
        self.tracker.close()


def main():

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        print("Camera unavailable!")
        return

    tracker = HolisticTracker()

    print("SIGNCONNECT AI")
    print("Full-body tracking activated.")
    print("Press Q to exit.")

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Frame capture failed.")
                break

            frame = cv2.flip(frame, 1)

            frame, results = tracker.process(frame)

            # Display detection status
            hand_status = (
                "Detected"
                if results.left_hand_landmarks
                or results.right_hand_landmarks
                else "Not detected"
            )

            body_status = (
                "Detected"
                if results.pose_landmarks
                else "Not detected"
            )

            face_status = (
                "Detected"
                if results.face_landmarks
                else "Not detected"
            )

            cv2.putText(
                frame,
                f"Hands: {hand_status}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Body: {body_status}",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Face: {face_status}",
                (15, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "SignConnect AI - Holistic Tracking",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        tracker.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
