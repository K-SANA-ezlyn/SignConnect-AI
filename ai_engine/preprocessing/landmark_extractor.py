
import numpy as np


class LandmarkExtractor:

    def __init__(self):
        # Fixed feature dimensions:
        # Pose: 33 x 4
        # Face: 468 x 3
        # Left hand: 21 x 3
        # Right hand: 21 x 3
        # Presence flags: 4

        self.feature_size = 1666

    def _extract(self, landmark_list, count, dimensions):

        output = np.zeros(
            (count, dimensions),
            dtype=np.float32
        )

        if landmark_list is None:
            return output

        landmarks = landmark_list.landmark

        usable_count = min(len(landmarks), count)

        for i in range(usable_count):
            point = landmarks[i]

            output[i, 0] = point.x
            output[i, 1] = point.y
            output[i, 2] = point.z

            if dimensions == 4:
                output[i, 3] = getattr(
                    point, "visibility", 0.0
                )

        return output

    def extract(self, results):

        pose = self._extract(
            results.pose_landmarks,
            33,
            4
        )

        face = self._extract(
            results.face_landmarks,
            468,
            3
        )

        left_hand = self._extract(
            results.left_hand_landmarks,
            21,
            3
        )

        right_hand = self._extract(
            results.right_hand_landmarks,
            21,
            3
        )

        presence = np.array([
            float(results.pose_landmarks is not None),
            float(results.face_landmarks is not None),
            float(results.left_hand_landmarks is not None),
            float(results.right_hand_landmarks is not None)
        ], dtype=np.float32)

        features = np.concatenate([
            pose.flatten(),
            face.flatten(),
            left_hand.flatten(),
            right_hand.flatten(),
            presence
        ])

        return features.astype(np.float32)
