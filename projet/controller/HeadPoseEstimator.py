import numpy as np
import cv2


def _idx(n):
    """Numérotation des points de 1 à 68 (document de Xavier) → indice Python de 0 à 67."""
    return n - 1


def shape_to_np(shape, dtype=np.float64):
    return np.array([[shape.part(i).x, shape.part(i).y]
                     for i in range(shape.num_parts)], dtype=dtype)


class HeadPoseEstimator:
    """Estime l'orientation de la tête (pitch, yaw, roll) avec solvePnP sur 6 points du visage."""

    LANDMARK_IDS = [31, 9, 37, 46, 49, 55]

    MODEL_POINTS = np.array([
        [   0.0,    0.0,   0.0],
        [   0.0,  330.0,  65.0],
        [-225.0, -170.0, 135.0],
        [ 225.0, -170.0, 135.0],
        [-150.0,  150.0, 125.0],
        [ 150.0,  150.0, 125.0],
    ], dtype=np.float64)

    def __init__(self, camera_matrix=None, dist_coeffs=None):
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs if dist_coeffs is not None else np.zeros((4, 1))
        self._prev = None

    @staticmethod
    def approx_camera_matrix(image_shape):
        h, w = image_shape[:2]
        f = float(w)
        return np.array([[f, 0, w / 2.0],
                         [0, f, h / 2.0],
                         [0, 0, 1.0]], dtype=np.float64)

    @staticmethod
    def rotation_to_euler(R):
        sy = np.hypot(R[0, 0], R[1, 0])
        if sy > 1e-6:
            pitch = np.arctan2(R[2, 1], R[2, 2])
            yaw = np.arctan2(-R[2, 0], sy)
            roll = np.arctan2(R[1, 0], R[0, 0])
        else:
            pitch = np.arctan2(-R[1, 2], R[1, 1])
            yaw = np.arctan2(-R[2, 0], sy)
            roll = 0.0
        return tuple(float(np.degrees(a)) for a in (pitch, yaw, roll))

    def estimate(self, landmarks, image_shape, use_previous=False):
        lm = np.asarray(landmarks, dtype=np.float64)
        image_points = lm[[_idx(i) for i in self.LANDMARK_IDS]]
        K = (self.camera_matrix if self.camera_matrix is not None
             else self.approx_camera_matrix(image_shape))

        if use_previous and self._prev is not None:
            rvec, tvec = (v.copy() for v in self._prev)
        else:
            ok, rvec, tvec = cv2.solvePnP(self.MODEL_POINTS, image_points, K,
                                          self.dist_coeffs, flags=cv2.SOLVEPNP_EPNP)
            if not ok:
                return None

        ok, rvec, tvec = cv2.solvePnP(self.MODEL_POINTS, image_points, K,
                                      self.dist_coeffs, rvec, tvec,
                                      useExtrinsicGuess=True,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None

        self._prev = (rvec, tvec)
        R, _ = cv2.Rodrigues(rvec)
        pitch, yaw, roll = self.rotation_to_euler(R)
        return {"pitch": pitch, "yaw": yaw, "roll": roll,
                "rvec": rvec, "tvec": tvec, "image_points": image_points, "K": K}

    def draw(self, frame, pose, length=500.0):
        if pose is None:
            return frame
        for (x, y) in pose["image_points"].astype(int):
            cv2.circle(frame, (int(x), int(y)), 3, (0, 0, 255), -1)
        nose_end, _ = cv2.projectPoints(np.array([[0.0, 0.0, -length]]),
                                        pose["rvec"], pose["tvec"],
                                        pose["K"], self.dist_coeffs)
        p1 = tuple(pose["image_points"][0].astype(int))
        p2 = tuple(nose_end.reshape(2).astype(int))
        cv2.line(frame, p1, p2, (255, 0, 0), 2)
        txt = f"P:{pose['pitch']:+.1f} Y:{pose['yaw']:+.1f} R:{pose['roll']:+.1f}"
        cv2.putText(frame, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        return frame


if __name__ == "__main__":
    import dlib

    predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
    head = HeadPoseEstimator()

    frame = cv2.imread("image.jpg")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    x, y, w, h = 100, 80, 200, 200
    rect = dlib.rectangle(int(x), int(y), int(x + w), int(y + h))

    landmarks = shape_to_np(predictor(gray, rect))
    pose = head.estimate(landmarks, frame.shape)

    if pose:
        print(f"Pitch = {pose['pitch']:+.1f}°, Yaw = {pose['yaw']:+.1f}°, Roll = {pose['roll']:+.1f}°")
        cv2.imwrite("resultat.jpg", head.draw(frame, pose))