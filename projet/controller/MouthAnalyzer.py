import numpy as np


def _idx(n):
    """Numérotation des points de 1 à 68 (document de Xavier) → indice Python de 0 à 67."""
    return n - 1


def shape_to_np(shape, dtype=np.float64):
    return np.array([[shape.part(i).x, shape.part(i).y]
                     for i in range(shape.num_parts)], dtype=dtype)


class MouthAnalyzer:
    """Calcule le MAR (Mouth Aspect Ratio) : plus la bouche est ouverte, plus il est grand."""

    OUTER = {"vertical": [(51, 59), (52, 58), (53, 57)], "horizontal": (49, 55)}
    INNER = {"vertical": [(62, 68), (63, 67), (64, 66)], "horizontal": (61, 65)}

    def __init__(self, use_inner_lips=False):
        self.points = self.INNER if use_inner_lips else self.OUTER

    @staticmethod
    def _dist(lm, a, b):
        return float(np.linalg.norm(lm[_idx(a)] - lm[_idx(b)]))

    def compute(self, landmarks):
        lm = np.asarray(landmarks, dtype=np.float64)
        vertical = sum(self._dist(lm, a, b) for a, b in self.points["vertical"])
        horizontal = self._dist(lm, *self.points["horizontal"])
        if horizontal < 1e-6:
            return 0.0
        return vertical / (2.0 * horizontal)


if __name__ == "__main__":
    import cv2
    import dlib

    predictor = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")
    mouth = MouthAnalyzer()

    frame = cv2.imread("image.jpg")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    x, y, w, h = 100, 80, 200, 200
    rect = dlib.rectangle(int(x), int(y), int(x + w), int(y + h))

    landmarks = shape_to_np(predictor(gray, rect))
    print(f"MAR = {mouth.compute(landmarks):.3f}")