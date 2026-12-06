
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controller.HeadPoseEstimator import HeadPoseEstimator
from controller.HeadDownDetector import HeadDownDetector
from controller.YawnDetector import YawnDetector

FORME_IMAGE = (720, 1280, 3)
POSE_0 = [30, 8, 36, 45, 48, 54]


def visage_avec_pitch(pitch, rng):
    K = HeadPoseEstimator.approx_camera_matrix(FORME_IMAGE)
    rvec, _ = cv2.Rodrigues(np.radians([pitch, 0.0, 0.0]))
    proj, _ = cv2.projectPoints(HeadPoseEstimator.MODEL_POINTS, rvec, np.array([[0.0], [0.0], [2500.0]]),
                                K, np.zeros((4, 1)))
    pts = np.zeros((68, 2))
    pts[POSE_0] = proj.reshape(-1, 2) + rng.normal(0, 1.0, (6, 2))
    return pts


def bouche_avec_ouverture(ouverture, largeur=60.0):
    """Lèvres intérieures (points 60 à 67, 0-based) : coins 60 et 64, haut 61-63, bas 65-67."""
    pts = np.zeros((68, 2))
    pts[60], pts[64] = (0, 0), (largeur, 0)
    for haut, bas, x in ((61, 67, 0.25), (62, 66, 0.5), (63, 65, 0.75)):
        pts[haut] = (x * largeur, -ouverture / 2)
        pts[bas] = (x * largeur, ouverture / 2)
    pts[48], pts[54] = (-5, 0), (largeur + 5, 0)            # coins extérieurs (formule de Xavier)
    return pts


def main():
    rng = np.random.default_rng(0)
    ok = True

    print("1) Tête penchée vers le bas (seuil 15°)")
    tete, detecteur = HeadPoseEstimator(), HeadDownDetector(seuil=15.0)
    for vrai in (-10, 0, 5, 10, 14, 20, 25, 30, 40):
        r = detecteur.detect(tete.estimate(visage_avec_pitch(vrai, rng), FORME_IMAGE))
        attendu = vrai > 15
        bon = r["baissee"] == attendu
        ok &= bon
        print(f"   pitch réel {vrai:+4d}° → mesuré {r['pitch_rel']:+6.1f}° → tête baissée : "
              f"{'OUI' if r['baissee'] else 'non':<3} (attendu {'OUI' if attendu else 'non'})  {'✓' if bon else '✗'}")

    print("\n2) Bâillement (seuil MAR 0,50, bouche de 60 px de large)")
    baillement = YawnDetector(seuil=0.5)
    for ouverture, nom, attendu in ((0, "fermée", False), (6, "entrouverte", False), (15, "parole", False),
                                    (30, "grande ouverte", True), (45, "bâillement", True)):
        r = baillement.detect(bouche_avec_ouverture(ouverture))
        bon = r["baille"] == attendu
        ok &= bon
        print(f"   ouverture {ouverture:2d} px ({nom:<14}) → MAR {r['mar']:.3f} → bâillement : "
              f"{'OUI' if r['baille'] else 'non':<3} (attendu {'OUI' if attendu else 'non'})  {'✓' if bon else '✗'}")

    print("\nRÉSULTAT :", "OK" if ok else "ÉCHEC")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
