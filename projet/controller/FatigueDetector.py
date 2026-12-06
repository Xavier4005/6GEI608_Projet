"""
Moteur de détection de fatigue sur une photo, sans interface graphique.
    ① MTCNN → ② 68 points → ③ MAR + pose de la tête → ④ bâillement + tête penchée vers le bas
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# Le package « mtcnn » est rangé dans mtcnn-pytorch/
DOSSIER_PROJET = Path(__file__).resolve().parent.parent
for _chemin in (DOSSIER_PROJET / "mtcnn-pytorch", DOSSIER_PROJET):
    if _chemin.is_dir() and str(_chemin) not in sys.path:
        sys.path.insert(0, str(_chemin))

from controller.MouthAnalyzer import MouthAnalyzer          # noqa: E402
from controller.HeadPoseEstimator import HeadPoseEstimator  # noqa: E402
from controller.YawnDetector import YawnDetector            # noqa: E402
from controller.HeadDownDetector import HeadDownDetector    # noqa: E402

# Réglages (mêmes valeurs que main.py)
MODELE_DLIB = DOSSIER_PROJET / "landmarks_modele" / "complet_defaut.dat"
CHEMINS_MTCNN = {
    "name": "exp_02_lr_ajuste",
    "pnet": str(DOSSIER_PROJET / "mtcnn_modele" / "pnet_epoch_12.pt"),
    "rnet": str(DOSSIER_PROJET / "mtcnn_modele" / "rnet_epoch_12.pt"),
    "onet": str(DOSSIER_PROJET / "mtcnn_modele" / "onet_epoch_14.pt"),
}
SEUIL_MTCNN = 0.90
SEUIL_BAILLEMENT = 0.45
SEUIL_TETE_PENCHEE = 15.0     # pitch (°) au-dessus duquel la tête est penchée vers le bas


@dataclass
class VisageAnalyse:
    """Résultat pour un visage de la photo."""
    boite: tuple
    confiance: float
    points: np.ndarray
    mar_int: float                    # lèvres intérieures (sert au bâillement)
    mar_ext: float
    pose: dict | None                 # None si solvePnP échoue
    baillement: bool
    tete_penchee: bool | None         # None = non évaluable
    raison_tete: str = ""


@dataclass
class ResultatFatigue:
    """Résultat pour toute la photo."""
    visages: list[VisageAnalyse] = field(default_factory=list)
    image_annotee: np.ndarray | None = None
    temps_ms: float = 0.0

    # Les trois détections, cumulées sur tous les visages de la photo
    @property
    def visage(self) -> bool:
        return len(self.visages) > 0

    @property
    def baillement(self) -> bool:
        return any(v.baillement for v in self.visages)

    @property
    def tete_penchee(self) -> bool | None:
        """True si au moins un visage a la tête penchée ; None si non évaluable partout."""
        valeurs = [v.tete_penchee for v in self.visages]
        if any(v is True for v in valeurs):
            return True
        if valeurs and all(v is None for v in valeurs):
            return None
        return False

    def detections(self) -> list[str]:
        noms = []
        if self.visage:
            noms.append("visage")
        if self.baillement:
            noms.append("bâillement")
        if self.tete_penchee:
            noms.append("tête penchée vers le bas")
        return noms

    def phrase(self) -> str:
        """Par exemple « 2 détections : visage + bâillement »."""
        noms = self.detections()
        if not noms:
            return "Aucun visage détecté"
        n = len(noms)
        texte = f"{n} détection{'s' if n > 1 else ''} : " + " + ".join(noms)
        if n == 1:
            texte += " (aucun signe de fatigue)"
        return texte


class FatigueDetector:
    """Charge MTCNN + dlib une seule fois, puis analyse des photos."""

    def __init__(self, seuil_mtcnn=SEUIL_MTCNN, seuil_baillement=SEUIL_BAILLEMENT,
                 seuil_tete=SEUIL_TETE_PENCHEE, device="cpu"):
        from bindModel import bindModel
        self.modele = bindModel(str(MODELE_DLIB), CHEMINS_MTCNN, seuil_confiance=seuil_mtcnn,
                                device=device)
        self.baillement = YawnDetector(seuil=seuil_baillement)
        self.tete = HeadDownDetector(seuil=seuil_tete)

    def detecter(self, image_bgr) -> ResultatFatigue:
        """Analyse une image OpenCV (BGR) et renvoie les détections + l'image annotée."""
        t0 = time.perf_counter()
        resultat = ResultatFatigue()
        for det in self.modele.detecter(image_bgr, ordre_couleurs="BGR"):
            pts = np.asarray(det["points"], dtype=float)
            pose = HeadPoseEstimator().estimate(pts, image_bgr.shape)
            mar_ext = MouthAnalyzer().compute(pts)
            bouche = self.baillement.detect(pts)
            tete = self.tete.detect(pose)

            tete_penchee, raison = tete["baissee"], ""
            if pose is None:
                raison = "pose inconnue"
            elif bouche["baille"] and tete_penchee:
                # La bouche ouverte fait descendre le menton et fausse le pitch (même règle que main.py)
                tete_penchee, raison = None, "bâillement"

            resultat.visages.append(VisageAnalyse(
                boite=tuple(det["boite"]), confiance=float(det["confiance"]), points=pts,
                mar_int=bouche["mar"], mar_ext=mar_ext, pose=pose,
                baillement=bouche["baille"], tete_penchee=tete_penchee, raison_tete=raison))

        resultat.image_annotee = annoter(image_bgr, resultat)
        resultat.temps_ms = (time.perf_counter() - t0) * 1000
        return resultat


def annoter(image_bgr, resultat: ResultatFatigue):
    """Copie de l'image avec, pour chaque visage : boîte, 68 points, direction du nez, étiquettes."""
    sortie = image_bgr.copy()
    for i, v in enumerate(resultat.visages, 1):
        l, t, r, b = [int(x) for x in v.boite]
        epais = max(2, (r - l) // 150)
        cv2.rectangle(sortie, (l, t), (r, b), (0, 255, 0), epais)
        rayon = max(1, (r - l) // 120)
        for k, (x, y) in enumerate(v.points):
            couleur = (0, 0, 255) if k >= 48 else (0, 255, 0) if 36 <= k < 48 else (255, 255, 255)
            cv2.circle(sortie, (int(round(x)), int(round(y))), rayon, couleur, -1)
        if v.pose is not None:
            bout, _ = cv2.projectPoints(np.array([[0.0, 0.0, -500.0]]), v.pose["rvec"], v.pose["tvec"],
                                        v.pose["K"], np.zeros((4, 1)))
            p1 = tuple(int(c) for c in v.pose["image_points"][0])
            p2 = tuple(int(c) for c in bout.reshape(2))
            cv2.line(sortie, p1, p2, (255, 0, 0), epais)

        etiquettes = []
        if v.baillement:
            etiquettes.append("BAILLEMENT")
        if v.tete_penchee:
            etiquettes.append("TETE PENCHEE")
        taille = max(0.6, (r - l) / 280)
        if len(resultat.visages) > 1:
            cv2.putText(sortie, f"#{i}", (l, max(20, t - 8)), cv2.FONT_HERSHEY_SIMPLEX, taille,
                        (0, 255, 0), max(2, int(2 * taille)), cv2.LINE_AA)
        for k, e in enumerate(etiquettes):
            y = min(sortie.shape[0] - 10, b + int(32 * taille) * (k + 1))
            cv2.putText(sortie, e, (max(0, l), y), cv2.FONT_HERSHEY_SIMPLEX, taille,
                        (0, 0, 255), max(2, int(2 * taille)), cv2.LINE_AA)
    return sortie
