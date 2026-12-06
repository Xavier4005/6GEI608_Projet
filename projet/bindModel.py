import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from mtcnn.core.detect import create_mtcnn_net, MtcnnDetector

from landmarks.landmarks import DetecteurLandmarks, LARGEUR_VISAGE


class bindModel:


    def __init__(self, chemin_modele, chemins_mtcnn, seuil_confiance=0.90, marge=0.0,
                 min_face_size=80, device=None, largeur_visage=LARGEUR_VISAGE):
        if not Path(chemin_modele).is_file():
            raise FileNotFoundError(f"Modèle dlib introuvable : {chemin_modele}")
        for nom in ("pnet", "rnet", "onet"):
            if not Path(chemins_mtcnn[nom]).is_file():
                raise FileNotFoundError(f"Modèle MTCNN ({nom}) introuvable : {chemins_mtcnn[nom]}")

        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.seuil_confiance = seuil_confiance
        self.marge = marge

        pnet, rnet, onet = create_mtcnn_net(
            p_model_path=chemins_mtcnn["pnet"],
            r_model_path=chemins_mtcnn["rnet"],
            o_model_path=chemins_mtcnn["onet"],
            use_cuda=(self.device == 'cuda'),
        )
        self.mtcnn = MtcnnDetector(pnet=pnet, rnet=rnet, onet=onet, min_face_size=min_face_size)

        # ② : on réutilise DetecteurLandmarks (landmarks.py) au lieu d'appeler dlib « à nu ».
        #     Il passe l'image en gris, recadre avec 50 % de marge et réduit le visage
        #     à largeur_visage px, comme reduire() d'entrainer.py.
        #     marge de chaque côté = marge × largeur  →  boîte totale × (1 + 2 × marge).
        self.landmarks = DetecteurLandmarks(chemin_modele, largeur_visage=largeur_visage,
                                            echelle_boite=1.0 + 2.0 * marge)
        self.predictor = self.landmarks.predictor

    def _charger_image(self, source, ordre_couleurs="RGB"):
        """Retourne (image PIL RGB, numpy RGB). Un tableau numpy est lu selon ordre_couleurs."""
        if isinstance(source, (str, Path)):
            img_pil = Image.open(source).convert('RGB')
        elif isinstance(source, Image.Image):
            img_pil = source.convert('RGB')
        elif isinstance(source, np.ndarray):
            tableau = source.astype(np.uint8)
            if tableau.ndim == 3 and ordre_couleurs.upper() == "BGR":
                tableau = tableau[:, :, ::-1]                    # cv2.imread / webcam → RGB
            img_pil = Image.fromarray(np.ascontiguousarray(tableau)).convert('RGB')
        else:
            raise TypeError(f"Type d'image non supporté : {type(source)}")

        img_np = np.ascontiguousarray(np.array(img_pil))
        return img_pil, img_np

    def detecter(self, source, ordre_couleurs="RGB"):
        """
        source         : chemin, image PIL ou tableau numpy
        ordre_couleurs : "RGB" (PIL) ou "BGR" (cv2.imread, cv2.VideoCapture) pour un tableau numpy
        Retour         : liste triée par confiance décroissante de
                         {"boite", "boite_mtcnn", "confiance", "points" (68, 2) float}
        """
        _, img_np = self._charger_image(source, ordre_couleurs)

        img_bgr = np.ascontiguousarray(img_np[:, :, ::-1])     # le MTCNN de l'équipe attend du BGR
        with torch.no_grad():
            bboxs, _ = self.mtcnn.detect_face(img_bgr)
        if bboxs is None or len(bboxs) == 0:
            return []

        detections = []
        for b in np.asarray(bboxs, dtype=float):
            box, p = b[:4], float(b[4])
            if p < self.seuil_confiance:
                continue

            points = self.landmarks.predire(img_np, box, ordre_couleurs="RGB")
            l, t, w, h = self.landmarks._ajuster(box)          # boîte réellement donnée à dlib
            detections.append({
                "boite": (l, t, l + w - 1, t + h - 1),
                "boite_mtcnn": tuple(float(v) for v in box),
                "confiance": p,
                "points": points,
            })
        return sorted(detections, key=lambda d: -d["confiance"])

    def dessiner(self, source, detections, chemin_sortie='verification.jpg', ordre_couleurs="RGB"):
        img_pil, _ = self._charger_image(source, ordre_couleurs)
        dessin = img_pil.copy()
        d = ImageDraw.Draw(dessin)

        for det in detections:
            d.rectangle(det["boite"], outline='lime', width=2)
            for x, y in det["points"]:
                d.ellipse([x - 2, y - 2, x + 2, y + 2], fill='blue')

        if chemin_sortie:
            dessin.save(chemin_sortie)
        return dessin


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="MTCNN de l'équipe + 68 points (dlib)")
    ap.add_argument("image", help="photo à tester")
    ap.add_argument("--modele", default="modeles/complet_defaut.dat", help="fichier .dat de dlib")
    ap.add_argument("--seuil", type=float, default=0.90)
    ap.add_argument("--marge", type=float, default=0.0)
    args = ap.parse_args()

    EXPERIMENTS = {
        "name": "exp_02_lr_ajuste",
        "pnet": "./mtcnn_modele/pnet_epoch_12.pt",
        "rnet": "./mtcnn_modele/rnet_epoch_12.pt",
        "onet": "./mtcnn_modele/onet_epoch_14.pt",
    }

    t0 = time.perf_counter()
    modele = bindModel(args.modele, EXPERIMENTS, seuil_confiance=args.seuil,
                       marge=args.marge, device='cpu')
    print(f"Modèles chargés en {(time.perf_counter() - t0) * 1000:.0f} ms ({EXPERIMENTS['name']})")

    t0 = time.perf_counter()
    detections = modele.detecter(args.image)
    print(f"{len(detections)} visage(s) en {(time.perf_counter() - t0) * 1000:.1f} ms")

    for i, det in enumerate(detections, 1):
        pts = det["points"]
        print(f"Visage {i} : confiance {det['confiance']:.3f}, boîte {det['boite']}, "
              f"{len(pts)} points")
        print(f"   bout du nez (30) = {tuple(np.round(pts[30], 1))}, menton (8) = {tuple(np.round(pts[8], 1))}")

    if detections:
        sortie = str(Path(args.image).with_suffix("")) + "_verification.jpg"
        modele.dessiner(args.image, detections, sortie)
        print(f"Image annotée : {sortie}")