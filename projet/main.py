import numpy as np
from PIL import Image
import torch
import dlib
from pathlib import Path
from mtcnn.core.detect import create_mtcnn_net, MtcnnDetector

class bindModel:

    def __init__(self, chemin_modele, seuil_confiance=0.90, marge=0.0, device=None):
        if not Path(chemin_modele).is_file():
            raise FileNotFoundError(f"Modèle dlib introuvable : {chemin_modele}")

        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.seuil_confiance = seuil_confiance
        self.marge = marge

        self.mtcnn = MTCNN(keep_all=True, device=self.device)        # détecteur de visages
        self.predictor = dlib.shape_predictor(chemin_modele)         # régression de Kazemi

    def _charger_image(self, source):
        if isinstance(source, (str, Path)):
            img_pil = Image.open(source).convert('RGB')
        elif isinstance(source, Image.Image):
            img_pil = source.convert('RGB')
        elif isinstance(source, np.ndarray):
            img_pil = Image.fromarray(source.astype(np.uint8)).convert('RGB')
        else:
            raise TypeError(f"Type d'image non supporté : {type(source)}")

        img_np = np.ascontiguousarray(np.array(img_pil))             # entrée 1 de dlib
        return img_pil, img_np

    def _boite_vers_rect(self, box, largeur, hauteur):
        x1, y1, x2, y2 = (float(v) for v in box)

        w, h = x2 - x1, y2 - y1
        x1 -= self.marge * w
        x2 += self.marge * w
        y1 -= self.marge * h
        y2 += self.marge * h

        left = max(0, int(round(x1)))
        top = max(0, int(round(y1)))
        right = min(largeur - 1, int(round(x2)))
        bottom = min(hauteur - 1, int(round(y2)))
        return dlib.rectangle(left, top, right, bottom)

    def _shape_vers_numpy(self, shape):
        return np.array([[shape.part(i).x, shape.part(i).y]
                         for i in range(shape.num_parts)])

    def detecter(self, source):
        img_pil, img_np = self._charger_image(source)
        hauteur, largeur = img_np.shape[:2]

        boxes, probs = self.mtcnn.detect(img_pil)
        if boxes is None:
            return []

        detections = []
        for box, p in zip(boxes, probs):
            if p < self.seuil_confiance:
                continue

            rect = self._boite_vers_rect(box, largeur, hauteur)       # ① conversion
            shape = self.predictor(img_np, rect)                      # ② boîte → Ŝ(0), ③ cascade

            detections.append({
                "boite": (rect.left(), rect.top(), rect.right(), rect.bottom()),
                "confiance": float(p),
                "points": self._shape_vers_numpy(shape),
            })
        return detections

    def dessiner(self, source, detections, chemin_sortie='verification.jpg'):
        img_pil, _ = self._charger_image(source)
        dessin = img_pil.copy()
        d = ImageDraw.Draw(dessin)

        for det in detections:
            d.rectangle(det["boite"], outline='lime', width=2)
            for x, y in det["points"]:
                d.ellipse([x - 2, y - 2, x + 2, y + 2], fill='blue')

        dessin.save(chemin_sortie)
        return dessin

if __name__ == "__main__":

    EXPERIMENTS = {
            "name": "exp_02_lr_ajuste",
            "pnet": "./mtcnn_modele/pnet_epoch_12.pt",
            "rnet": "./mtcnn_modele/rnet_epoch_12.pt",
            "onet": "./mtcnn_modele/onet_epoch_14.pt",
        }

    pnet, rnet, onet = create_mtcnn_net(
            p_model_path=EXPERIMENTS["pnet"],
            r_model_path=EXPERIMENTS["rnet"],
            o_model_path=EXPERIMENTS["onet"],
            use_cuda=False,
        )
    detector = MtcnnDetector(pnet=pnet, rnet=rnet, onet=onet, min_face_size=80)
    bboxs, _ = detector.detect_face(img)