
import os
import sys
import time

import cv2
import dlib
import numpy as np

MODELE_PAR_DEFAUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modeles", "complet_defaut.dat")

# Largeur maximale des visages utilisée à l'entraînement (option --largeur-visage d'entrainer.py).
# On applique la même réduction ici pour prédire dans les mêmes conditions qu'à l'entraînement.
LARGEUR_VISAGE = 300

# ------------------------------------------------------------------------------
# Indices utiles pour l'équipe (numérotation à partir de 0)
# ------------------------------------------------------------------------------
REGIONS = {
    "machoire":   list(range(0, 17)),
    "sourcil_g":  list(range(17, 22)),
    "sourcil_d":  list(range(22, 27)),
    "nez":        list(range(27, 36)),
    "oeil_g":     list(range(36, 42)),
    "oeil_d":     list(range(42, 48)),
    "levres_ext": list(range(48, 60)),
    "levres_int": list(range(60, 68)),
}
# Points de la formule du MAR de Xavier.docx : p49, p51, p52, p53, p55, p57, p58, p59
POINTS_MAR = {"coin_g": 48, "haut_1": 50, "haut_2": 51, "haut_3": 52,
              "coin_d": 54, "bas_3": 56, "bas_2": 57, "bas_1": 58}
# Points pour l'inclinaison de la tête (solvePnP) : p31, p9, p37, p46, p49, p55
POINTS_POSE = {"bout_nez": 30, "menton": 8, "oeil_g_ext": 36, "oeil_d_ext": 45,
               "bouche_g": 48, "bouche_d": 54}


class DetecteurLandmarks:
    """Charge le modèle une seule fois, puis prédit les 68 points pour chaque visage."""

    def __init__(self, chemin_modele=MODELE_PAR_DEFAUT, largeur_visage=LARGEUR_VISAGE,
                 echelle_boite=1.0, decalage_x=0.0, decalage_y=0.0):
        """
        chemin_modele  : fichier .dat entraîné par entrainer.py
        largeur_visage : largeur max. du visage avant prédiction (même valeur qu'à l'entraînement)
        echelle_boite, decalage_x, decalage_y :
            ajustement de la boîte du MTCNN pour qu'elle ressemble aux boîtes de 300-W
            (décalages en fraction de la largeur / hauteur de la boîte).
            Par défaut : aucun ajustement. Valeurs à calibrer à l'étape 6.
        """
        if not os.path.isfile(chemin_modele):
            raise FileNotFoundError(f"Modèle introuvable : {chemin_modele}")
        self.predictor = dlib.shape_predictor(chemin_modele)
        self.largeur_visage = largeur_visage
        self.echelle_boite = echelle_boite
        self.decalage_x = decalage_x
        self.decalage_y = decalage_y

    def _ajuster(self, boite):
        """Applique l'ajustement de boîte (identité par défaut).
        Retourne (l, t, w, h) en entiers, comme les boîtes de 300-W utilisées à l'entraînement."""
        x1, y1, x2, y2 = [float(v) for v in np.asarray(boite, dtype=float).ravel()[:4]]
        w, h = x2 - x1, y2 - y1
        cx = (x1 + x2) / 2 + self.decalage_x * w
        cy = (y1 + y2) / 2 + self.decalage_y * h
        w, h = w * self.echelle_boite, h * self.echelle_boite
        return (int(round(cx - w / 2)), int(round(cy - h / 2)),
                max(1, int(round(w))), max(1, int(round(h))))

    def predire(self, image, boite, ordre_couleurs="BGR"):
        """
        image          : numpy (H, W, 3) en BGR (cv2.imread) ou RGB, ou (H, W) en gris
        boite          : (x1, y1, x2, y2) en pixels, format du MTCNN de facenet-pytorch
        ordre_couleurs : "BGR" (OpenCV, par défaut) ou "RGB" (PIL, facenet-pytorch)
        Retour         : numpy float (68, 2), coordonnées (x, y) dans l'image d'origine
        """
        if image.ndim == 3:
            code = cv2.COLOR_BGR2GRAY if ordre_couleurs.upper() == "BGR" else cv2.COLOR_RGB2GRAY
            gris = cv2.cvtColor(image, code)
        else:
            gris = image
        l, t, w, h = self._ajuster(boite)

        # Même préparation qu'à l'entraînement (fonction reduire() d'entrainer.py) :
        # recadrage avec une marge de 50 % de la boîte, puis réduction à largeur_visage px max.
        marge_x, marge_y = w // 2, h // 2
        x0, y0 = max(0, l - marge_x), max(0, t - marge_y)
        x1, y1 = min(gris.shape[1], l + w + marge_x), min(gris.shape[0], t + h + marge_y)
        crop = gris[y0:y1, x0:x1]
        echelle = min(1.0, self.largeur_visage / max(w, 1)) if self.largeur_visage else 1.0
        if echelle < 1.0:
            crop = cv2.resize(crop, None, fx=echelle, fy=echelle, interpolation=cv2.INTER_AREA)

        rl, rt = int(round((l - x0) * echelle)), int(round((t - y0) * echelle))
        rect = dlib.rectangle(rl, rt, rl + int(round(w * echelle)) - 1, rt + int(round(h * echelle)) - 1)
        shape = self.predictor(np.ascontiguousarray(crop), rect)

        pts = np.array([[p.x, p.y] for p in shape.parts()], dtype=float)
        return pts / echelle + [x0, y0]       # retour dans les coordonnées de l'image d'origine

    def predire_tous(self, image, boites, ordre_couleurs="BGR"):
        """Plusieurs visages : retourne une liste de tableaux (68, 2)."""
        return [self.predire(image, b, ordre_couleurs) for b in boites]


def dessiner(image, points, boite=None, numeros=False):
    """Dessine les points (et la boîte) sur une copie de l'image. Utile pour vérifier / captures."""
    sortie = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if boite is not None:
        x1, y1, x2, y2 = [int(v) for v in boite]
        cv2.rectangle(sortie, (x1, y1), (x2, y2), (0, 255, 0), 2)
    r = max(2, sortie.shape[1] // 400)
    couleurs = {"machoire": (255, 255, 255), "sourcil_g": (255, 128, 0), "sourcil_d": (255, 128, 0),
                "nez": (0, 255, 255), "oeil_g": (0, 255, 0), "oeil_d": (0, 255, 0),
                "levres_ext": (0, 0, 255), "levres_int": (0, 0, 255)}
    for region, idx in REGIONS.items():
        for i in idx:
            x, y = int(round(points[i][0])), int(round(points[i][1]))
            cv2.circle(sortie, (x, y), r, couleurs[region], -1)
            if numeros:
                cv2.putText(sortie, str(i), (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                            couleurs[region], 1, cv2.LINE_AA)
    return sortie


# ------------------------------------------------------------------------------
# Démonstration :
#   python landmarks.py photo.jpg                     (MTCNN si possible, sinon détecteur de dlib)
#   python landmarks.py photo.jpg --detecteur dlib    (forcer le détecteur de dlib)
#   python landmarks.py photo.jpg --modele modeles\complet_leger.dat
# ------------------------------------------------------------------------------
def detecter_visages(image, choix="auto"):
    """
    Trouve les boîtes des visages pour la démonstration.
    Retourne (liste de boîtes (x1, y1, x2, y2), liste de scores ou None, nom du détecteur).
    - "mtcnn" : MTCNN de facenet-pytorch (comme le coéquipier) ;
    - "dlib"  : détecteur de visages intégré à dlib (HOG), sans dépendance réseau ;
    - "auto"  : MTCNN, et dlib si facenet-pytorch ne peut pas être chargé
                (par exemple quand Smart App Control de Windows bloque un fichier de Python).
    """
    if choix in ("auto", "mtcnn"):
        try:
            from facenet_pytorch import MTCNN
        except (ImportError, OSError) as e:
            if choix == "mtcnn":
                raise
            print(f"[INFO] MTCNN indisponible ({e}).")
            print("       On utilise le détecteur de visages de dlib à la place.")
        else:
            mtcnn = MTCNN(keep_all=True, device="cpu")
            boites, probas = mtcnn.detect(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            if boites is None:
                return [], None, "MTCNN"
            # facenet-pytorch peut renvoyer un tableau numpy « d'objets » : on le convertit en nombres
            return [np.asarray(b, dtype=float) for b in boites], list(probas), "MTCNN"

    detecteur_dlib = dlib.get_frontal_face_detector()
    rects = detecteur_dlib(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 1)   # 1 = agrandit l'image une fois
    boites = [np.array([r.left(), r.top(), r.right(), r.bottom()], dtype=float) for r in rects]
    return boites, None, "dlib (HOG)"


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Démonstration : visages + 68 points")
    ap.add_argument("image", help="photo à analyser")
    ap.add_argument("--modele", default=MODELE_PAR_DEFAUT, help="fichier .dat du modèle")
    ap.add_argument("--detecteur", choices=["auto", "mtcnn", "dlib"], default="auto",
                    help="détecteur de visages utilisé pour la démonstration")
    args = ap.parse_args()

    image = cv2.imread(args.image)
    if image is None:
        print(f"[ÉCHEC] image illisible : {args.image}")
        sys.exit(1)

    boites, probas, nom_detecteur = detecter_visages(image, args.detecteur)
    print(f"Détecteur de visages : {nom_detecteur} — {len(boites)} visage(s)")
    if not boites:
        print("Aucun visage détecté.")
        sys.exit(0)

    detecteur = DetecteurLandmarks(args.modele)
    sortie = image
    for i, boite in enumerate(boites):
        t0 = time.perf_counter()
        points = detecteur.predire(image, boite)
        ms = (time.perf_counter() - t0) * 1000
        confiance = f"confiance {probas[i]:.2f}, " if probas is not None else ""
        print(f"Visage {i + 1} : {confiance}boîte {np.round(boite).astype(int).tolist()}, "
              f"68 points en {ms:.2f} ms")
        print(f"   points MAR  : " + ", ".join(f"{k}={tuple(np.round(points[v]).astype(int))}"
                                                for k, v in POINTS_MAR.items()))
        # Numéros des points seulement si le visage est assez grand pour qu'ils soient lisibles
        sortie = dessiner(sortie, points, boite, numeros=(boite[2] - boite[0]) >= 250)

    chemin_sortie = os.path.splitext(args.image)[0] + "_landmarks.jpg"
    cv2.imwrite(chemin_sortie, sortie)
    print(f"Résultat enregistré : {chemin_sortie}")
