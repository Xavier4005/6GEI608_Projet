
import argparse
import os
import random
import xml.etree.ElementTree as ET
from collections import Counter

import cv2
import numpy as np

# Régions du schéma Multi-PIE à 68 points, indices à partir de 0 (comme dlib).
# Dans les formules du rapport (numérotées à partir de 1), il faut ajouter 1.
REGIONS = {
    "machoire":  (range(0, 17),  (255, 255, 255)),   # blanc
    "sourcils":  (range(17, 27), (255, 128, 0)),     # bleu clair (BGR)
    "nez":       (range(27, 36), (0, 255, 255)),     # jaune
    "yeux":      (range(36, 48), (0, 255, 0)),       # vert
    "bouche":    (range(48, 68), (0, 0, 255)),       # rouge
}


def lire_xml(chemin_xml):
    """Retourne une liste de dict {fichier, boites: [(left, top, w, h, points(68,2), ignore)]}."""
    racine = ET.parse(chemin_xml).getroot()
    images = []
    for img in racine.iter("image"):
        boites = []
        for box in img.findall("box"):
            parts = sorted(box.findall("part"), key=lambda p: int(p.get("name")))
            pts = np.array([[int(p.get("x")), int(p.get("y"))] for p in parts], dtype=np.int32)
            noms = [int(p.get("name")) for p in parts]
            boites.append({
                "left": int(box.get("left")), "top": int(box.get("top")),
                "width": int(box.get("width")), "height": int(box.get("height")),
                "points": pts, "noms": noms,
                "ignore": box.get("ignore", "0") == "1",
            })
        images.append({"fichier": img.get("file"), "boites": boites})
    return images


def verifier(images, dossier, nom_split):
    print(f"\n=== {nom_split} ===")
    manquantes, mauvais_nb, mauvais_noms = [], 0, 0
    tailles, sous_dossiers = [], Counter()
    n_visages = 0
    for im in images:
        sous_dossiers[im["fichier"].replace("\\", "/").split("/")[0]] += 1
        if not os.path.isfile(os.path.join(dossier, im["fichier"])):
            manquantes.append(im["fichier"])
        for b in im["boites"]:
            if b["ignore"]:
                continue
            n_visages += 1
            if len(b["points"]) != 68:
                mauvais_nb += 1
            elif b["noms"] != list(range(68)):
                mauvais_noms += 1
            tailles.append(b["width"])

    print(f"Images annotées        : {len(images)}")
    print(f"Visages (boîtes)       : {n_visages}")
    print(f"Images introuvables    : {len(manquantes)}" + (f"  ex. {manquantes[:3]}" if manquantes else ""))
    print(f"Visages sans 68 points : {mauvais_nb}")
    print(f"Numérotation anormale  : {mauvais_noms}")
    if tailles:
        t = np.array(tailles)
        print(f"Largeur des boîtes (px): min {t.min()}, médiane {int(np.median(t))}, max {t.max()}")
    print("Répartition par sous-dossier :")
    for nom, n in sorted(sous_dossiers.items()):
        print(f"    {nom:<10} {n}")
    return not manquantes and mauvais_nb == 0 and mauvais_noms == 0


def dessiner(image, boite, numeros=True):
    l, t, w, h = boite["left"], boite["top"], boite["width"], boite["height"]
    epais = max(1, w // 150)
    cv2.rectangle(image, (l, t), (l + w, t + h), (0, 200, 0), epais)
    for _, (indices, couleur) in REGIONS.items():
        for i in indices:
            if i >= len(boite["points"]):
                continue
            x, y = boite["points"][i]
            cv2.circle(image, (int(x), int(y)), max(2, w // 100), couleur, -1)
            if numeros:
                cv2.putText(image, str(i), (int(x) + 3, int(y) - 3), cv2.FONT_HERSHEY_SIMPLEX,
                            max(0.3, w / 700), couleur, 1, cv2.LINE_AA)
    return image


def apercus(images, dossier, sortie, n, graine=0):
    os.makedirs(sortie, exist_ok=True)
    images = list(images)
    random.Random(graine).shuffle(images)   # graine fixe : mêmes aperçus à chaque exécution
    faits = 0
    for im in images:
        if faits >= n:
            break
        chemin = os.path.join(dossier, im["fichier"])
        if not os.path.isfile(chemin):
            continue
        image = cv2.imread(chemin)
        if image is None or not im["boites"]:
            continue
        for b in im["boites"]:
            if not b["ignore"]:
                dessiner(image, b)
        # Recadrage autour du premier visage pour que les numéros soient lisibles
        b = im["boites"][0]
        m = b["width"] // 2
        y0, y1 = max(0, b["top"] - m), min(image.shape[0], b["top"] + b["height"] + m)
        x0, x1 = max(0, b["left"] - m), min(image.shape[1], b["left"] + b["width"] + m)
        crop = image[y0:y1, x0:x1]
        if crop.shape[1] < 500:  # agrandir les petits visages
            f = 500 / crop.shape[1]
            crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
        nom = im["fichier"].replace("/", "_").replace("\\", "_")
        cv2.imwrite(os.path.join(sortie, f"apercu_{faits:02d}_{os.path.splitext(nom)[0]}.jpg"), crop)
        faits += 1
    print(f"\n{faits} aperçu(s) enregistré(s) dans {os.path.abspath(sortie)}")


def main():
    ap = argparse.ArgumentParser(description="Exploration du jeu 300-W au format dlib")
    ap.add_argument("dossier", help="dossier ibug_300W_large_face_landmark_dataset")
    ap.add_argument("--n", type=int, default=8, help="nombre d'aperçus à enregistrer")
    ap.add_argument("--sortie", default="apercus", help="dossier de sortie des aperçus")
    args = ap.parse_args()

    ok = True
    donnees = {}
    for split in ["train", "test"]:
        chemin = os.path.join(args.dossier, f"labels_ibug_300W_{split}.xml")
        if not os.path.isfile(chemin):
            print(f"[ÉCHEC] fichier introuvable : {chemin}")
            ok = False
            continue
        donnees[split] = lire_xml(chemin)
        ok &= verifier(donnees[split], args.dossier, split.upper())

    if "train" in donnees:
        apercus(donnees["train"], args.dossier, args.sortie, args.n)

    print("\nLégende des couleurs : blanc = mâchoire (0-16), bleu = sourcils (17-26), "
          "jaune = nez (27-35), vert = yeux (36-47), rouge = bouche (48-67)")
    print("\n" + ("Données valides : prêt pour l'étape 2 (entraînement)." if ok
                  else "Des problèmes ont été trouvés : voir ci-dessus."))


if __name__ == "__main__":
    main()
