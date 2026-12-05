
import argparse
import csv
import os
import random
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime

import cv2
import dlib
import numpy as np

# ------------------------------------------------------------------------------
# Préréglages des hyperparamètres
#   « defaut »  : valeurs par défaut de dlib (affichées par
#                 dlib.shape_predictor_training_options())
#   « leger », « standard », « precis » : les trois réglages notés dans le
#                 document de recherche de l'équipe (Xavier.docx)
# ------------------------------------------------------------------------------
CONFIGS = {
    "defaut":   dict(cascade_depth=10, tree_depth=4, num_trees_per_cascade_level=500, nu=0.1),
    "leger":    dict(cascade_depth=8,  tree_depth=3, num_trees_per_cascade_level=300, nu=0.1),
    "standard": dict(cascade_depth=10, tree_depth=4, num_trees_per_cascade_level=500, nu=0.1),
    "precis":   dict(cascade_depth=15, tree_depth=5, num_trees_per_cascade_level=500, nu=0.05),
}

# Coins extérieurs des yeux (indices à partir de 0) : on divise l'erreur par la
# distance entre ces deux points pour obtenir l'erreur normalisée (NME), comme
# dans le protocole d'évaluation de 300-W.
OEIL_GAUCHE_EXT, OEIL_DROIT_EXT = 36, 45


# ------------------------------------------------------------------------------
# 1. Lecture et écriture des fichiers XML au format dlib
# ------------------------------------------------------------------------------
def lire_xml(chemin_xml):
    """Retourne une liste de visages : dict(fichier absolu, boite (l, t, w, h), points (68, 2))."""
    dossier = os.path.dirname(os.path.abspath(chemin_xml))
    visages = []
    for img in ET.parse(chemin_xml).getroot().iter("image"):
        fichier = os.path.join(dossier, img.get("file"))
        for box in img.findall("box"):
            if box.get("ignore", "0") == "1":
                continue
            parts = sorted(box.findall("part"), key=lambda p: int(p.get("name")))
            visages.append({
                "fichier": fichier,
                "boite": tuple(int(box.get(k)) for k in ("left", "top", "width", "height")),
                "points": np.array([[float(p.get("x")), float(p.get("y"))] for p in parts]),
            })
    return visages


def ecrire_xml(visages, chemin_xml):
    """Écrit les visages au format XML de dlib (chemins d'images absolus)."""
    racine = ET.Element("dataset")
    images = ET.SubElement(racine, "images")
    for v in visages:
        img = ET.SubElement(images, "image", file=os.path.abspath(v["fichier"]))
        l, t, w, h = v["boite"]
        box = ET.SubElement(img, "box", left=str(l), top=str(t), width=str(w), height=str(h))
        for i, (x, y) in enumerate(v["points"]):
            ET.SubElement(box, "part", name=f"{i:02d}", x=str(int(round(x))), y=str(int(round(y))))
    ET.ElementTree(racine).write(chemin_xml, encoding="utf-8", xml_declaration=True)


# ------------------------------------------------------------------------------
# 2. Réduction des images (pour la mémoire)
# ------------------------------------------------------------------------------
def reduire(visages, dossier_cache, largeur_visage):
    """
    Pour chaque visage : recadre l'image autour de la boîte (marge = 50 % de la
    taille de la boîte), puis la réduit pour que la boîte fasse au plus
    `largeur_visage` pixels de large. Les points et la boîte sont transformés de
    la même façon. Les images déjà réduites sont réutilisées (cache).
    """
    os.makedirs(dossier_cache, exist_ok=True)
    resultat = []
    for i, v in enumerate(visages):
        l, t, w, h = v["boite"]
        # Nom de fichier unique et stable pour le cache
        base = os.path.splitext(os.path.basename(v["fichier"]))[0]
        parent = os.path.basename(os.path.dirname(v["fichier"]))
        nom = f"{parent}_{base}_{l}_{t}_{w}_{h}.png"
        chemin = os.path.join(dossier_cache, nom)

        marge_x, marge_y = w // 2, h // 2
        x0, y0 = max(0, l - marge_x), max(0, t - marge_y)
        echelle = min(1.0, largeur_visage / max(w, 1))   # on ne fait jamais d'agrandissement

        if not os.path.isfile(chemin):
            image = cv2.imread(v["fichier"], cv2.IMREAD_GRAYSCALE)
            if image is None:
                print(f"  [ATTENTION] image illisible ignorée : {v['fichier']}")
                continue
            x1, y1 = min(image.shape[1], l + w + marge_x), min(image.shape[0], t + h + marge_y)
            crop = image[y0:y1, x0:x1]
            if echelle < 1.0:
                crop = cv2.resize(crop, None, fx=echelle, fy=echelle, interpolation=cv2.INTER_AREA)
            cv2.imwrite(chemin, crop)

        resultat.append({
            "fichier": chemin,
            "boite": (int(round((l - x0) * echelle)), int(round((t - y0) * echelle)),
                      int(round(w * echelle)), int(round(h * echelle))),
            # dlib stocke les points en entiers : on arrondit pour évaluer sur les mêmes valeurs
            "points": np.round((v["points"] - [x0, y0]) * echelle),
        })
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(visages)} images préparées")
    return resultat


def memoire_estimee_mo(visages):
    """dlib charge les images en niveaux de gris : 1 octet par pixel."""
    total = 0
    for f in {v["fichier"] for v in visages}:
        image = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        if image is not None:
            total += image.size
    return total / 1e6


# ------------------------------------------------------------------------------
# 3. Évaluation
# ------------------------------------------------------------------------------
def evaluer(predictor, visages):
    """
    Retourne (erreur moyenne en pixels, NME en %, temps moyen de prédiction en ms).
    NME = distance moyenne entre points prédits et vrais points, divisée par la
    distance entre les coins extérieurs des yeux (points 36 et 45).
    """
    erreurs_px, nmes, temps = [], [], []
    cache_images = {}
    for v in visages:
        if v["fichier"] not in cache_images:
            cache_images = {v["fichier"]: cv2.imread(v["fichier"], cv2.IMREAD_GRAYSCALE)}
        image = cache_images[v["fichier"]]
        l, t, w, h = v["boite"]
        rect = dlib.rectangle(l, t, l + w - 1, t + h - 1)

        t0 = time.perf_counter()
        shape = predictor(image, rect)
        temps.append((time.perf_counter() - t0) * 1000)

        pred = np.array([[p.x, p.y] for p in shape.parts()], dtype=float)
        dist = np.linalg.norm(pred - v["points"], axis=1).mean()
        inter_oculaire = np.linalg.norm(v["points"][OEIL_GAUCHE_EXT] - v["points"][OEIL_DROIT_EXT])
        erreurs_px.append(dist)
        nmes.append(100 * dist / inter_oculaire)
    return float(np.mean(erreurs_px)), float(np.mean(nmes)), float(np.median(temps))


# ------------------------------------------------------------------------------
# Programme principal
# ------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Entraînement du modèle de 68 points (dlib)")
    ap.add_argument("dossier", nargs="?", help="dossier ibug_300W_large_face_landmark_dataset")
    ap.add_argument("--exporter-excel", action="store_true",
                    help="seulement recréer resultats_excel.csv à partir de resultats.csv, puis quitter")
    ap.add_argument("--nom", default=None, help="nom du modèle (fichier modeles/<nom>.dat)")
    ap.add_argument("--config", choices=CONFIGS, default="defaut", help="préréglage des hyperparamètres")
    ap.add_argument("--limite", type=int, default=0,
                    help="n'utiliser que N images d'entraînement (et N/3 de test) ; 0 = tout")
    ap.add_argument("--largeur-visage", type=int, default=300,
                    help="largeur max. des visages après réduction (0 = pas de réduction)")
    # Paramètres modifiables un par un (étape 3)
    ap.add_argument("--cascade", type=int, help="cascade_depth (nombre d'étapes de correction)")
    ap.add_argument("--profondeur", type=int, help="tree_depth (profondeur des arbres)")
    ap.add_argument("--arbres", type=int, help="num_trees_per_cascade_level (arbres par étape)")
    ap.add_argument("--nu", type=float, help="nu (taux d'apprentissage)")
    ap.add_argument("--oversampling", type=int, default=20,
                    help="oversampling_amount (formes de départ par image, défaut dlib = 20)")
    ap.add_argument("--threads", type=int, default=os.cpu_count(), help="nombre de cœurs utilisés")
    ap.add_argument("--graine", type=int, default=0, help="graine aléatoire (reproductibilité)")
    ap.add_argument("--evaluer-seulement", action="store_true",
                    help="ne pas entraîner : réévaluer le modèle existant modeles/<nom>.dat "
                         "(utiliser les mêmes --config et options qu'à l'entraînement)")
    ap.add_argument("--duree-min", type=float, default=None,
                    help="avec --evaluer-seulement : durée d'entraînement (min) à inscrire dans le CSV")
    args = ap.parse_args()
    if args.exporter_excel:
        return 0 if exporter_pour_excel() else 1
    if not args.dossier:
        ap.error("indique le dossier du jeu de données (ibug_300W_large_face_landmark_dataset)")
    if args.evaluer_seulement and not args.nom:
        ap.error("--evaluer-seulement demande --nom (le nom du modèle à réévaluer)")

    nom = args.nom or f"{args.config}_{datetime.now():%Y%m%d_%H%M}"
    os.makedirs("modeles", exist_ok=True)
    os.makedirs("travail", exist_ok=True)

    # --- 1. Données ------------------------------------------------------------
    print("=== 1. Lecture des données ===")
    train = lire_xml(os.path.join(args.dossier, "labels_ibug_300W_train.xml"))
    test = lire_xml(os.path.join(args.dossier, "labels_ibug_300W_test.xml"))
    if args.limite:
        rng = random.Random(args.graine)
        train = rng.sample(train, min(args.limite, len(train)))
        test = rng.sample(test, min(max(args.limite // 3, 1), len(test)))
    print(f"Entraînement : {len(train)} visages | Test : {len(test)} visages")

    if args.largeur_visage:
        print(f"\n=== Réduction des images (visages ≤ {args.largeur_visage} px de large) ===")
        cache = os.path.join("travail", f"cache_{args.largeur_visage}px")
        train = reduire(train, cache, args.largeur_visage)
        test = reduire(test, cache, args.largeur_visage)

    xml_train = os.path.join("travail", f"{nom}_train.xml")
    xml_test = os.path.join("travail", f"{nom}_test.xml")
    ecrire_xml(train, xml_train)
    ecrire_xml(test, xml_test)

    mem = memoire_estimee_mo(train)
    print(f"Mémoire estimée pour charger les images d'entraînement : {mem:,.0f} Mo")
    if mem > 4000:
        print("  [ATTENTION] Plus de 4 Go : réduis --largeur-visage ou utilise --limite si "
              "l'ordinateur manque de mémoire.")

    # --- 2. Paramètres ---------------------------------------------------------
    print("\n=== 2. Paramètres ===")
    p = dict(CONFIGS[args.config])
    for cle, val in [("cascade_depth", args.cascade), ("tree_depth", args.profondeur),
                     ("num_trees_per_cascade_level", args.arbres), ("nu", args.nu)]:
        if val is not None:
            p[cle] = val
    options = dlib.shape_predictor_training_options()
    for cle, val in p.items():
        setattr(options, cle, val)
    options.oversampling_amount = args.oversampling
    options.num_threads = args.threads
    options.random_seed = str(args.graine)
    options.be_verbose = True
    print(options)

    # --- 3. Entraînement -------------------------------------------------------
    print(f"\n=== 3. Entraînement ({len(train)} visages × {args.oversampling} "
          f"formes de départ = {len(train) * args.oversampling:,} exemples) ===")
    chemin_modele = os.path.join("modeles", f"{nom}.dat")
    if args.evaluer_seulement:
        if not os.path.isfile(chemin_modele):
            print(f"[ÉCHEC] modèle introuvable : {chemin_modele}")
            return 1
        print(f"Entraînement sauté (--evaluer-seulement) : on réutilise {chemin_modele}")
        duree = args.duree_min * 60 if args.duree_min is not None else None
    else:
        t0 = time.time()
        dlib.train_shape_predictor(xml_train, chemin_modele, options)
        duree = time.time() - t0
    taille_mo = os.path.getsize(chemin_modele) / 1e6
    texte_duree = f"{duree / 60:.1f} min" if duree is not None else "durée non mesurée"
    print(f"Modèle : {chemin_modele} ({taille_mo:.1f} Mo) — entraînement : {texte_duree}")

    # --- 4. Évaluation ---------------------------------------------------------
    print("\n=== 4. Évaluation ===")
    predictor = dlib.shape_predictor(chemin_modele)
    # Sur l'entraînement, on se limite à 500 visages pour aller vite
    echantillon = random.Random(args.graine).sample(train, min(500, len(train)))
    px_train, nme_train, _ = evaluer(predictor, echantillon)
    px_test, nme_test, ms = evaluer(predictor, test)
    print(f"{'':<14}{'Erreur (px)':>12}{'NME (%)':>10}")
    print(f"{'Entraînement':<14}{px_train:>12.2f}{nme_train:>10.2f}")
    print(f"{'Test':<14}{px_test:>12.2f}{nme_test:>10.2f}")
    print(f"Temps de prédiction médian : {ms:.2f} ms par visage")
    if nme_test > 1.5 * nme_train:
        print("  Écart important entre entraînement et test : possible surapprentissage.")

    # --- 5. Journal des résultats ---------------------------------------------
    ligne = {
        "date": f"{datetime.now():%Y-%m-%d %H:%M}", "nom": nom, "config": args.config,
        **p, "oversampling": args.oversampling, "largeur_visage": args.largeur_visage,
        "n_train": len(train), "n_test": len(test),
        "duree_min": round(duree / 60, 2) if duree is not None else "", "taille_mo": round(taille_mo, 2),
        "px_train": round(px_train, 2), "px_test": round(px_test, 2),
        "nme_train": round(nme_train, 2), "nme_test": round(nme_test, 2),
        "ms_par_visage": round(ms, 3),
    }
    ecrire_resultats(ligne, "resultats.csv", nom)


def exporter_pour_excel(source="resultats.csv", cible="resultats_excel.csv"):
    """
    Copie resultats.csv au format attendu par Excel en français : points-virgules
    entre les colonnes, virgules pour les décimales, encodage UTF-8 avec BOM.
    resultats.csv reste au format standard (virgules), lisible par Python.
    """
    if not os.path.isfile(source):
        print(f"[ÉCHEC] {source} introuvable")
        return False
    with open(source, newline="", encoding="utf-8") as f:
        lignes = list(csv.reader(f))

    def convertir(cellule):
        try:
            float(cellule)
            return cellule.replace(".", ",")   # nombre : 4.14 → 4,14
        except ValueError:
            return cellule                      # texte ou date : inchangé

    try:
        with open(cible, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(lignes[0])
            for ligne in lignes[1:]:
                w.writerow([convertir(c) for c in ligne])
    except PermissionError:
        print(f"[ATTENTION] {cible} est ouvert dans Excel : ferme-le pour le mettre à jour.")
        return False
    print(f"Version Excel mise à jour : {cible}")
    return True


def ecrire_resultats(ligne, chemin, nom):
    """Ajoute une ligne au CSV. Si le fichier est verrouillé (ouvert dans Excel sous
    Windows), on écrit dans un fichier de secours au lieu de planter."""
    try:
        nouveau = not os.path.isfile(chemin)
        with open(chemin, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ligne))
            if nouveau:
                w.writeheader()
            w.writerow(ligne)
        print(f"\nRésultats ajoutés à {chemin}")
        exporter_pour_excel(chemin)
    except PermissionError:
        secours = f"resultats_{nom}.csv"
        with open(secours, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ligne))
            w.writeheader()
            w.writerow(ligne)
        print(f"\n[ATTENTION] {chemin} est verrouillé (probablement ouvert dans Excel).")
        print(f"Les résultats ont été enregistrés dans {secours}. Ferme Excel, puis copie "
              f"cette ligne dans {chemin}.")


if __name__ == "__main__":
    sys.exit(main())
