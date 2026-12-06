
import argparse
import csv
import glob
import os
import random
import time

import cv2
import dlib
import numpy as np

from entrainer import exporter_pour_excel, lire_xml, reduire

# Régions du schéma à 68 points (indices à partir de 0, comme dlib)
REGIONS = {
    "machoire":         list(range(0, 17)),
    "sourcils":         list(range(17, 27)),
    "nez":              list(range(27, 36)),
    "yeux":             list(range(36, 48)),
    "levres_ext":       list(range(48, 60)),
    "levres_int":       list(range(60, 68)),
    # Points utilisés par l'équipe (formules de Xavier.docx, converties en indices 0) :
    # MAR : p49, p51, p52, p53, p55, p57, p58, p59  →  48, 50, 51, 52, 54, 56, 57, 58
    "points_MAR":       [48, 50, 51, 52, 54, 56, 57, 58],
    # Pose : nez p31, menton p9, coins des yeux p37 et p46, coins de la bouche p49 et p55
    "points_pose":      [30, 8, 36, 45, 48, 54],
}
OEIL_G, OEIL_D = 36, 45


def predire(predictor, visages):
    """Retourne (points prédits (N, 68, 2), temps médian en ms)."""
    preds, temps = [], []
    image_courante, fichier_courant = None, None
    for v in visages:
        if v["fichier"] != fichier_courant:
            image_courante = cv2.imread(v["fichier"], cv2.IMREAD_GRAYSCALE)
            fichier_courant = v["fichier"]
        l, t, w, h = v["boite"]
        t0 = time.perf_counter()
        shape = predictor(image_courante, dlib.rectangle(l, t, l + w - 1, t + h - 1))
        temps.append((time.perf_counter() - t0) * 1000)
        preds.append([[p.x, p.y] for p in shape.parts()])
    return np.array(preds, dtype=float), float(np.median(temps))


def erreurs_normalisees(preds, visages):
    """Erreur de chaque point de chaque visage, en % de la distance entre les coins
    extérieurs des yeux. Retourne un tableau (N visages, 68 points)."""
    vrais = np.array([v["points"] for v in visages], dtype=float)
    dist = np.linalg.norm(preds - vrais, axis=2)                        # (N, 68)
    yeux = np.linalg.norm(vrais[:, OEIL_G] - vrais[:, OEIL_D], axis=1)  # (N,)
    return 100 * dist / yeux[:, None]


def panneau(image_gris, visage, pred, titre, largeur=320):
    """Image recadrée sur le visage : vrais points en vert, prédits en rouge."""
    l, t, w, h = visage["boite"]
    m = int(0.25 * w)
    y0, y1 = max(0, t - m), min(image_gris.shape[0], t + h + m)
    x0, x1 = max(0, l - m), min(image_gris.shape[1], l + w + m)
    crop = cv2.cvtColor(image_gris[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
    f = largeur / crop.shape[1]
    crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    r = max(2, largeur // 110)
    for (x, y) in visage["points"]:
        cv2.circle(crop, (int((x - x0) * f), int((y - y0) * f)), r, (0, 200, 0), -1)
    for (x, y) in pred:
        cv2.circle(crop, (int((x - x0) * f), int((y - y0) * f)), r - 1, (0, 0, 255), -1)
    bandeau = np.full((28, crop.shape[1], 3), 255, np.uint8)
    cv2.putText(bandeau, titre, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bandeau, crop])


def assembler(panneaux):
    """Met les panneaux côte à côte (même hauteur)."""
    h = max(p.shape[0] for p in panneaux)
    ajustes = [np.vstack([p, np.full((h - p.shape[0], p.shape[1], 3), 255, np.uint8)]) for p in panneaux]
    separateur = np.full((h, 6, 3), 255, np.uint8)
    lignes = []
    for p in ajustes:
        lignes += [p, separateur]
    return np.hstack(lignes[:-1])


def main():
    ap = argparse.ArgumentParser(description="Comparaison des modèles de 68 points")
    ap.add_argument("dossier", help="dossier ibug_300W_large_face_landmark_dataset")
    ap.add_argument("--modeles", nargs="*", default=None,
                    help="noms des modèles à comparer (défaut : tous les fichiers de modeles/)")
    ap.add_argument("--principal", default="complet_defaut",
                    help="modèle dont on dessine les pires cas")
    ap.add_argument("--largeur-visage", type=int, default=300,
                    help="même valeur qu'à l'entraînement (défaut 300)")
    ap.add_argument("--n-images", type=int, default=6, help="nombre de visages de test dessinés")
    ap.add_argument("--pires", type=int, default=4, help="nombre de pires cas dessinés")
    ap.add_argument("--sortie", default="comparaison", help="dossier des résultats")
    args = ap.parse_args()

    # --- Modèles à comparer ----------------------------------------------------
    if args.modeles:
        noms = args.modeles
    else:
        noms = sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob("modeles/*.dat"))
        noms = [n for n in noms if not n.startswith("essai")]   # on écarte les essais rapides
    manquants = [n for n in noms if not os.path.isfile(os.path.join("modeles", f"{n}.dat"))]
    if manquants or not noms:
        print(f"[ÉCHEC] modèle(s) introuvable(s) : {manquants or 'aucun modèle dans modeles/'}")
        return 1
    print(f"Modèles comparés : {', '.join(noms)}")

    # --- Données de test (mêmes images réduites qu'à l'entraînement) ------------
    test = lire_xml(os.path.join(args.dossier, "labels_ibug_300W_test.xml"))
    if args.largeur_visage:
        test = reduire(test, os.path.join("travail", f"cache_{args.largeur_visage}px"), args.largeur_visage)
    print(f"Visages de test : {len(test)}\n")
    os.makedirs(args.sortie, exist_ok=True)

    # --- 1-2. Erreurs par région -----------------------------------------------
    resultats, predictions, erreurs = [], {}, {}
    for nom in noms:
        print(f"Évaluation de {nom}…")
        predictor = dlib.shape_predictor(os.path.join("modeles", f"{nom}.dat"))
        preds, ms = predire(predictor, test)
        err = erreurs_normalisees(preds, test)            # (N, 68) en %
        predictions[nom], erreurs[nom] = preds, err
        ligne = {"modele": nom, "nme_global": round(float(err.mean()), 2)}
        for region, idx in REGIONS.items():
            ligne[region] = round(float(err[:, idx].mean()), 2)
        ligne["ms_par_visage"] = round(ms, 3)
        resultats.append(ligne)

    cols = ["nme_global"] + list(REGIONS)
    print("\nNME par région (% de la distance entre les coins extérieurs des yeux) :\n")
    print(f"{'modèle':<18}" + "".join(f"{c:>12}" for c in cols))
    for r in sorted(resultats, key=lambda r: r["nme_global"]):
        print(f"{r['modele']:<18}" + "".join(f"{r[c]:>12.2f}" for c in cols))

    chemin_csv = os.path.join(args.sortie, "erreurs_par_region.csv")
    with open(chemin_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(resultats[0]))
        w.writeheader()
        w.writerows(resultats)
    print(f"\nRésultats enregistrés : {chemin_csv}")
    exporter_pour_excel(chemin_csv, os.path.join(args.sortie, "erreurs_par_region_excel.csv"))

    # --- 4. Images de comparaison ------------------------------------------------
    indices = random.Random(0).sample(range(len(test)), min(args.n_images, len(test)))
    for k, i in enumerate(indices):
        image = cv2.imread(test[i]["fichier"], cv2.IMREAD_GRAYSCALE)
        panneaux = [panneau(image, test[i], predictions[n][i], f"{n}  NME {erreurs[n][i].mean():.1f}%")
                    for n in noms]
        cv2.imwrite(os.path.join(args.sortie, f"visage_{k + 1:02d}.jpg"), assembler(panneaux))
    print(f"{len(indices)} image(s) de comparaison enregistrée(s) dans {args.sortie}"
          f"  (vert = vrais points, rouge = points prédits)")

    # --- 5. Pires cas du modèle principal ----------------------------------------
    if args.principal in erreurs and args.pires:
        nme_par_visage = erreurs[args.principal].mean(axis=1)
        pires = np.argsort(nme_par_visage)[::-1][:args.pires]
        panneaux = []
        for i in pires:
            image = cv2.imread(test[i]["fichier"], cv2.IMREAD_GRAYSCALE)
            panneaux.append(panneau(image, test[i], predictions[args.principal][i],
                                    f"NME {nme_par_visage[i]:.1f}%"))
        cv2.imwrite(os.path.join(args.sortie, f"pires_cas_{args.principal}.jpg"), assembler(panneaux))
        part = 100 * np.mean(nme_par_visage > 2 * np.median(nme_par_visage))
        print(f"Pires cas de {args.principal} enregistrés (NME de {nme_par_visage[pires[-1]]:.1f} % "
              f"à {nme_par_visage[pires[0]]:.1f} %) ; NME médiane par visage : "
              f"{np.median(nme_par_visage):.2f} % ; {part:.1f} % des visages dépassent le double de la médiane.")
    elif args.principal not in erreurs:
        print(f"(Pires cas non dessinés : {args.principal} ne fait pas partie des modèles comparés.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
