"""
Test sur des photos de la chaîne complète du projet de détection de fatigue :

    ① MTCNN de l'équipe  →  ② 68 points (dlib / Kazemi)  →  ③ mesures (MAR + pose de la tête)
                                                         →  ④ fatigue : tête penchée vers le bas ? bâillement ?

Pour chaque photo : rapport par étape ([OK], [AVERT] à regarder, [ÉCHEC]) et image annotée.
À la fin : tableau récapitulatif de toutes les photos.

Utilisation :
    python main.py                       (teste toutes les photos du dossier PICTURES/)
    python main.py PICTURES/visage.jpg   (une seule photo)
    python main.py --marge 0.1 --seuil 0.95
    python main.py --seuil-tete 20 --seuil-baillement 0.6
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Dossier qui contient ce fichier (projet/) : tous les chemins partent de là,
# donc le bouton Run de PyCharm marche quel que soit le dossier de travail.
DOSSIER_PROJET = Path(__file__).resolve().parent

# Le package « mtcnn » est rangé dans mtcnn-pytorch/ (un tiret ne peut pas s'importer)
if (DOSSIER_PROJET / "mtcnn-pytorch").is_dir():
    sys.path.insert(0, str(DOSSIER_PROJET / "mtcnn-pytorch"))
sys.path.insert(0, str(DOSSIER_PROJET))

from controller.MouthAnalyzer import MouthAnalyzer
from controller.HeadPoseEstimator import HeadPoseEstimator
from controller.HeadDownDetector import HeadDownDetector
from controller.YawnDetector import YawnDetector

# ---------------------------------------------------------------------------
# À adapter à ton projet
# ---------------------------------------------------------------------------
DOSSIER_PHOTOS = DOSSIER_PROJET / "PICTURES"                 # photos à tester
DOSSIER_SORTIE = DOSSIER_PROJET / "resultats_photos"         # images annotées
MODULE_BIND = "bindModel"                                    # fichier bindModel.py
MODELE_DLIB = DOSSIER_PROJET / "landmarks_modele" / "complet_defaut.dat"   # vérifier le nom du .dat
CHEMINS_MTCNN = {
    "name": "exp_02_lr_ajuste",
    "pnet": str(DOSSIER_PROJET / "mtcnn_modele" / "pnet_epoch_12.pt"),
    "rnet": str(DOSSIER_PROJET / "mtcnn_modele" / "rnet_epoch_12.pt"),
    "onet": str(DOSSIER_PROJET / "mtcnn_modele" / "onet_epoch_14.pt"),
}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEUIL_TETE_BAISSEE = 15.0     # ° de pitch au-dessus de la position neutre → tête penchée vers le bas
SEUIL_BAILLEMENT = 0.45       # MAR des lèvres intérieures au-dessus duquel la bouche est grande ouverte
                              # (vraies photos : bouche fermée ≤ 0,10 ; bâillements 0,47 à 1,62)

# Indices 0-based (convention dlib et landmarks.py) des points utilisés par les mesures.
# MouthAnalyzer et HeadPoseEstimator travaillent en 1-based : on vérifie que les deux concordent.
MAR_0 = {"verticales": [(50, 58), (51, 57), (52, 56)], "horizontale": (48, 54)}
POSE_0 = [30, 8, 36, 45, 48, 54]      # bout du nez, menton, coin œil g, coin œil d, bouche g, bouche d


# ---------------------------------------------------------------------------
# Rapport : OK / AVERT / ÉCHEC
# ---------------------------------------------------------------------------
class Rapport:
    def __init__(self):
        self.compte = {"OK": 0, "AVERT": 0, "ÉCHEC": 0}

    def check(self, ok, nom, detail="", avert_seulement=False):
        statut = "OK" if ok else ("AVERT" if avert_seulement else "ÉCHEC")
        self.compte[statut] += 1
        print(f"   [{statut:^5}] {nom}" + (f"  — {detail}" if detail else ""))
        return ok


def titre(texte, car="-"):
    print("\n" + car * 72 + f"\n{texte}\n" + car * 72)


# ---------------------------------------------------------------------------
# Étape ① : MTCNN seul (appelé directement, pour isoler une panne éventuelle)
# ---------------------------------------------------------------------------
def tester_etape1(modele, img_bgr, rapport, seuil):
    t0 = time.perf_counter()
    bboxs, _ = modele.mtcnn.detect_face(np.ascontiguousarray(img_bgr))   # MTCNN de l'équipe : entrée BGR
    ms = (time.perf_counter() - t0) * 1000

    n = 0 if bboxs is None else len(bboxs)
    rapport.check(n > 0, "MTCNN trouve au moins un visage",
                  f"{n} boîte(s) en {ms:.1f} ms" + ("" if n else " (normal si la photo n'a pas de visage)"),
                  avert_seulement=True)
    if n == 0:
        return np.empty((0, 5))

    b = np.asarray(bboxs, dtype=float)
    hauteur, largeur = img_bgr.shape[:2]
    rapport.check(b.ndim == 2 and b.shape[1] >= 5, "Format des boîtes [x1, y1, x2, y2, score]",
                  f"forme {b.shape}")
    rapport.check(bool(np.all((b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1]))),
                  "Boîtes de taille positive (x2 > x1, y2 > y1)")
    rapport.check(bool(np.all((b[:, 4] >= 0) & (b[:, 4] <= 1))), "Scores entre 0 et 1")
    dans_image = (b[:, 2] > 0) & (b[:, 3] > 0) & (b[:, 0] < largeur) & (b[:, 1] < hauteur)
    rapport.check(bool(np.all(dans_image)), "Boîtes qui touchent l'image")

    for i, (x1, y1, x2, y2, s) in enumerate(b[:, :5], 1):
        garde = "gardée" if s >= seuil else f"rejetée (score < {seuil})"
        deborde = " (dépasse de l'image)" if x1 < 0 or y1 < 0 or x2 > largeur or y2 > hauteur else ""
        print(f"      boîte {i} : ({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}), "
              f"{x2 - x1:.0f}×{y2 - y1:.0f} px, score {s:.3f} → {garde}{deborde}")
    return b[b[:, 4] >= seuil]


# ---------------------------------------------------------------------------
# Étape ① → ② : la boîte donnée à dlib est-elle bien celle du MTCNN (+ marge) ?
# ---------------------------------------------------------------------------
def verifier_boite_dlib(det, boites_mtcnn, marge, rapport):
    if len(boites_mtcnn) == 0:
        return
    i = int(np.argmin(np.abs(boites_mtcnn[:, 4] - det["confiance"])))    # même visage = même score
    x1, y1, x2, y2 = boites_mtcnn[i, :4]
    attendu_w, attendu_h = (x2 - x1) * (1 + 2 * marge), (y2 - y1) * (1 + 2 * marge)
    l, t, r, b = det["boite"]
    ok = abs((r - l) - attendu_w) <= 3 + 0.02 * attendu_w and abs((b - t) - attendu_h) <= 3 + 0.02 * attendu_h
    rapport.check(ok, "Boîte donnée à dlib = boîte MTCNN (+ marge), non coupée",
                  f"dlib {r - l:.0f}×{b - t:.0f} px, attendu {attendu_w:.0f}×{attendu_h:.0f} px"
                  + ("" if ok else " → boîte coupée au bord de l'image : points décalés"),
                  avert_seulement=True)


# ---------------------------------------------------------------------------
# Étape ② : vérification des 68 points d'un visage
# ---------------------------------------------------------------------------
def verifier_points(det, rapport):
    pts = np.asarray(det["points"], dtype=float)
    if not rapport.check(pts.shape == (68, 2), "68 points (x, y)", f"forme {pts.shape}"):
        return False
    if not rapport.check(bool(np.all(np.isfinite(pts))), "Coordonnées finies (pas de NaN / inf)"):
        return False

    l, t, r, b = det["boite"]
    w, h = r - l, b - t
    dedans = ((pts[:, 0] >= l - 0.25 * w) & (pts[:, 0] <= r + 0.25 * w) &
              (pts[:, 1] >= t - 0.25 * h) & (pts[:, 1] <= b + 0.25 * h))
    rapport.check(dedans.mean() >= 0.95, "Points dans la boîte (tolérance 25 %)",
                  f"{dedans.mean() * 100:.0f} % des points")

    # Ordre anatomique (valable pour une tête à peu près droite, |roll| < ~45°)
    oeil_g, oeil_d = pts[36:42].mean(0), pts[42:48].mean(0)
    nez, bouche, menton = pts[30], pts[48:60].mean(0), pts[8]
    vertical = max(oeil_g[1], oeil_d[1]) < nez[1] < bouche[1] < menton[1]
    rapport.check(vertical, "Ordre vertical : yeux < nez < bouche < menton",
                  f"y = {max(oeil_g[1], oeil_d[1]):.0f} / {nez[1]:.0f} / {bouche[1]:.0f} / {menton[1]:.0f}",
                  avert_seulement=True)
    horizontal = oeil_g[0] < nez[0] < oeil_d[0] and pts[48, 0] < pts[54, 0]
    rapport.check(horizontal, "Ordre horizontal : œil g < nez < œil d, coin bouche g < d",
                  avert_seulement=True)
    ratio = np.linalg.norm(oeil_d - oeil_g) / max(w, 1)
    rapport.check(0.2 < ratio < 0.7, "Écart entre les yeux cohérent avec la boîte",
                  f"{ratio:.2f} × largeur de boîte", avert_seulement=True)
    return True


# ---------------------------------------------------------------------------
# Étape ③ : mesures (MAR + pose) à partir des 68 points
# ---------------------------------------------------------------------------
def mar_reference(pts):
    """Même formule que MouthAnalyzer, mais écrite avec les indices 0-based de dlib."""
    v = sum(np.linalg.norm(pts[a] - pts[b]) for a, b in MAR_0["verticales"])
    hz = np.linalg.norm(pts[MAR_0["horizontale"][0]] - pts[MAR_0["horizontale"][1]])
    return v / (2.0 * hz) if hz > 1e-6 else 0.0


def tester_etape3(pts, img_shape, rapport, tete_basse, baillement):
    pts = np.asarray(pts, dtype=float)
    bouche, tete = MouthAnalyzer(), HeadPoseEstimator()     # neufs pour chaque visage (pas d'état partagé)

    t0 = time.perf_counter()
    mar = bouche.compute(pts)
    pose = tete.estimate(pts, img_shape)
    ms = (time.perf_counter() - t0) * 1000

    # Un grand bâillement donne un MAR extérieur jusqu'à environ 2,2 (mesuré sur de vraies photos)
    rapport.check(np.isfinite(mar) and 0.0 <= mar <= 3.0, "MAR dans une plage plausible [0 ; 3]",
                  f"MAR = {mar:.3f} (calculé en {ms:.2f} ms avec la pose)")
    rapport.check(abs(mar - mar_reference(pts)) < 1e-9,
                  "Indices 1-based de MouthAnalyzer = indices 0-based de dlib (bouche)")

    etats = {"tete": tete_basse.detect(pose), "bouche": baillement.detect(pts)}

    # Bouche grande ouverte : le menton (point 9) descend et fausse le pitch de HeadPoseEstimator.
    # On ne décide donc pas « tête baissée » pendant un bâillement (non évaluable).
    if etats["bouche"]["baille"] and etats["tete"]["baissee"]:
        etats["tete"]["baissee"] = None
        etats["tete"]["raison"] = "bâillement"

    if not rapport.check(pose is not None, "solvePnP a convergé"):
        afficher_fatigue(etats, tete_basse, baillement)
        return mar, None, etats
    tz = float(pose["tvec"].ravel()[2])
    rapport.check(np.allclose(pose["image_points"], pts[POSE_0]),
                  "Points de pose = nez 30, menton 8, yeux 36/45, bouche 48/54 (0-based)")
    rapport.check(tz > 0, "Visage devant la caméra (tz > 0)", f"tz = {tz:.0f}")
    rapport.check(abs(pose["pitch"]) < 90 and abs(pose["yaw"]) < 90, "Angles plausibles (|pitch|, |yaw| < 90°)",
                  f"pitch {pose['pitch']:+.1f}°, yaw {pose['yaw']:+.1f}°, roll {pose['roll']:+.1f}°")

    proj, _ = cv2.projectPoints(HeadPoseEstimator.MODEL_POINTS, pose["rvec"], pose["tvec"],
                                pose["K"], tete.dist_coeffs)
    err = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - pose["image_points"], axis=1)))
    ecart_yeux = float(np.linalg.norm(pts[45] - pts[36]))
    rapport.check(err < 0.15 * ecart_yeux, "Erreur de reprojection du modèle 3D",
                  f"{err:.1f} px ({err / max(ecart_yeux, 1e-6) * 100:.0f} % de l'écart des yeux)",
                  avert_seulement=True)
    afficher_fatigue(etats, tete_basse, baillement)
    return mar, pose, etats


# ---------------------------------------------------------------------------
# Étape ④ : signes de fatigue (tête penchée vers le bas, bâillement)
# ---------------------------------------------------------------------------
def oui_non(valeur):
    return "—" if valeur is None else ("OUI" if valeur else "non")


def afficher_fatigue(etats, tete_basse, baillement):
    t, b = etats["tete"], etats["bouche"]
    print("  Étape ④ — fatigue")
    if t["baissee"] is None and t.get("raison") == "bâillement":
        print(f"   [RÉSULTAT] Tête penchée vers le bas : non évaluable — pitch {t['pitch_rel']:+.1f}° "
              f"faussé par la bouche ouverte (bâillement)")
    elif t["baissee"] is None:
        print("   [RÉSULTAT] Tête penchée vers le bas : inconnu (pas de pose)")
    else:
        print(f"   [RÉSULTAT] Tête penchée vers le bas : {oui_non(t['baissee']):<3}  — "
              f"pitch {t['pitch_rel']:+.1f}° (seuil {tete_basse.seuil:+.0f}°)")
    print(f"   [RÉSULTAT] Bâillement               : {oui_non(b['baille']):<3}  — "
          f"MAR lèvres intérieures {b['mar']:.3f} (seuil {baillement.seuil:.2f})")


# ---------------------------------------------------------------------------
# Dessin (OpenCV, image BGR)
# ---------------------------------------------------------------------------
def annoter(img_bgr, num, det, mar, pose, etats=None):
    l, t, r, b = [int(v) for v in det["boite"]]
    cv2.rectangle(img_bgr, (l, t), (r, b), (0, 255, 0), 2)
    rayon = max(1, (r - l) // 120)
    for i, (x, y) in enumerate(np.asarray(det["points"], dtype=float)):
        couleur = (0, 0, 255) if i >= 48 else (0, 255, 0) if 36 <= i < 48 else (255, 255, 255)
        cv2.circle(img_bgr, (int(round(x)), int(round(y))), rayon, couleur, -1)

    texte = f"#{num} conf {det['confiance']:.2f} MAR {mar:.2f}"
    if pose is not None:
        bout, _ = cv2.projectPoints(np.array([[0.0, 0.0, -500.0]]), pose["rvec"], pose["tvec"],
                                    pose["K"], np.zeros((4, 1)))
        p1 = tuple(int(v) for v in pose["image_points"][0])
        p2 = tuple(int(v) for v in bout.reshape(2))
        cv2.line(img_bgr, p1, p2, (255, 0, 0), 2)
        texte += f" P{pose['pitch']:+.0f} Y{pose['yaw']:+.0f} R{pose['roll']:+.0f}"
    cv2.putText(img_bgr, texte, (max(0, l), max(15, t - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 255, 255), 1, cv2.LINE_AA)

    # Signes de fatigue en rouge sous la boîte
    if etats:
        alertes = []
        if etats["tete"]["baissee"]:
            alertes.append("TETE BAISSEE")
        if etats["bouche"]["baille"]:
            alertes.append("BAILLEMENT")
        taille = max(0.6, (r - l) / 300)
        for k, a in enumerate(alertes):
            y = min(img_bgr.shape[0] - 10, b + int(30 * taille) * (k + 1))
            cv2.putText(img_bgr, a, (max(0, l), y), cv2.FONT_HERSHEY_SIMPLEX, taille,
                        (0, 0, 255), max(2, int(2 * taille)), cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Une photo
# ---------------------------------------------------------------------------
def tester_photo(chemin, modele, args, dossier_sortie, tete_basse, baillement):
    titre(f"PHOTO : {chemin}", "=")
    rapport = Rapport()
    ligne = {"photo": chemin.name, "visages": 0, "mesures": [], "rapport": rapport}

    img_bgr = cv2.imread(str(chemin))
    if not rapport.check(img_bgr is not None, "Photo lisible par OpenCV"):
        return ligne
    print(f"   taille : {img_bgr.shape[1]}×{img_bgr.shape[0]}")

    print("\n Étape ① — MTCNN seul")
    boites_mtcnn = tester_etape1(modele, img_bgr, rapport, args.seuil)

    print("\n Étapes ① → ② — bindModel.detecter (MTCNN + 68 points)")
    t0 = time.perf_counter()
    detections = modele.detecter(str(chemin))
    ms = (time.perf_counter() - t0) * 1000
    rapport.check(len(detections) == len(boites_mtcnn), "detecter() garde les mêmes visages que l'étape ①",
                  f"{len(detections)} visage(s) en {ms:.1f} ms (MTCNN + 68 points)")
    ligne["visages"] = len(detections)

    sortie = img_bgr.copy()
    for i, det in enumerate(detections, 1):
        print(f"\n Visage {i} — confiance {det['confiance']:.3f}, "
              f"boîte {tuple(int(v) for v in det['boite'])}")
        print("  Étape ② — 68 points")
        verifier_boite_dlib(det, boites_mtcnn, args.marge, rapport)
        if not verifier_points(det, rapport):
            continue
        print("  Étape ③ — mesures")
        mar, pose, etats = tester_etape3(det["points"], img_bgr.shape, rapport, tete_basse, baillement)
        ligne["mesures"].append((mar, pose, etats))
        annoter(sortie, i, det, mar, pose, etats)

    chemin_sortie = dossier_sortie / f"{chemin.stem}_pipeline.jpg"
    cv2.imwrite(str(chemin_sortie), sortie)
    print(f"\n   Image annotée : {chemin_sortie}")
    return ligne


def lister_photos(entrees):
    photos = []
    for e in map(Path, entrees):
        if not e.exists() and (DOSSIER_PROJET / e).exists():
            e = DOSSIER_PROJET / e                               # chemin relatif au projet
        if e.is_dir():
            photos += sorted(p for p in e.iterdir() if p.suffix.lower() in EXTENSIONS)
        elif e.is_file():
            photos.append(e)
        else:
            print(f"[AVERT] introuvable, ignoré : {e}")
    return photos


def tableau_recap(lignes, nom_bind):
    titre(f"RÉCAPITULATIF ({nom_bind}, {len(lignes)} photo(s))", "=")
    print(f"{'Photo':<26} {'Visages':>7}  {'MAR':>6}  {'Pitch':>6} {'Yaw':>6} {'Roll':>6}   "
          f"{'Tête basse':>10} {'Bâille':>6}   {'OK':>3} {'AVERT':>5} {'ÉCHEC':>5}")
    print("-" * 105)
    total = {"OK": 0, "AVERT": 0, "ÉCHEC": 0}
    for lg in lignes:
        c = lg["rapport"].compte
        for k in total:
            total[k] += c[k]
        mesures = lg["mesures"] or [(None, None, None)]
        for j, (mar, pose, etats) in enumerate(mesures):
            nom = lg["photo"][:26] if j == 0 else ""
            nb = str(lg["visages"]) if j == 0 else ""
            s_mar = f"{mar:6.3f}" if mar is not None else f"{'—':>6}"
            s_pose = (f"{pose['pitch']:+6.1f} {pose['yaw']:+6.1f} {pose['roll']:+6.1f}"
                      if pose is not None else f"{'—':>6} {'—':>6} {'—':>6}")
            s_cpt = f"{c['OK']:>3} {c['AVERT']:>5} {c['ÉCHEC']:>5}" if j == 0 else ""
            s_fat = (f"{oui_non(etats['tete']['baissee']):>10} {oui_non(etats['bouche']['baille']):>6}"
                     if etats else f"{'—':>10} {'—':>6}")
            print(f"{nom:<26} {nb:>7}  {s_mar}  {s_pose}   {s_fat}   {s_cpt}")
    print("-" * 105)
    print(f"TOTAL : {total['OK']} OK, {total['AVERT']} avertissement(s), {total['ÉCHEC']} échec(s)")
    return total["ÉCHEC"] == 0


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Test sur photos : MTCNN → 68 points → mesures")
    ap.add_argument("photos", nargs="*", default=[str(DOSSIER_PHOTOS)],
                    help="photos et/ou dossiers de photos (par défaut : PICTURES/)")
    ap.add_argument("--bind", default=MODULE_BIND, help="module qui contient bindModel")
    ap.add_argument("--modele", default=str(MODELE_DLIB), help="fichier .dat de dlib")
    ap.add_argument("--seuil", type=float, default=0.90, help="confiance minimale du MTCNN")
    ap.add_argument("--marge", type=float, default=0.0, help="agrandissement de la boîte MTCNN")
    ap.add_argument("--min-face", type=int, default=80, help="min_face_size du MTCNN (px)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--sortie", default=str(DOSSIER_SORTIE), help="dossier des images annotées")
    ap.add_argument("--seuil-tete", type=float, default=SEUIL_TETE_BAISSEE,
                    help="pitch (°) au-dessus duquel la tête est penchée vers le bas")
    ap.add_argument("--neutre-tete", type=float, default=0.0,
                    help="pitch (°) de la personne quand elle se tient droite")
    ap.add_argument("--seuil-baillement", type=float, default=SEUIL_BAILLEMENT,
                    help="MAR (lèvres intérieures) au-dessus duquel la personne bâille")
    args = ap.parse_args()

    photos = lister_photos(args.photos)
    if not photos:
        print(f"[ÉCHEC] aucune photo à tester dans {', '.join(args.photos)}")
        print(f"        Crée le dossier {DOSSIER_PHOTOS} et mets-y des images "
              f"({', '.join(sorted(EXTENSIONS))}).")
        return 1

    bindModel = __import__(args.bind).bindModel
    titre(f"Chargement ({args.bind}.bindModel, MTCNN {CHEMINS_MTCNN['name']}, dlib {args.modele})", "=")
    t0 = time.perf_counter()
    modele = bindModel(args.modele, CHEMINS_MTCNN, seuil_confiance=args.seuil, marge=args.marge,
                       min_face_size=args.min_face, device=args.device)
    print(f"Modèles chargés en {(time.perf_counter() - t0) * 1000:.0f} ms — {len(photos)} photo(s) à tester")

    dossier_sortie = Path(args.sortie)
    dossier_sortie.mkdir(parents=True, exist_ok=True)
    tete_basse = HeadDownDetector(seuil=args.seuil_tete, neutre=args.neutre_tete)
    baillement = YawnDetector(seuil=args.seuil_baillement)
    lignes = [tester_photo(p, modele, args, dossier_sortie, tete_basse, baillement) for p in photos]
    return 0 if tableau_recap(lignes, args.bind) else 1


if __name__ == "__main__":
    sys.exit(main())