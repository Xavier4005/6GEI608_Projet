
import os
import sys
import tempfile
import time

resultats = []


def etape(nom, ok, detail=""):
    resultats.append((nom, ok))
    print(f"[{'OK' if ok else 'ÉCHEC'}] {nom}" + (f" — {detail}" if detail else ""))


# 1. Version de Python ----------------------------------------------------------
v = sys.version_info
etape("Python 3.11 ou 3.12", (v.major, v.minor) in [(3, 11), (3, 12)],
      f"version détectée : {v.major}.{v.minor}.{v.micro}")

# 2. Imports --------------------------------------------------------------------
modules = {}
for nom in ["numpy", "cv2", "torch", "facenet_pytorch", "dlib"]:
    try:
        modules[nom] = __import__(nom)
        version = getattr(modules[nom], "__version__", None)
        if version is None:  # facenet_pytorch n'expose pas __version__
            from importlib.metadata import version as meta_version
            version = meta_version(nom.replace("_", "-"))
        etape(f"import {nom}", True, f"version {version}")
    except Exception as e:  # noqa: BLE001
        etape(f"import {nom}", False, str(e))

if "numpy" in modules:
    etape("numpy < 2 (exigé par facenet-pytorch)",
          int(modules["numpy"].__version__.split(".")[0]) < 2)

# 3. Mini-entraînement dlib -----------------------------------------------------
if "dlib" in modules and "cv2" in modules and "numpy" in modules:
    dlib, cv2, np = modules["dlib"], modules["cv2"], modules["numpy"]
    try:
        dossier = tempfile.mkdtemp(prefix="verif_dlib_")
        rng = np.random.default_rng(0)
        n_points = 5
        # Forme de référence (5 points) dans une boîte de 100 x 100
        forme = np.array([[30, 35], [70, 35], [50, 55], [35, 75], [65, 75]], float)

        lignes = ["<?xml version='1.0' encoding='ISO-8859-1'?>", "<dataset>", "<images>"]
        for i in range(40):
            img = np.full((200, 200), 40, np.uint8)
            dx, dy = rng.integers(30, 70, size=2)
            pts = forme + [dx, dy] + rng.normal(0, 2, forme.shape)
            for x, y in pts:
                cv2.circle(img, (int(x), int(y)), 4, 255, -1)
            nom_img = f"img_{i:02d}.png"
            cv2.imwrite(os.path.join(dossier, nom_img), img)
            lignes.append(f"  <image file='{nom_img}'>")
            lignes.append(f"    <box top='{dy}' left='{dx}' width='100' height='100'>")
            for k, (x, y) in enumerate(pts):
                lignes.append(f"      <part name='{k:02d}' x='{int(round(x))}' y='{int(round(y))}'/>")
            lignes.append("    </box>")
            lignes.append("  </image>")
        lignes += ["</images>", "</dataset>"]
        xml = os.path.join(dossier, "train.xml")
        with open(xml, "w", encoding="ISO-8859-1") as f:
            f.write("\n".join(lignes))

        options = dlib.shape_predictor_training_options()
        options.cascade_depth = 4
        options.tree_depth = 2
        options.num_trees_per_cascade_level = 50
        options.oversampling_amount = 5
        options.be_verbose = False
        modele = os.path.join(dossier, "test_predictor.dat")

        t0 = time.time()
        dlib.train_shape_predictor(xml, modele, options)
        erreur = dlib.test_shape_predictor(xml, modele)
        etape("dlib : entraînement + test d'un shape predictor", True,
              f"erreur moyenne {erreur:.2f} px, {time.time() - t0:.1f} s")

        # Prédiction avec une boîte, comme on le fera avec le MTCNN
        predictor = dlib.shape_predictor(modele)
        img = cv2.imread(os.path.join(dossier, "img_00.png"), cv2.IMREAD_GRAYSCALE)
        shape = predictor(img, dlib.rectangle(0, 0, 199, 199))
        etape("dlib : prédiction à partir d'une boîte", shape.num_parts == n_points,
              f"{shape.num_parts} points prédits")
    except Exception as e:  # noqa: BLE001
        etape("dlib : entraînement + test d'un shape predictor", False, str(e))

# 4. MTCNN (facenet-pytorch) ----------------------------------------------------
if "facenet_pytorch" in modules and "numpy" in modules:
    np = modules["numpy"]
    try:
        from facenet_pytorch import MTCNN
        mtcnn = MTCNN(keep_all=True, device="cpu")
        boites, probas = mtcnn.detect(np.zeros((240, 320, 3), np.uint8))
        etape("MTCNN : chargement + détection", True,
              "image vide → aucun visage (attendu)" if boites is None else f"{len(boites)} boîte(s)")

        if len(sys.argv) > 1:
            cv2 = modules["cv2"]
            chemin = sys.argv[1]
            image = cv2.imread(chemin)
            if image is None:
                etape(f"MTCNN sur {chemin}", False, "image illisible")
            else:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)   # le MTCNN attend du RGB
                boites, probas = mtcnn.detect(rgb)
                n = 0 if boites is None else len(boites)
                for (x1, y1, x2, y2), p in zip(boites if n else [], probas if n else []):
                    cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(image, f"{p:.2f}", (int(x1), int(y1) - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                sortie = os.path.splitext(chemin)[0] + "_mtcnn.jpg"
                cv2.imwrite(sortie, image)
                etape(f"MTCNN sur {os.path.basename(chemin)}", n > 0,
                      f"{n} visage(s) détecté(s), résultat enregistré dans {sortie}")
    except Exception as e:  # noqa: BLE001
        etape("MTCNN : chargement + détection", False, str(e))

# Bilan -------------------------------------------------------------------------
echecs = [nom for nom, ok in resultats if not ok]
print("\n" + ("Environnement prêt pour l'étape 1." if not echecs
              else f"{len(echecs)} problème(s) à corriger : " + ", ".join(echecs)))
sys.exit(1 if echecs else 0)
