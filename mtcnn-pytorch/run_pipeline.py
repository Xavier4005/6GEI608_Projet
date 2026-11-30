import os
import glob
import subprocess
import sys

# 1. CONFIGURATION CENTRALISÉE DES HYPERPARAMÈTRES
CONFIG = {
    "experiment_name": "exp_03_plus",
    "use_cuda": True,
    "frequent": 100,                      

    # --- Étape 1 : P-Net (12x12) ---
    "pnet": {
        "run_preprocess": True,             
        "end_epoch": 8,
        "batch_size": 256,
        "lr": 0.01,
    },

    # --- Étape 2 : R-Net
    "rnet": {
        "run_preprocess": True,       
        "end_epoch": 8,
        "batch_size": 256,
        "lr": 0.01,
    },

    # --- Étape 3 : O-Net
    "onet": {
        "run_preprocess": True,            
        "end_epoch": 10,
        "batch_size": 128,
        "lr": 0.01,
    },
}


# 2. UTILITAIRES D'EXÉCUTION ET DE RECHERCHE DE POIDS
def run_step(script_path, description):
    print(f"\n{'='*65}\n[ÉTAPE] {description}\n{'='*65}")
    env = os.environ.copy()
    env["PYTHONPATH"] = "."
    result = subprocess.run([sys.executable, script_path], env=env, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Échec critique lors de l'exécution de {script_path}")


def get_latest_weight(folder, prefix):
    """Récupère automatiquement le fichier de poids de la dernière époque."""
    pattern = os.path.join(folder, f"{prefix}*.pt")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"Aucun fichier '{prefix}*.pt' trouvé dans {folder}")
    files.sort(key=os.path.getmtime)
    return files[-1].replace("\\", "/")


# ORCHESTRATION DU PIPELINE COMPLET
def main():
    from mtcnn.core.imagedb import ImageDB
    import mtcnn.train_net.train as train_module

    exp_dir = os.path.join("model_store", CONFIG["experiment_name"]).replace("\\", "/")
    os.makedirs(exp_dir, exist_ok=True)
    print(f"Démarrage de l'expérience : {CONFIG['experiment_name']}")
    print(f"Sauvegarde des modèles dans : {exp_dir}")

    # ÉTAPE 1 : P-NET
    if CONFIG["pnet"]["run_preprocess"]:
        run_step("mtcnn/data_preprocess/gen_Pnet_train_data.py", "Génération des vignettes P-Net (12x12)")
        run_step("mtcnn/data_preprocess/assemble_pnet_imglist.py", "Assemblage de imglist_anno_12.txt")

    print("\n--- Entraînement du P-Net ---")
    p_cfg = CONFIG["pnet"]
    p_imdb = ImageDB("./anno_store/imglist_anno_12.txt")
    p_gt = p_imdb.append_flipped_images(p_imdb.load_imdb())
    train_module.train_pnet(
        model_store_path=exp_dir,
        end_epoch=p_cfg["end_epoch"],
        imdb=p_gt,
        batch_size=p_cfg["batch_size"],
        frequent=CONFIG["frequent"],
        base_lr=p_cfg["lr"],
        use_cuda=CONFIG["use_cuda"],
    )
    pnet_weight = get_latest_weight(exp_dir, "pnet")
    print(f"Poids P-Net sélectionnés : {pnet_weight}")

    # ÉTAPE 2 : R-NET
    if CONFIG["rnet"]["run_preprocess"]:
        from mtcnn.data_preprocess.gen_Rnet_train_data import gen_rnet_data
        print(f"\n{'='*65}\n[ÉTAPE] Génération des données R-Net (24x24) avec {pnet_weight}\n{'='*65}")
        gen_rnet_data(
            data_dir=".",
            anno_file="anno_store/anno_train.txt",
            pnet_model_file=pnet_weight,
            prefix_path="",
            use_cuda=CONFIG["use_cuda"],
        )
        run_step("mtcnn/data_preprocess/assemble_rnet_imglist.py", "Assemblage de imglist_anno_24.txt")

    print("\n--- Entraînement du R-Net ---")
    r_cfg = CONFIG["rnet"]
    r_imdb = ImageDB("./anno_store/imglist_anno_24.txt")
    r_gt = r_imdb.append_flipped_images(r_imdb.load_imdb())
    train_module.train_rnet(
        model_store_path=exp_dir,
        end_epoch=r_cfg["end_epoch"],
        imdb=r_gt,
        batch_size=r_cfg["batch_size"],
        frequent=CONFIG["frequent"],
        base_lr=r_cfg["lr"],
        use_cuda=CONFIG["use_cuda"],
    )
    rnet_weight = get_latest_weight(exp_dir, "rnet")
    print(f"Poids R-Net sélectionnés : {rnet_weight}")

    # ÉTAPE 3 : O-NET
    if CONFIG["onet"]["run_preprocess"]:
        from mtcnn.data_preprocess.gen_Onet_train_data import gen_onet_data
        print(f"\n{'='*65}\n[ÉTAPE] Génération des données O-Net (48x48)\n{'='*65}")
        gen_onet_data(
            data_dir=".",
            anno_file="anno_store/anno_train.txt",
            pnet_model_file=pnet_weight,
            rnet_model_file=rnet_weight,
            prefix_path="",
            use_cuda=CONFIG["use_cuda"],
        )
        run_step("mtcnn/data_preprocess/assemble_onet_imglist.py", "Assemblage de imglist_anno_48.txt")

    print("\n--- Entraînement de l'O-Net ---")
    o_cfg = CONFIG["onet"]
    o_imdb = ImageDB("./anno_store/imglist_anno_48.txt")
    o_gt = o_imdb.append_flipped_images(o_imdb.load_imdb())
    train_module.train_onet(
        model_store_path=exp_dir,
        end_epoch=o_cfg["end_epoch"],
        imdb=o_gt,
        batch_size=o_cfg["batch_size"],
        frequent=CONFIG["frequent"],
        base_lr=o_cfg["lr"],
        use_cuda=CONFIG["use_cuda"],
    )
    onet_weight = get_latest_weight(exp_dir, "onet")

    print("\n" + "=" * 65)
    print("ENTRAÎNEMENT COMPLET TERMINÉ !")
    print(f"P-Net : {pnet_weight}")
    print(f"R-Net : {rnet_weight}")
    print(f"O-Net : {onet_weight}")
    print("=" * 65)


if __name__ == "__main__":
    main()