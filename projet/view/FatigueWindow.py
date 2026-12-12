
from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

DOSSIER_PROJET = Path(__file__).resolve().parent.parent
DOSSIER_PHOTOS = DOSSIER_PROJET / "PICTURES"
TAILLE_IMAGE = (760, 500)                     # zone d'affichage (largeur, hauteur) en pixels

VERT, ROUGE, GRIS, ORANGE = "#1b7f3a", "#c62828", "#8a8a8a", "#d17a00"
FOND = "#1f6feb"              # bleu moyen : fond de la fenêtre
CARTE = "white"               # fond du cadre « Résultat » (lisibilité des voyants)
TEXTE_SUR_FOND = "white"      # texte posé directement sur le bleu
TEXTE_DISCRET = "#dbe7ff"     # texte secondaire sur le bleu
TEXTE_ALERTE = "#ffe08a"      # erreurs dans la barre d'état (jaune lisible sur le bleu)
POLICE = "Segoe UI"


def lire_image(chemin):
    """cv2.imread ne lit pas les chemins avec accents sous Windows : on passe par numpy."""
    donnees = np.fromfile(str(chemin), dtype=np.uint8)
    return cv2.imdecode(donnees, cv2.IMREAD_COLOR)


class FatigueWindow:
    def __init__(self, racine: tk.Tk):
        self.racine = racine
        self.detecteur = None             # FatigueDetector, chargé en arrière-plan
        self.image_bgr = None             # photo choisie (OpenCV, BGR)
        self.chemin = None
        self._image_tk = None             # garder une référence, sinon Tkinter efface l'image
        self._cap = None                  # Gestionnaire de caméras opencv

        #Regarder si il y a des caméras
        self.camera_dispo = self.lister_cameras()

        racine.title("Détection de fatigue — MTCNN + 68 points")
        racine.geometry("820x880")
        racine.minsize(700, 760)
        racine.configure(bg=FOND)

        # --- Barre du haut : ouvrir une photo -------------------------------------------
        haut = tk.Frame(racine, padx=14, pady=10, bg=FOND)
        haut.pack(fill="x")

        self.bouton_camera_etat = tk.BooleanVar(value=False)
        self.bouton_camera = tk.Checkbutton(haut, text="📷  Utiliser la caméras", font=(POLICE, 11),
                                       command=self.gerer_camera, padx=10, pady=4, indicatoron=False, selectcolor="#4CAF50", variable=self.bouton_camera_etat)
        self.bouton_camera.pack(side="left", padx=(15,10), fill="y")

        if len(self.camera_dispo) == 0:
            self.bouton_camera.config(state="disabled")

        self.bouton_ouvrir = tk.Button(haut, text="📂  Ouvrir une photo", font=(POLICE, 11),
                                       command=self.ouvrir_photo, padx=10, pady=4)
        self.bouton_ouvrir.pack(side="left")

        self.etiquette_fichier = tk.Label(haut, text="Aucune photo choisie", font=(POLICE, 10),
                                          fg=TEXTE_DISCRET, bg=FOND, anchor="w")
        self.etiquette_fichier.pack(side="left", padx=12, fill="x", expand=True)

        # --- Zone de la photo -------------------------------------------------------------
        cadre_image = tk.Frame(racine, width=TAILLE_IMAGE[0], height=TAILLE_IMAGE[1], bg="#20232a")
        cadre_image.pack(padx=14)
        cadre_image.pack_propagate(False)
        self.zone_image = tk.Label(cadre_image, bg="#20232a", fg="#cfcfcf", font=(POLICE, 12),
                                   text="La photo s'affichera ici")
        self.zone_image.pack(fill="both", expand=True)

        # --- Bouton de détection ------------------------------------------------------------
        self.bouton_detecter = tk.Button(racine, text="▶  Lancer la détection", font=(POLICE, 12, "bold"),
                                         command=self.lancer_detection, state="disabled",
                                         padx=16, pady=6, bg="#7fa6f0", fg=FOND,
                                         activebackground="#e8f0ff", activeforeground=FOND,
                                         disabledforeground=TEXTE_DISCRET, relief="flat",
                                         highlightthickness=0, bd=0)
        self.bouton_detecter.pack(pady=12)
        self.bouton_detecter.master.configure(bg=FOND)

        # --- Résultat -------------------------------------------------------------------------
        cadre_res = tk.LabelFrame(racine, text=" Résultat ", font=(POLICE, 11, "bold"), padx=14, pady=8,
                                  bg=CARTE, fg=FOND, bd=0, highlightthickness=0)
        cadre_res.pack(fill="x", padx=14)
        self.lignes = {}
        for cle, texte in (("visage", "Visage détecté"), ("baillement", "Bâillement"),
                           ("tete", "Tête penchée vers le bas")):
            ligne = tk.Frame(cadre_res, bg=CARTE)
            ligne.pack(fill="x", pady=2)
            icone = tk.Label(ligne, text="—", width=2, font=(POLICE, 14, "bold"), fg=GRIS, bg=CARTE)
            icone.pack(side="left")
            libelle = tk.Label(ligne, text=texte, font=(POLICE, 12), fg=GRIS, bg=CARTE, anchor="w")
            libelle.pack(side="left", padx=6)
            precision = tk.Label(ligne, text="", font=(POLICE, 10), fg=GRIS, bg=CARTE, anchor="w")
            precision.pack(side="left", padx=6)
            self.lignes[cle] = (icone, libelle, precision)
        self.phrase = tk.Label(cadre_res, text="", font=(POLICE, 13, "bold"), anchor="w", justify="left",
                               bg=CARTE)
        self.phrase.pack(fill="x", pady=(8, 2))
        self.details = tk.Label(cadre_res, text="", font=(POLICE, 9), fg=GRIS, anchor="w", justify="left",
                                bg=CARTE)
        self.details.pack(fill="x")

        # --- Barre d'état ---------------------------------------------------------------------
        self.etat = tk.Label(racine, text="Chargement des modèles (MTCNN + dlib)…", font=(POLICE, 9),
                             fg=TEXTE_DISCRET, bg=FOND, anchor="w", padx=14)
        self.etat.pack(side="bottom", fill="x", pady=6)

        threading.Thread(target=self._charger_modeles, daemon=True).start()


    def _charger_modeles(self):
        try:
            from controller.FatigueDetector import FatigueDetector
            detecteur = FatigueDetector()
            self.racine.after(0, self._modeles_prets, detecteur, None)
        except Exception as e:                               # bibliothèque manquante, modèle introuvable…
            self.racine.after(0, self._modeles_prets, None, e)

    def _modeles_prets(self, detecteur, erreur):
        if erreur is not None:
            self.etat.config(text=f"Erreur au chargement des modèles : {erreur}", fg=TEXTE_ALERTE)
            messagebox.showerror("Chargement des modèles", f"{type(erreur).__name__} : {erreur}")
            return
        self.detecteur = detecteur
        self.etat.config(text="Modèles prêts. Ouvre une photo.", fg=TEXTE_SUR_FOND)
        self._maj_bouton()

    # ------------------------------------------------------------------------------------------
    # Ouvrir une photo
    # ------------------------------------------------------------------------------------------
    def ouvrir_photo(self, chemin=None):
        if chemin is None:
            chemin = filedialog.askopenfilename(
                title="Choisir une photo",
                initialdir=str(DOSSIER_PHOTOS if DOSSIER_PHOTOS.is_dir() else DOSSIER_PROJET),
                filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tous les fichiers", "*.*")])
        if not chemin:
            return
        image = lire_image(chemin)
        if image is None:
            messagebox.showerror("Photo illisible", f"Impossible de lire :\n{chemin}")
            return
        self.chemin, self.image_bgr = Path(chemin), image
        self.etiquette_fichier.config(text=f"{self.chemin.name}   ({image.shape[1]}×{image.shape[0]})", fg=TEXTE_SUR_FOND)
        self._afficher(image)
        self._effacer_resultat()
        self._maj_bouton()

    # ------------------------------------------------------------------------------------------
    # Gérer l'utilisation de la caméras
    # ------------------------------------------------------------------------------------------
    def gerer_camera(self):
        if self.bouton_camera_etat.get():
            # Faire disparaitre les deux widjet de chercher les photo par dossier
            self.bouton_ouvrir.pack_forget()
            self.etiquette_fichier.pack_forget()
            thread = threading.Thread(target=self._worker_ouvrir_camera, daemon=True)
            thread.start()

        else:
            self.bouton_ouvrir.pack(side="left")
            self.etiquette_fichier.pack(side="left", padx=12, fill="x", expand=True)
            self.zone_image.config(image="", text="La photo s'affichera ici")
            if self.cap is not None:
                self.cap.release()
                self.cap = None

    def lire_flux(self):
        if self.cap is not None and self.bouton_camera_etat.get():
            succes, frame = self.cap.read()
            if succes:
                self.image_bgr = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self._afficher(self.image_bgr)
                self._effacer_resultat()
                self._maj_bouton()
                

            self.racine.after(15, self.lire_flux)

    def arreter_camera(self):
        self.bouton_camera_etat.set(False)
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _worker_ouvrir_camera(self):
        self.cap = cv2.VideoCapture(self.camera_dispo[0], cv2.CAP_DSHOW)
        self.racine.after(0, self._callback_camera_ouverte)


    def _callback_camera_ouverte(self):
        if self.cap is None or not self.cap.isOpened():
            self.bouton_ouvrir.pack(side="left")
            self.etiquette_fichier.pack(side="left", padx=12, fill="x", expand=True)
            self.bouton_camera_etat.set(False)
            return

        self.lire_flux()

    def lister_cameras(self, max_test=5):
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
        cameras = []
        for index in range(max_test):
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if cap.isOpened():
                succes, _ = cap.read()
                cap.release()
                if succes:
                    cameras.append(index)
            else:
                break
        return cameras  # Ex: [0] ou [0, 1], ou [] si aucune caméra


    # Détection

    def lancer_detection(self):
        if self.detecteur is None or self.image_bgr is None:
            return

        if self.bouton_camera_etat.get():
            self.arreter_camera()
            
        self.bouton_detecter.config(state="disabled", bg="#7fa6f0")
        self.bouton_ouvrir.config(state="disabled")
        self.etat.config(text="Détection en cours…", fg=TEXTE_DISCRET)
        threading.Thread(target=self._detecter, args=(self.image_bgr,), daemon=True).start()

    def _detecter(self, image):
        try:
            resultat = self.detecteur.detecter(image)
            self.racine.after(0, self._afficher_resultat, resultat, None)
        except Exception as e:
            self.racine.after(0, self._afficher_resultat, None, e)

    def _afficher_resultat(self, resultat, erreur):
        self.bouton_ouvrir.config(state="normal")
        self._maj_bouton()
        if erreur is not None:
            self.etat.config(text=f"Erreur pendant la détection : {erreur}", fg=TEXTE_ALERTE)
            messagebox.showerror("Détection", f"{type(erreur).__name__} : {erreur}")
            return

        self._afficher(resultat.image_annotee)
        v = resultat.visages[0] if resultat.visages else None

        # Ligne 1 : visage
        if resultat.visage:
            n = len(resultat.visages)
            self._ligne("visage", True, f"{n} visage{'s' if n > 1 else ''}, confiance {v.confiance:.2f}")
        else:
            self._ligne("visage", False, "")

        # Lignes 2 et 3 : seulement s'il y a un visage
        if not resultat.visage:
            self._ligne("baillement", None, "pas de visage")
            self._ligne("tete", None, "pas de visage")
        else:
            seuil_b = self.detecteur.baillement.seuil
            seuil_t = self.detecteur.tete.seuil
            mar_max = max(x.mar_int for x in resultat.visages)
            self._ligne("baillement", resultat.baillement, f"MAR {mar_max:.2f} (seuil {seuil_b:.2f})")

            tete = resultat.tete_penchee
            pitchs = [x.pose["pitch"] for x in resultat.visages if x.pose is not None]
            texte_pitch = f"pitch {max(pitchs):+.0f}° (seuil +{seuil_t:.0f}°)" if pitchs else ""
            if tete is None:
                raison = next((x.raison_tete for x in resultat.visages if x.raison_tete), "")
                self._ligne("tete", None, f"non évaluable ({raison})", couleur_neutre=ORANGE)
            else:
                self._ligne("tete", tete, texte_pitch)

        couleur = ROUGE if (resultat.baillement or resultat.tete_penchee) else (VERT if resultat.visage else GRIS)
        self.phrase.config(text="➜ " + resultat.phrase(), fg=couleur)

        details = []
        if len(resultat.visages) > 1:
            for i, x in enumerate(resultat.visages, 1):
                t = "non évaluable" if x.tete_penchee is None else ("oui" if x.tete_penchee else "non")
                details.append(f"Visage #{i} : bâillement {'oui' if x.baillement else 'non'}, tête penchée {t}")
        details.append(f"Analyse en {resultat.temps_ms:.0f} ms")
        self.details.config(text="\n".join(details))
        self.etat.config(text="Détection terminée.", fg=TEXTE_SUR_FOND)

    # ------------------------------------------------------------------------------------------
    # Outils d'affichage
    # ------------------------------------------------------------------------------------------
    def _afficher(self, image_bgr):
        h, w = image_bgr.shape[:2]
        echelle = min(TAILLE_IMAGE[0] / w, TAILLE_IMAGE[1] / h)
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize((max(1, int(w * echelle)), max(1, int(h * echelle))), Image.LANCZOS)
        self._image_tk = ImageTk.PhotoImage(img)
        self.zone_image.config(image=self._image_tk, text="")

    def _ligne(self, cle, valeur, precision, couleur_neutre=GRIS):
        icone, libelle, prec = self.lignes[cle]
        if valeur is True:
            icone.config(text="✔", fg=VERT)
            libelle.config(fg="black", font=(POLICE, 12, "bold"))
        elif valeur is False:
            icone.config(text="✘", fg=ROUGE)
            libelle.config(fg="black", font=(POLICE, 12))
        else:
            icone.config(text="—", fg=couleur_neutre)
            libelle.config(fg=couleur_neutre, font=(POLICE, 12))
        prec.config(text=precision, fg=couleur_neutre if valeur is None else GRIS)

    def _effacer_resultat(self):
        for cle in self.lignes:
            self._ligne(cle, None, "")
        self.phrase.config(text="")
        self.details.config(text="")

    def _maj_bouton(self):
        pret = self.detecteur is not None and self.image_bgr is not None
        self.bouton_detecter.config(state="normal" if pret else "disabled",
                                    bg="white" if pret else "#7fa6f0")
        if self.detecteur is not None and self.image_bgr is not None:
            self.etat.config(text="Prêt : clique sur « Lancer la détection ».", fg=TEXTE_SUR_FOND)


def lancer():
    racine = tk.Tk()
    FatigueWindow(racine)
    racine.mainloop()


if __name__ == "__main__":
    lancer()
