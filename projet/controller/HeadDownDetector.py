

class HeadDownDetector:
    """Décide si la tête est penchée vers le bas (pitch au-dessus d'un seuil)."""

    def __init__(self, seuil=-3.0, neutre=0.0):
        """neutre : pitch (°) de la personne quand elle se tient droite."""
        self.seuil = seuil
        self.neutre = neutre

    def detect(self, pose):
        """Retour : {"baissee": True / False / None, "pitch_rel": écart au neutre (°) ou None}"""
        if pose is None:
            return {"baissee": None, "pitch_rel": None}
        pitch_rel = float(pose["pitch"]) - self.neutre
        print(f"Pitch relatif : {pitch_rel:.2f}° (seuil : {self.seuil:.2f}°)")
        return {"baissee": pitch_rel <= self.seuil, "pitch_rel": pitch_rel}
