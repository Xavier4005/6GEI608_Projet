"""
On utilise le MAR des lèvres INTÉRIEURES (points 61 à 68) : une bouche fermée donne un MAR
proche de 0 pour tout le monde, alors qu'avec les lèvres extérieures la valeur dépend de
l'épaisseur des lèvres.
MAR intérieur = (|p62-p68| + |p63-p67| + |p64-p66|) / (2 × |p61-p65|)
"""
from controller.MouthAnalyzer import MouthAnalyzer


class YawnDetector:
    """Décide si la personne bâille (MAR au-dessus d'un seuil)."""

    def __init__(self, seuil=0.5, use_inner_lips=True):
        """use_inner_lips : True = lèvres intérieures (recommandé), False = formule de Xavier"""
        self.seuil = seuil
        self.bouche = MouthAnalyzer(use_inner_lips=use_inner_lips)

    def detect(self, landmarks):
        mar = self.bouche.compute(landmarks)
        return {"baille": mar > self.seuil, "mar": mar}
