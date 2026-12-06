
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from view.FatigueWindow import lancer

if __name__ == "__main__":
    lancer()
