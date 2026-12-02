"""Paths for the alternative approach; data are shared with the original solution (../../data)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # pristup2/
DATA = ROOT.parent / "data"                  # shared data folder of the semestral project
OUT = ROOT / "outputs"                       # outputs of this approach only
DATASETS = ["LynxID2025", "SalamanderID2025", "SeaTurtleID2022", "TexasHornedLizards"]
