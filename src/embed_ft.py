"""Rebuild outputs/ft/<ds>_<tag>.npz from saved fine-tuned weights outputs/models/<ds>_<tag>.pt
(no training needed). The npz is what predict.py reads (params "ft").

    .venv/Scripts/python src/embed_ft.py --ds LynxID2025 --tag full
    .venv/Scripts/python src/embed_ft.py --all        # the three models used by params_v3.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT  # noqa: E402
from finetune import load_backbone, save_embeddings  # noqa: E402

FINAL = [("LynxID2025", "full"), ("SalamanderID2025", "B_full"), ("SeaTurtleID2022", "full")]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds")
    ap.add_argument("--tag")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    for ds, tag in FINAL if a.all else [(a.ds, a.tag)]:
        save_embeddings(load_backbone(OUT / "models" / f"{ds}_{tag}.pt"), ds, tag)
