"""Stage 1 tuning: per-dataset weight (Mega vs MiewID) and thresholds for global-descriptor clustering.

Tunes on pseudo-test splits built by localval.make_split with seeds 100.. (different from the
evaluation seeds 0-4 used by `localval.py eval`, so the reported local score is not tuned on).
Writes outputs/params_global.json, which predict.py reads.

    python src/tune_global.py [--notta] [--seeds 100 101 102]
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, ari, cluster_with_gallery, load_meta  # noqa: E402
from localval import SPEC, make_split  # noqa: E402
from predict import similarity  # noqa: E402

T_KNOWN = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.1]
T_NEW = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]  # weight of MegaDescriptor vs MiewID

ap = argparse.ArgumentParser()
ap.add_argument("--notta", action="store_true")
ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
a = ap.parse_args()

meta = load_meta()
splits = {s: make_split(meta, s) for s in a.seeds}
rows = []
for ds in SPEC:
    for seed, (pmeta, sol) in splits.items():
        g = pmeta[pmeta.dataset == ds]
        q = (g.split == "test").values
        y = sol.set_index("image_id").identity.loc[g.image_id[q]].values
        for w in WEIGHTS:
            S = similarity(g.image_id.values, w, tta=not a.notta)
            for tk, tn in itertools.product(T_KNOWN, T_NEW):
                pred = cluster_with_gallery(S, q, g.identity.values[~q], tk, tn)
                rows.append((ds, seed, w, tk, tn, ari(y, pred)))
    print(ds, "done", flush=True)

r = pd.DataFrame(rows, columns=["ds", "seed", "w", "t_known", "t_new", "ari"])
mean = r.groupby(["ds", "w", "t_known", "t_new"]).ari.agg(["mean", "std"]).reset_index()
params = {}
for ds, g in mean.groupby("ds"):
    print(g.sort_values("mean").tail(5).round(4).to_string(index=False))
    print(ds, "best per weight:", g.groupby("w")["mean"].max().round(3).to_dict(), "\n")
    b = g.loc[g["mean"].idxmax()]
    params[ds] = {"w": float(b.w), "t_known": float(b.t_known), "t_new": float(b.t_new), "val_ari": round(b["mean"], 4)}
# Lizards have no labels -> tuned with Kaggle probe submissions (see kaggle_log.csv):
# MiewID, t_new 0.65 -> public ARI 0.179 (94 clusters), 0.75 -> 0.322 (244 clusters).
params["TexasHornedLizards"] = {"w": 0.0, "t_known": 0.75, "t_new": 0.75, "val_ari": None,
                                "note": "set from Kaggle probes, not tuned locally"}
(OUT / "params_global.json").write_text(json.dumps(params, indent=2))
print(json.dumps(params, indent=2))
