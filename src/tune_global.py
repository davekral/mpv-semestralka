"""Stage 1 experiment: clustering from global descriptors only, tuned on simulated validation splits."""
import itertools
import sys

import numpy as np
import pandas as pd

from common import DATASETS, ari, cluster_with_gallery, load_feats, load_meta, validation_split

meta = load_meta()
_, mega = load_feats("mega", tta="--notta" not in sys.argv)
_, miew = load_feats("miew", tta="--notta" not in sys.argv)

T_KNOWN = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.1]
T_NEW = [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85]
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]  # weight of MegaDescriptor vs MiewID

rows = []
for ds in DATASETS[:3]:
    m = meta[(meta.dataset == ds) & (meta.split == "train")].reset_index()
    for seed in range(3):
        q = validation_split(m, seed)
        y = m.identity.values
        for w in WEIGHTS:
            f_idx = m["index"].values
            S = w * mega[f_idx] @ mega[f_idx].T + (1 - w) * miew[f_idx] @ miew[f_idx].T
            for tk, tn in itertools.product(T_KNOWN, T_NEW):
                pred = cluster_with_gallery(S, q, y[~q], tk, tn)
                rows.append((ds, seed, w, tk, tn, ari(y[q], pred)))
    print(ds, flush=True)

r = pd.DataFrame(rows, columns=["ds", "seed", "w", "t_known", "t_new", "ari"])
mean = r.groupby(["ds", "w", "t_known", "t_new"]).ari.mean().reset_index()
for ds, g in mean.groupby("ds"):
    print(g.sort_values("ari").tail(5).to_string(index=False))
    print(ds, "best per weight:", g.groupby("w").ari.max().round(3).to_dict())
