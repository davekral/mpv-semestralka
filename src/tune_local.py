"""Generic tuning of 'global similarity + local matches' for one dataset on tuning seeds (100..).

    S = global (w * Mega + (1-w) * MiewID, or rotation-invariant MiewID) + alpha * min(col / cap, 1)
then gallery anchoring (t_known) + average-linkage HAC (t_new). Updates that dataset in the params file.

    python src/tune_local.py --ds LynxID2025 --csv lynx_local_pairs.csv --cols n50 inliers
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
from localval import make_split  # noqa: E402
from predict import dataset_similarity  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ds", required=True)
ap.add_argument("--csv", required=True)
ap.add_argument("--cols", nargs="+", default=["inliers"])
ap.add_argument("--caps", type=float, nargs="+", default=[50, 100, 200, 400])
ap.add_argument("--alphas", type=float, nargs="+", default=[0, 0.1, 0.2, 0.3, 0.5])
ap.add_argument("--sim", default="global")
ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
ap.add_argument("--params", default=str(OUT / "params_best.json"))
a = ap.parse_args()

params = json.loads(Path(a.params).read_text())
base = params[a.ds]
T_KNOWN = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 1.0, 1.1, 9]
T_NEW = list(np.round(np.arange(0.2, 1.05, 0.05), 2))
meta = load_meta()
splits = [make_split(meta, s) for s in a.seeds]
rows = []
for col, cap, alpha in itertools.product(a.cols, a.caps, a.alphas):
    if alpha == 0 and (cap != a.caps[0] or col != a.cols[0]):
        continue
    p = {k: v for k, v in base.items() if k not in ("t_known", "t_new", "val_ari")}
    p.update({"local_alpha": alpha, "local_csv": a.csv, "local_cap": cap, "local_col": col})
    if a.sim != "global":
        p["sim"] = a.sim
    for k, (pmeta, sol) in enumerate(splits):
        g = pmeta[pmeta.dataset == a.ds]
        q = (g.split == "test").values
        y = sol.set_index("image_id").identity.loc[g.image_id[q]].values
        S = dataset_similarity(g, p)
        for tk, tn in itertools.product(T_KNOWN, T_NEW):
            rows.append((col, cap, alpha, tk, tn, k, ari(y, cluster_with_gallery(S, q, g.identity.values[~q], tk, tn))))
    print(col, cap, alpha, flush=True)

r = pd.DataFrame(rows, columns=["col", "cap", "alpha", "t_known", "t_new", "seed", "ari"])
mean = r.groupby(["col", "cap", "alpha", "t_known", "t_new"]).ari.mean().reset_index()
print("\nbest ARI per (col, cap) x alpha:")
print(mean.groupby(["col", "cap", "alpha"]).ari.max().unstack().round(4).to_string())
b = mean.loc[mean.ari.idxmax()]
print("\nbest:", b.to_dict())
new = {k: v for k, v in base.items() if k not in ("val_ari",)}
new.update({"local_alpha": float(b.alpha), "local_csv": a.csv, "local_cap": float(b.cap), "local_col": b.col,
            "t_known": float(b.t_known), "t_new": float(b.t_new), "val_ari": round(float(b.ari), 4)})
if a.sim != "global":
    new["sim"] = a.sim
if b.alpha == 0:
    for k in ("local_alpha", "local_csv", "local_cap", "local_col"):
        new.pop(k)
params[a.ds] = new
Path(a.params).write_text(json.dumps(params, indent=2))
print(json.dumps(new, indent=2))
