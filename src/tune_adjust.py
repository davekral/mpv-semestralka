"""Tune metadata corrections of the global similarity (predict.adjust) on tuning seeds 100..

    S' = S + date_bonus * [same capture date] - flank_penalty * [left vs right flank]
Descriptor weight w is kept from params_global.json; thresholds are re-tuned jointly with the correction.
Writes outputs/params_adjust.json (use with predict.py --params outputs/params_adjust.json).
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, ari, cluster_with_gallery, load_meta  # noqa: E402
from localval import make_split  # noqa: E402
from predict import adjust, similarity  # noqa: E402

GRID = {  # which correction makes sense where (turtle test has no orientation)
    "LynxID2025": {"flank_penalty": [0, 0.05, 0.1, 0.15, 0.2, 0.3, 1.0]},
    "SalamanderID2025": {"date_bonus": [0, 0.02, 0.05, 0.1, 0.15, 0.2]},
    "SeaTurtleID2022": {"date_bonus": [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]},
}
T_KNOWN = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.1, 9]
T_NEW = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9]

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
a = ap.parse_args()

meta = load_meta()
base = json.loads((OUT / "params_global.json").read_text())
splits = {s: make_split(meta, s) for s in a.seeds}
rows = []
for ds, grid in GRID.items():
    (key, values), = grid.items()
    for seed, (pmeta, sol) in splits.items():
        g = pmeta[pmeta.dataset == ds]
        q = (g.split == "test").values
        y = sol.set_index("image_id").identity.loc[g.image_id[q]].values
        S0 = similarity(g.image_id.values, base[ds]["w"])
        for v in values:
            S = adjust(S0, g, {key: v})
            for tk, tn in itertools.product(T_KNOWN, T_NEW):
                rows.append((ds, seed, key, v, tk, tn, ari(y, cluster_with_gallery(S, q, g.identity.values[~q], tk, tn))))
    print(ds, "done", flush=True)

r = pd.DataFrame(rows, columns=["ds", "seed", "key", "value", "t_known", "t_new", "ari"])
mean = r.groupby(["ds", "key", "value", "t_known", "t_new"]).ari.mean().reset_index()
params = dict(base)
for ds, g in mean.groupby("ds"):
    print(ds, "best ARI per correction value:", g.groupby("value").ari.max().round(4).to_dict())
    b = g.loc[g.ari.idxmax()]
    params[ds] = {"w": base[ds]["w"], b.key: float(b.value), "t_known": float(b.t_known),
                  "t_new": float(b.t_new), "val_ari": round(float(b.ari), 4)}
(OUT / "params_adjust.json").write_text(json.dumps(params, indent=2))
print(json.dumps(params, indent=2))
