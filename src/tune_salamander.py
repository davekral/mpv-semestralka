"""Tune the salamander pipeline on tuning seeds (100..) and write its params into a params file.

Searches: global similarity source (MiewID / rotation-invariant MiewID), weight + cap of verified local matches
(salamander_local.py), date bonus, gallery threshold t_known and HAC threshold t_new.

    python src/tune_salamander.py [--base outputs/params_adjust.json] [--out outputs/params_best.json]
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
from predict import dataset_similarity  # noqa: E402

DS = "SalamanderID2025"
SIMS = ["miew", "rot_miew"]
ALPHA = [0, 0.1, 0.2, 0.3, 0.5, 0.8]
CAP = [8, 15, 30]
BONUS = [0, 0.05]
T_KNOWN = [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0, 1.1, 1.3]
T_NEW = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0, 1.1]

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
ap.add_argument("--base", default=str(OUT / "params_adjust.json"))
ap.add_argument("--out", default=str(OUT / "params_best.json"))
a = ap.parse_args()

meta = load_meta()
splits = [make_split(meta, s) for s in a.seeds]
rows = []
for sim, alpha, cap, bonus in itertools.product(SIMS, ALPHA, CAP, BONUS):
    if alpha == 0 and cap != CAP[0]:
        continue
    p = {"w": 0.0, "sim": sim, "date_bonus": bonus, "local_alpha": alpha, "local_csv": "sal_local_pairs.csv",
         "local_cap": cap}
    for k, (pmeta, sol) in enumerate(splits):
        g = pmeta[pmeta.dataset == DS]
        q = (g.split == "test").values
        y = sol.set_index("image_id").identity.loc[g.image_id[q]].values
        S = dataset_similarity(g, p)
        for tk, tn in itertools.product(T_KNOWN, T_NEW):
            rows.append((sim, alpha, cap, bonus, tk, tn, k, ari(y, cluster_with_gallery(S, q, g.identity.values[~q], tk, tn))))
    print(sim, alpha, cap, bonus, flush=True)

r = pd.DataFrame(rows, columns=["sim", "alpha", "cap", "bonus", "t_known", "t_new", "seed", "ari"])
keys = ["sim", "alpha", "cap", "bonus", "t_known", "t_new"]
mean = r.groupby(keys).ari.mean().reset_index()
print("\nbest per (sim, alpha):")
print(mean.groupby(["sim", "alpha"]).ari.max().unstack().round(4).to_string())
b = mean.loc[mean.ari.idxmax()]
print("\nbest:", b.to_dict())
params = json.loads(Path(a.base).read_text())
params[DS] = {"w": 0.0, "sim": b.sim, "date_bonus": float(b.bonus), "local_alpha": float(b.alpha),
              "local_csv": "sal_local_pairs.csv", "local_cap": int(b.cap), "t_known": float(b.t_known),
              "t_new": float(b.t_new), "val_ari": round(float(b.ari), 4)}
Path(a.out).write_text(json.dumps(params, indent=2))
print(json.dumps(params[DS], indent=2))
