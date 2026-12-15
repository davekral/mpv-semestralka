"""Evaluate fine-tuned embeddings per pseudo-test split: grid over ft_w, local alpha, t_known, t_new.
    python exp/eval_ft.py LynxID2025 100,101 [prefix]"""
import sys, json, itertools, numpy as np, pandas as pd
sys.path.insert(0, "src")
from common import OUT, DATA, ari, cluster_with_gallery
from predict import dataset_similarity
ds = sys.argv[1]; seeds = [int(x) for x in sys.argv[2].split(",")]; prefix = sys.argv[3] if len(sys.argv) > 3 else ""
base = json.load(open(OUT/"params_best.json"))[ds]
FTW = [float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "0,0.5,0.75,1.0").split(",")]; ALPHA = [float(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "0,0.3,0.6,1.0").split(",")]
TK = [0.6,0.7,0.8,0.9,1.0,1.1,1.2,9]; TN = list(np.round(np.arange(0.05,0.6,0.025),3))
res = {}
for s in seeds:
    pm = pd.read_csv(DATA/"val"/f"meta_s{s}.csv"); sol = pd.read_csv(DATA/"val"/f"solution_s{s}.csv")
    g = pm[pm.dataset==ds].reset_index(drop=True); q=(g.split=="test").values
    y = sol.set_index("image_id").identity.loc[g.image_id[q]].values
    for ftw, alpha in itertools.product(FTW, ALPHA):
        p = {k:v for k,v in base.items() if k not in ("t_known","t_new","val_ari")}
        p["local_alpha"] = alpha
        if ftw: p.update(ft=f"{ds}_{prefix}s{s}.npz", ft_w=ftw)
        S = dataset_similarity(g, p)
        for tk,tn in itertools.product(TK,TN):
            res.setdefault((ftw,alpha,tk,tn),{})[s] = ari(y, cluster_with_gallery(S,q,g.identity.values[~q],tk,tn))
r = pd.DataFrame([(*k, np.mean(list(v.values())), *[v[s] for s in seeds]) for k,v in res.items()],
                 columns=["ft_w","alpha","tk","tn","mean",*[f"s{s}" for s in seeds]])
print(r.groupby(["ft_w","alpha"])["mean"].max().unstack().round(4).to_string())
print(r.sort_values("mean", ascending=False).head(12).round(4).to_string(index=False))
r.to_csv(OUT/"ft"/f"eval_{ds}_{prefix}{'_'.join(map(str,seeds))}.csv", index=False)
