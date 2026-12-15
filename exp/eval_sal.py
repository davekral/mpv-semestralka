"""Salamander grid: local-match table x alpha x cap (x optional fine-tuned features) x t_known x t_new.
    python exp/eval_sal.py 100,101,102 sal_local_pairs.csv,sal_local_pairs_1024.csv [ftprefix]"""
import sys, json, itertools, numpy as np, pandas as pd
sys.path.insert(0, "src")
from common import OUT, DATA, ari, cluster_with_gallery
from predict import dataset_similarity
ds = "SalamanderID2025"; seeds = [int(x) for x in sys.argv[1].split(",")]; csvs = sys.argv[2].split(",")
ftp = sys.argv[3] if len(sys.argv) > 3 else None
TK = [0.8,0.9,1.0,1.1,1.2,9]; TN = [0.6,0.7,0.75,0.8,0.85,0.9,1.0,1.1]
FTW = [0, 0.3, 0.5, 0.75] if ftp is not None else [0]
res = {}
for s in seeds:
    pm = pd.read_csv(DATA/"val"/f"meta_s{s}.csv"); sol = pd.read_csv(DATA/"val"/f"solution_s{s}.csv")
    g = pm[pm.dataset==ds].reset_index(drop=True); q=(g.split=="test").values
    y = sol.set_index("image_id").identity.loc[g.image_id[q]].values
    for csv, alpha, cap, ftw in itertools.product(csvs, [0.3,0.5,0.8], [10,15,20,30], FTW):
        p = {"w":0.0, "sim":"rot_miew", "local_alpha":alpha, "local_csv":csv, "local_cap":cap}
        if ftw: p.update(ft=f"{ds}_{ftp}s{s}.npz", ft_w=ftw)
        S = dataset_similarity(g, p)
        for tk,tn in itertools.product(TK,TN):
            res.setdefault((csv,alpha,cap,ftw,tk,tn),{})[s] = ari(y, cluster_with_gallery(S,q,g.identity.values[~q],tk,tn))
    print("seed", s, flush=True)
r = pd.DataFrame([(*k, np.mean(list(v.values())), *[v[s] for s in seeds]) for k,v in res.items()],
                 columns=["csv","alpha","cap","ftw","tk","tn","mean",*[f"s{s}" for s in seeds]])
print(r.groupby(["csv","ftw"])["mean"].max().round(4).to_string())
print(r.sort_values("mean", ascending=False).head(10).round(4).to_string(index=False))
r.to_csv(OUT/f"eval_sal_{'_'.join(map(str,seeds))}.csv", index=False)
