import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "src")
from common import OUT, DATA, ari, agglomerative, agglomerative_capped
from predict import dataset_similarity
ds = "SeaTurtleID2022"; seeds = [int(x) for x in sys.argv[1].split(",")]
base = json.load(open(OUT/"params_best.json"))[ds]
rows = []
for s in seeds:
    pm = pd.read_csv(DATA/"val"/f"meta_s{s}.csv"); sol = pd.read_csv(DATA/"val"/f"solution_s{s}.csv")
    g = pm[pm.dataset==ds].reset_index(drop=True); q=(g.split=="test").values
    y = sol.set_index("image_id").identity.loc[g.image_id[q]].values
    for ftw in [0, 0.5]:
        p = dict(base)
        if ftw: p.update(ft=f"{ds}_s{s}.npz", ft_w=ftw)
        S = dataset_similarity(g, p)[np.ix_(q, q)]
        for tn in np.round(np.arange(0.0, 0.4, 0.05), 3):
            rows.append((s, ftw, tn, "hac", ari(y, agglomerative(S, tn))))
            for cap in [5]:
                rows.append((s, ftw, tn, f"cap{cap}", ari(y, agglomerative_capped(S, tn, cap))))
    print("seed", s, flush=True)
r = pd.DataFrame(rows, columns=["seed","ftw","tn","method","ari"])
t = r.pivot_table(index=["ftw","tn"], columns="method", values="ari")
print(t.round(4).to_string())
r.to_csv(OUT/"ft"/f"turtle_cap_{'_'.join(map(str,seeds))}.csv", index=False)
