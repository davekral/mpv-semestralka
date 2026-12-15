import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "src")
from common import OUT, ari, cluster_with_gallery, load_meta, agglomerative
from localval import make_split
from predict import dataset_similarity
params = json.load(open(OUT/"params_best.json")); meta = load_meta()
ds="LynxID2025"; p=params[ds]
for s in [0,1,2]:
    pm, sol = make_split(meta, s)
    g = pm[pm.dataset==ds].reset_index(drop=True); q=(g.split=="test").values
    y = sol.set_index("image_id").identity.loc[g.image_id[q]].values
    S = dataset_similarity(g, p)
    lab = cluster_with_gallery(S, q, g.identity.values[~q], p["t_known"], p["t_new"])
    known = set(g.identity[~q]); isk = np.array([v in known for v in y])
    ak = np.array([not str(l).startswith("new_") for l in lab])
    print(f"seed {s}: queries {len(y)}, of known ids {isk.sum()}; assigned known {ak.sum()} correct {(lab[ak]==y[ak]).mean():.3f}; known-id queries left unassigned {(isk&~ak).sum()}")
    # cluster sizes truth
    print("  true sizes", sorted(pd.Series(y).value_counts().values, reverse=True)[:15])
    # oracle t_new and t_known
    best = max(((ari(y, cluster_with_gallery(S,q,g.identity.values[~q],tk,tn)),tk,tn) for tk in [0.7,0.8,0.9,1.0,1.2,9] for tn in np.arange(0.2,0.8,0.05)))
    print("  oracle", best)
    # oracle: perfect known assignment, HAC for rest
    lab2 = lab.copy(); lab2[isk] = y[isk]
    sub = ~isk; Sq = S[np.ix_(q,q)][np.ix_(sub,sub)]
    for tn in [0.3,0.35,0.4,0.5]:
        lab2[sub] = ["n%d"%c for c in agglomerative(Sq, tn)]
        print("   perfect-known + HAC new t_new", tn, "ARI %.3f"%ari(y, lab2), "new-only ARI %.3f"%ari(y[sub], lab2[sub]))
