import sys, json, itertools, numpy as np, pandas as pd
sys.path.insert(0, "src")
from common import OUT, ari, cluster_with_gallery, load_meta
from localval import make_split
from predict import dataset_similarity
from rerank import k_reciprocal
ds = sys.argv[1]; seeds = [int(x) for x in sys.argv[2].split(",")]
params = json.load(open(OUT/"params_best.json")); meta = load_meta(); p = params[ds]
cache = []
for s in seeds:
    pm, sol = make_split(meta, s); g = pm[pm.dataset==ds].reset_index(drop=True); q=(g.split=="test").values
    y = sol.set_index("image_id").identity.loc[g.image_id[q]].values
    cache.append((g, q, y, dataset_similarity(g, p)))
TK = [0.5,0.6,0.7,0.8,0.9,1.0,1.2,9]; TN = list(np.round(np.arange(0.1,1.0,0.05),2))
def evaluate(tf, name):
    res = {}
    for k,(g,q,y,S) in enumerate(cache):
        S2 = tf(S)
        for tk,tn in itertools.product(TK,TN):
            res.setdefault((tk,tn),[]).append(ari(y, cluster_with_gallery(S2,q,g.identity.values[~q],tk,tn)))
    (tk,tn), v = max(res.items(), key=lambda kv: np.mean(kv[1]))
    print(f"{name:40s} best mean {np.mean(v):.4f} {np.round(v,3)} tk {tk} tn {tn}", flush=True)
evaluate(lambda S: S, "baseline")
for k1,k2,lam in itertools.product([10,20,30],[1,6],[0.0,0.3,0.6]):
    evaluate(lambda S: k_reciprocal(S,k1,k2,lam), f"krecip k1={k1} k2={k2} lam={lam}")
