"""Alternative clustering schemes for lynx on the current similarity (tuning seeds)."""
import sys, json, itertools, numpy as np, pandas as pd
sys.path.insert(0, "src")
from common import OUT, DATA, ari, cluster_with_gallery, agglomerative
from predict import dataset_similarity
ds = sys.argv[1] if len(sys.argv) > 1 else "LynxID2025"; seeds=[100,101,102]
p = json.load(open(OUT/"params_best.json"))[ds]
cache=[]
for s in seeds:
    pm = pd.read_csv(DATA/"val"/f"meta_s{s}.csv"); sol = pd.read_csv(DATA/"val"/f"solution_s{s}.csv")
    g = pm[pm.dataset==ds].reset_index(drop=True); q=(g.split=="test").values
    y = sol.set_index("image_id").identity.loc[g.image_id[q]].values
    cache.append((g,q,y,dataset_similarity(g,p)))

def topk_assign(S, q, gl, tk, tn, k=3, link="average"):
    qi=np.where(q)[0]; gi=np.where(~q)[0]; uniq, inv = np.unique(gl, return_inverse=True)
    Sq=S[np.ix_(qi,gi)]; sc=np.full((len(qi),len(uniq)),-9.0)
    for c in range(len(uniq)):
        cols=Sq[:,inv==c]; kk=min(k,cols.shape[1]); sc[:,c]=np.sort(cols,1)[:,-kk:].mean(1)
    b=sc.argmax(1); ok=sc[np.arange(len(qi)),b]>tk
    lab=np.empty(len(qi),object); lab[ok]=uniq[b[ok]]
    u=np.where(~ok)[0]
    if len(u): lab[~ok]=["n%d"%c for c in agglomerative(S[np.ix_(qi[u],qi[u])],tn,link)]
    return lab

def joint_hac(S, q, gl, tn, link="average"):
    """HAC over gallery + queries together; gallery images bridge query clusters."""
    cl = agglomerative(S, tn, link)
    return cl[q]

def cluster_then_assign(S, q, gl, tk, tn, link="average"):
    qi=np.where(q)[0]; gi=np.where(~q)[0]; uniq, inv = np.unique(gl, return_inverse=True)
    cl = agglomerative(S[np.ix_(qi,qi)], tn, link)
    lab=np.array(["n%d"%c for c in cl],object)
    Sq=S[np.ix_(qi,gi)]
    for c in np.unique(cl):
        m=cl==c
        # mean over cluster members of max sim to each identity
        best=np.full(len(uniq),-9.0); np.maximum.at(best, inv, -9)  # init
        per=np.stack([Sq[m][:,inv==u].max(1) for u in range(len(uniq))],1)  # members x ids
        sc=per.mean(0); b=sc.argmax()
        if sc[b]>tk: lab[m]=uniq[b]
    return lab

TN=list(np.round(np.arange(0.2,0.9,0.05),2)); TK=[0.5,0.6,0.7,0.8,0.9,1.0,1.1,9]
def report(name, fn, grid):
    res={}
    for args in grid:
        res[args]=[ari(y, fn(S,q,g.identity.values[~q],*args)) for g,q,y,S in cache]
    a,v=max(res.items(), key=lambda kv: np.mean(kv[1]))
    print(f"{name:35s} {np.mean(v):.4f} {np.round(v,3)} {a}", flush=True)
report("baseline max", lambda S,q,gl,tk,tn: cluster_with_gallery(S,q,gl,tk,tn), list(itertools.product(TK,TN)))
for k in [3,5]:
    report(f"top{k} mean assign", lambda S,q,gl,tk,tn,k=k: topk_assign(S,q,gl,tk,tn,k), list(itertools.product(TK,TN)))
for link in ["average","weighted"]:
    report(f"joint HAC {link}", lambda S,q,gl,tn,link=link: joint_hac(S,q,gl,tn,link), [(t,) for t in TN])
report("cluster then assign", cluster_then_assign, list(itertools.product(TK,TN)))
