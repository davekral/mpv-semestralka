"""Same-view salamander pairs (top-top, right-right): which SIFT setting separates positives from negatives best?"""
import sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_meta
from sal_xview import feats, inliers
cv2.setNumThreads(4)
meta = load_meta(); t = meta[(meta.dataset=="SalamanderID2025")&(meta.split=="train")].reset_index(drop=True)
rng = np.random.default_rng(1)
for view in ["top", "right"]:
    V = t[t.orientation==view].index.values
    P = [(a,b) for a in V for b in V if a<b and t.identity[a]==t.identity[b]]
    P = [P[i] for i in rng.choice(len(P), 200, replace=False)]
    N = []
    while len(N) < 1000:
        a, b = rng.choice(V, 2, replace=False)
        if t.identity[a] != t.identity[b]: N.append((a,b))
    need = sorted({i for p in P+N for i in p})
    for side, nkp in [(768,512),(1024,1024),(1536,2048)]:
        t0=time.time(); F = {i: feats(t.path[i], side, nkp) for i in need}
        for model, thr in [("sim",0.015),("sim",0.03),("aff",0.015),("hom",0.02)]:
            sp = np.array([inliers(F[a],F[b],model=model,thr=thr) for a,b in P]); sn = np.array([inliers(F[a],F[b],model=model,thr=thr) for a,b in N])
            print(view, side, nkp, model, thr, "pos med", np.median(sp), "neg p99.9", np.percentile(sn,99.9), "neg max", sn.max(),
                  "recall@>negmax %.2f"%(sp>sn.max()).mean(), "recall@>=15 %.2f"%(sp>=15).mean(), "fp@>=15", (sn>=15).sum(), "%ds"%(time.time()-t0), flush=True)
