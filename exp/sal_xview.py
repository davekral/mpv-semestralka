"""Feasibility: can local matching link the two salamander views (top = whole body, right = head detail)?
Positive cross-view pairs vs negatives, RootSIFT on yellow-spot mask at several resolutions, RANSAC inliers."""
import sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import DATA, load_meta
from salamander_local import yellow_mask
from sklearn.metrics import roc_auc_score

def feats(path, max_side, nkp):
    bgr = cv2.imdecode(np.fromfile(DATA / path, np.uint8), cv2.IMREAD_COLOR)
    s = max_side / max(bgr.shape[:2])
    if s < 1: bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    kp, d = cv2.SIFT_create(nfeatures=nkp).detectAndCompute(gray, yellow_mask(bgr))
    if d is None: return np.zeros((0,2),np.float32), np.zeros((0,128),np.float32), max(bgr.shape[:2])
    d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-7)); d /= np.linalg.norm(d,axis=1,keepdims=True)+1e-7
    return np.float32([k.pt for k in kp]), d.astype(np.float32), max(bgr.shape[:2])

def inliers(fa, fb, ratio=0.85, thr=0.015, model="sim"):
    xa, da, sa = fa; xb, db, sb = fb
    if len(da) < 3 or len(db) < 3: return 0
    S = da @ db.T; j = S.argmax(1); i2 = S.argmax(0); srt = np.sort(S, 1)
    d1, d2 = np.sqrt(np.clip(2-2*srt[:,-1],0,None)), np.sqrt(np.clip(2-2*srt[:,-2],0,None))
    keep = (i2[j] == np.arange(len(da))) & (d1 < ratio*d2)
    if keep.sum() < 4: return 0
    pa, pb = xa[keep], xb[j[keep]]
    if model == "sim":
        M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=thr*sb, maxIters=2000)
    elif model == "aff":
        M, inl = cv2.estimateAffine2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=thr*sb, maxIters=2000)
    else:
        M, inl = cv2.findHomography(pa, pb, cv2.RANSAC, thr*sb, maxIters=2000)
    return 0 if inl is None else int(inl.sum())

if __name__ == "__main__":
    meta = load_meta(); t = meta[(meta.dataset=="SalamanderID2025")&(meta.split=="train")].reset_index(drop=True)
    rng = np.random.default_rng(0)
    R = t[t.orientation=="right"]; T = t[t.orientation=="top"]
    pos = [(a,b) for a in R.index for b in T.index if t.identity[a]==t.identity[b]]
    pos = [pos[i] for i in rng.choice(len(pos), 150, replace=False)]
    neg = []
    while len(neg) < 300:
        a, b = rng.choice(R.index), rng.choice(T.index)
        if t.identity[a] != t.identity[b]: neg.append((a,b))
    need = sorted({i for p in pos+neg for i in p})
    for side, nkp in [(768,512),(1536,2048),(2400,4096)]:
        t0=time.time(); F = {i: feats(t.path[i], side, nkp) for i in need}
        for model in ["sim","aff"]:
            sp = np.array([inliers(F[a],F[b],model=model) for a,b in pos]); sn = np.array([inliers(F[a],F[b],model=model) for a,b in neg])
            y = np.r_[np.ones(len(sp)),np.zeros(len(sn))]; s=np.r_[sp,sn]
            print(side,nkp,model,"AUC %.3f"%roc_auc_score(y,s),"pos med",np.median(sp),"p90",np.percentile(sp,90),
                  "neg max",sn.max(),"p99",np.percentile(sn,99),"pos>neg_max %.2f"%(sp>sn.max()).mean(), "%ds"%(time.time()-t0), flush=True)
