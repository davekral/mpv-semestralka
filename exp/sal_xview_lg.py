"""Cross-view salamander pairs with learned matchers (ALIKED / DISK / SuperPoint + LightGlue), 4 rotations of b."""
import sys, time
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, load_meta
from salamander_local import yellow_mask
from sklearn.metrics import roc_auc_score
from lightglue import ALIKED, DISK, SuperPoint, LightGlue
from lightglue.utils import numpy_image_to_torch
import importlib.util
spec = importlib.util.spec_from_file_location("x", Path(__file__).resolve().parent/"sal_xview.py")

meta = load_meta(); t = meta[(meta.dataset=="SalamanderID2025")&(meta.split=="train")].reset_index(drop=True)
rng = np.random.default_rng(0)
R = t[t.orientation=="right"]; T = t[t.orientation=="top"]
pos = [(a,b) for a in R.index for b in T.index if t.identity[a]==t.identity[b]]
pos = [pos[i] for i in rng.choice(len(pos), 150, replace=False)]
neg = []
while len(neg) < 300:
    a, b = rng.choice(R.index), rng.choice(T.index)
    if t.identity[a] != t.identity[b]: neg.append((a,b))
# also same-view top-top positives/negatives for reference
TT = [(a,b) for a in T.index for b in T.index if a<b and t.identity[a]==t.identity[b]]
TT = [TT[i] for i in rng.choice(len(TT), 150, replace=False)]
TTn = []
while len(TTn) < 300:
    a, b = rng.choice(T.index), rng.choice(T.index)
    if t.identity[a] != t.identity[b]: TTn.append((a,b))

def load(path, side, mask):
    bgr = cv2.imdecode(np.fromfile(DATA / path, np.uint8), cv2.IMREAD_COLOR)
    s = side / max(bgr.shape[:2])
    bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if mask:
        m = cv2.dilate(yellow_mask(bgr), np.ones((25,25),np.uint8)); bgr = bgr * (m[...,None]>0)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

@torch.no_grad()
def run(name, Ext, side, mask, nkp=2048):
    ext = Ext(max_num_keypoints=nkp).eval().cuda(); lg = LightGlue(features=name).eval().cuda()
    need = sorted({i for p in pos+neg+TT+TTn for i in p}); F = {}
    for i in need:
        im = load(t.path[i], side, mask)
        F[i] = [ext.extract(numpy_image_to_torch(np.ascontiguousarray(np.rot90(im, k))).cuda()) for k in range(4)]
    def score(a, b):
        best = 0
        for k in range(4):
            out = lg({"image0": F[a][0], "image1": F[b][k]}); m = out["matches"][0]
            if len(m) < 8: continue
            pa = F[a][0]["keypoints"][0][m[:,0]].cpu().numpy(); pb = F[b][k]["keypoints"][0][m[:,1]].cpu().numpy()
            try:
                _, msk = cv2.findFundamentalMat(pa, pb, cv2.USAC_MAGSAC, 3.0, 0.999, 2000)
                best = max(best, 0 if msk is None else int(msk.sum()))
            except cv2.error: pass
        return best
    for nm, P, N in [("cross", pos, neg), ("toptop", TT, TTn)]:
        sp = np.array([score(a,b) for a,b in P]); sn = np.array([score(a,b) for a,b in N])
        y = np.r_[np.ones(len(sp)),np.zeros(len(sn))]
        print(name, side, "mask" if mask else "nomask", nm, "AUC %.3f"%roc_auc_score(y,np.r_[sp,sn]), "pos med", np.median(sp),
              "neg p99", np.percentile(sn,99), "neg max", sn.max(), "pos>negmax %.2f"%(sp>sn.max()).mean(), flush=True)

t0=time.time()
for name, Ext in [("aliked", ALIKED), ("disk", DISK), ("superpoint", SuperPoint)]:
    for side, mask in [(1024, True), (1024, False)]:
        run(name, Ext, side, mask); print(round(time.time()-t0), "s", flush=True)
