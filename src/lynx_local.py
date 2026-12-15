"""Local matching for lynxes: ALIKED keypoints + LightGlue on MiewID top-K candidates (all lynx images).

Lynx images are segmented (black background), so keypoints land on the animal. Camera-trap poses vary a lot,
therefore a learned matcher (LightGlue) is used instead of SIFT ratio matching.
Candidates: for every image its TOPK nearest neighbours by MiewID among all lynx images (train + test), so
the same table serves the real test and every local pseudo-test split.
Output: outputs/lynx_local_pairs.csv  (a, b, n_matches, n50, n80, inliers)
  n50 / n80 = LightGlue matches with confidence > 0.5 / 0.8, inliers = RANSAC fundamental-matrix inliers.

    .venv/Scripts/python src/lynx_local.py
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from lightglue import ALIKED, LightGlue
from lightglue.utils import numpy_image_to_torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, OUT, feats_for, load_meta  # noqa: E402

TOPK, MAX_SIDE, NKP = 50, 768, 1024


def load(path):
    bgr = cv2.imdecode(np.fromfile(DATA / path, np.uint8), cv2.IMREAD_COLOR)
    s = MAX_SIDE / max(bgr.shape[:2])  # some crops are up to ~5800 px: downscale before torch conversion
    if s < 1:
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@torch.no_grad()
def main():
    meta = load_meta()
    g = meta[meta.dataset == "LynxID2025"].reset_index(drop=True)
    _, miew = feats_for(g.image_id.values)
    S = miew @ miew.T
    np.fill_diagonal(S, -9)
    nb = np.argsort(-S, 1)[:, :TOPK]
    pairs = sorted({(min(i, j), max(i, j)) for i in range(len(g)) for j in nb[i]})
    print("pairs", len(pairs), flush=True)

    ext = ALIKED(max_num_keypoints=NKP, detection_threshold=0.01, resize=MAX_SIDE).eval().cuda()
    lg = LightGlue(features="aliked").eval().cuda()
    t0 = time.time()
    feats = []
    for k, p in enumerate(g.path):
        f = ext.extract(numpy_image_to_torch(load(p)).cuda())
        feats.append({kk: v.half() if v.dtype == torch.float32 else v for kk, v in f.items()})
        if k % 500 == 0:
            print("extract", k, len(g), round(time.time() - t0), flush=True)

    rows = []
    for k, (i, j) in enumerate(pairs):
        fa = {kk: v.float() if v.dtype == torch.float16 else v for kk, v in feats[i].items()}
        fb = {kk: v.float() if v.dtype == torch.float16 else v for kk, v in feats[j].items()}
        out = lg({"image0": fa, "image1": fb})
        m = out["matches"][0]
        sc = out["scores"][0].float().cpu().numpy()
        inl = 0
        if len(m) >= 8:
            pa = fa["keypoints"][0][m[:, 0]].cpu().numpy()
            pb = fb["keypoints"][0][m[:, 1]].cpu().numpy()
            try:
                _, mask = cv2.findFundamentalMat(pa, pb, cv2.USAC_MAGSAC, 3.0, 0.999, 2000)
                inl = 0 if mask is None else int(mask.sum())
            except cv2.error:  # degenerate configuration
                inl = 0
        rows.append((g.image_id[i], g.image_id[j], len(sc), int((sc > 0.5).sum()), int((sc > 0.8).sum()), inl))
        if k % 10000 == 0:
            print("match", k, len(pairs), round(time.time() - t0), flush=True)
    pd.DataFrame(rows, columns=["a", "b", "n_matches", "n50", "n80", "inliers"]).to_csv(
        OUT / "lynx_local_pairs.csv", index=False)
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
