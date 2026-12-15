"""Local pattern matching for salamanders: RootSIFT on the yellow spots, all same-view pairs on GPU, RANSAC.

1. extract: per image RootSIFT keypoints restricted to a dilated yellow-spot mask (hand / ground ignored),
   up to NKP strongest, image resized to MAX_SIDE. SIFT is rotation invariant -> arbitrary in-plane rotation is fine.
2. match: for every pair with the same orientation (top-top, right-right) count mutual-nearest-neighbour
   matches passing Lowe's ratio test - batched on the GPU (~1.4 M pairs).
3. verify: for the TOPK candidates of each image (by putative count) fit a similarity transform with RANSAC;
   score = number of inliers.
Output: outputs/sal_local_pairs.csv  (a, b image_id with a < b, putative, inliers)

    .venv/Scripts/python src/salamander_local.py
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, OUT, load_meta  # noqa: E402

MAX_SIDE, NKP, RATIO, TOPK, THR = 768, 512, 0.85, 30, 0.015


def yellow_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (12, 90, 70), (40, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.dilate(m, np.ones((15, 15), np.uint8))


def extract(path, sift=None):
    sift = sift or cv2.SIFT_create(nfeatures=NKP)
    bgr = cv2.imdecode(np.fromfile(DATA / path, np.uint8), cv2.IMREAD_COLOR)  # non-ASCII path safe
    s = MAX_SIDE / max(bgr.shape[:2])
    if s < 1:
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    kp, d = sift.detectAndCompute(gray, yellow_mask(bgr))
    xy = np.zeros((NKP, 2), np.float32)
    desc = np.zeros((NKP, 128), np.float32)
    n = 0
    if d is not None and len(kp):
        order = np.argsort([-k.response for k in kp])[:NKP]
        d = d[order]
        d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-7))  # RootSIFT
        n = len(order)
        xy[:n] = [kp[i].pt for i in order]
        desc[:n] = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-7)
    return xy, desc, n, max(bgr.shape[:2])


@torch.no_grad()
def putative_counts(desc, nkp, chunk=64):
    """Mutual-NN + ratio-test match counts for all pairs of one view group; returns (n, n) int matrix."""
    D = torch.from_numpy(desc).cuda().half()                           # n, K, 128
    valid = torch.arange(NKP, device="cuda")[None] < torch.from_numpy(nkp).cuda()[:, None]
    n = len(desc)
    C = np.zeros((n, n), np.int32)
    for i in range(n):
        for s in range(0, n, chunk):
            Sb = torch.einsum("kd,nld->nkl", D[i], D[s:s + chunk]).float()   # c, K, K
            Sb[:, ~valid[i], :] = -2
            Sb = Sb.masked_fill(~valid[s:s + chunk, None, :], -2)
            top2 = Sb.topk(2, dim=2)
            dist = torch.sqrt(torch.clamp(2 - 2 * top2.values, min=0))     # descriptor distances
            ratio_ok = dist[..., 0] < RATIO * dist[..., 1]
            nn12 = top2.indices[..., 0]                                     # c, K
            nn21 = Sb.argmax(dim=1)                                         # c, K (for each l, best k)
            mutual = torch.gather(nn21, 1, nn12) == torch.arange(NKP, device="cuda")[None]
            ok = ratio_ok & mutual & valid[i][None] & (top2.values[..., 0] > -1)
            C[i, s:s + chunk] = ok.sum(1).cpu().numpy()
        if i % 200 == 0:
            print("  match", i, n, flush=True)
    np.fill_diagonal(C, 0)
    return C


def ransac_inliers(xa, da, na, sa, xb, db, nb, sb):
    if na < 3 or nb < 3:
        return 0
    S = da[:na] @ db[:nb].T
    j = S.argmax(1)
    i2 = S.argmax(0)
    srt = np.sort(S, 1)
    d1, d2 = np.sqrt(np.clip(2 - 2 * srt[:, -1], 0, None)), np.sqrt(np.clip(2 - 2 * srt[:, -2], 0, None))
    keep = (i2[j] == np.arange(na)) & (d1 < RATIO * d2)
    if keep.sum() < 3:
        return 0
    pa, pb = xa[:na][keep], xb[:nb][j[keep]]
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=THR * sb,
                                         maxIters=500, confidence=0.99)
    return 0 if inl is None else int(inl.sum())


def main():
    global MAX_SIDE, NKP, THR, TOPK
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", type=int, default=MAX_SIDE)
    ap.add_argument("--nkp", type=int, default=NKP)
    ap.add_argument("--thr", type=float, default=THR)
    ap.add_argument("--topk", type=int, default=TOPK)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    MAX_SIDE, NKP, THR, TOPK = args.side, args.nkp, args.thr, args.topk
    meta = load_meta()
    g = meta[meta.dataset == "SalamanderID2025"].reset_index(drop=True)
    t0 = time.time()
    cache = OUT / f"sal_sift{args.suffix}.npz"
    if cache.exists():  # keypoints already extracted (memory-lean float16 descriptors)
        z = np.load(cache)
        assert (z["image_id"] == g.image_id.values).all()
        xy, desc, nkp, side = z["xy"], z["desc"], z["nkp"], z["side"]
    else:
        feats = [extract(p) for p in g.path]
        print("extracted", len(feats), round(time.time() - t0), "s; median keypoints",
              np.median([f[2] for f in feats]), flush=True)
        xy = np.stack([f[0] for f in feats])
        desc = np.stack([f[1].astype(np.float16) for f in feats])
        nkp = np.array([f[2] for f in feats])
        side = np.array([f[3] for f in feats])
        del feats
        np.savez_compressed(cache, image_id=g.image_id.values, xy=xy, desc=desc, nkp=nkp, side=side)
    rows = []
    for view, idx in g.groupby(g.orientation.fillna("unknown")).indices.items():
        if len(idx) < 2:
            continue
        print(view, len(idx), flush=True)
        C = putative_counts(desc[idx], nkp[idx])
        cand = set()
        for i in range(len(idx)):
            for j in np.argsort(-C[i])[:TOPK]:
                if C[i, j] > 0:
                    cand.add((min(i, j), max(i, j)))
        for k, (i, j) in enumerate(sorted(cand)):
            a, b = idx[i], idx[j]
            inl = ransac_inliers(xy[a], desc[a].astype(np.float32), nkp[a], side[a], xy[b], desc[b].astype(np.float32), nkp[b], side[b])
            rows.append((g.image_id[a], g.image_id[b], int(C[i, j]), inl))
        print(view, "verified", len(cand), round(time.time() - t0), "s", flush=True)
    pd.DataFrame(rows, columns=["a", "b", "putative", "inliers"]).to_csv(OUT / f"sal_local_pairs{args.suffix}.csv", index=False)
    print("done", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
