"""Local pattern matching for Texas horned lizards (ventral spots), no labels available.

Photos: belly up, head up, lizard held in a hand over a whiteboard. Keypoints must come from the belly only:
the same researcher's hand is in almost every photo and its skin texture would match across individuals.
Belly mask = low-saturation pixels (belly is whitish-grey with dark spots) that are textured (whiteboard is
smooth), morphologically closed so the dark spots are inside, largest component near the image centre.
Then RootSIFT, all pairs mutual-NN + ratio on GPU, RANSAC similarity on the TOPK candidates per image.
Output: outputs/liz_local_pairs.csv (a, b, putative, inliers)

    .venv/Scripts/python src/lizard_local.py            # all pairs
    .venv/Scripts/python src/lizard_local.py --show 6   # save mask / keypoint previews to outputs/liz_preview.jpg
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import salamander_local as SL  # noqa: E402
from common import DATA, OUT, load_meta  # noqa: E402

MAX_SIDE, NKP = 1024, 1024


def load(path):
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(DATA / path)).convert("RGB")
    s = MAX_SIDE / max(im.size)
    if s < 1:
        im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.LANCZOS)
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def belly_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mu = cv2.blur(gray, (9, 9))
    std = np.sqrt(np.clip(cv2.blur(gray * gray, (9, 9)) - mu * mu, 0, None))
    light = (s < 70) & (v > 90) & (std > 5)                     # pale, textured (not whiteboard)
    m = light.astype(np.uint8) * 255
    k = max(9, MAX_SIDE // 40) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return m
    H, W = m.shape
    # biggest component, penalised by distance from the image centre
    score = stats[1:, cv2.CC_STAT_AREA] / (1 + 4 * np.hypot((cent[1:, 0] - W / 2) / W, (cent[1:, 1] - H / 2) / H))
    keep = 1 + int(np.argmax(score))
    return (lab == keep).astype(np.uint8) * 255


def extract(path, sift=cv2.SIFT_create(nfeatures=NKP)):
    bgr = load(path)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    mask = belly_mask(bgr)
    kp, d = sift.detectAndCompute(gray, mask)
    xy = np.zeros((NKP, 2), np.float32)
    desc = np.zeros((NKP, 128), np.float32)
    n = 0
    if d is not None and len(kp):
        order = np.argsort([-k.response for k in kp])[:NKP]
        d = np.sqrt(d[order] / (d[order].sum(1, keepdims=True) + 1e-7))
        n = len(order)
        xy[:n] = [kp[i].pt for i in order]
        desc[:n] = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-7)
    return xy, desc, n, max(bgr.shape[:2]), bgr, mask


def show(paths, out):
    tiles = []
    for p in paths:
        xy, _, n, _, bgr, mask = extract(p)
        vis = bgr.copy()
        vis[mask == 0] = (vis[mask == 0] * 0.3).astype(np.uint8)
        for x, y in xy[:n]:
            cv2.circle(vis, (int(x), int(y)), 3, (0, 0, 255), -1)
        tiles.append(cv2.resize(vis, (300, 400)))
    cv2.imencode(".jpg", np.hstack(tiles))[1].tofile(str(out))


def main():
    meta = load_meta()
    g = meta[meta.dataset == "TexasHornedLizards"].reset_index(drop=True)
    t0 = time.time()
    feats = [extract(p)[:4] for p in g.path]
    print("extracted", len(feats), round(time.time() - t0), "s; median keypoints", np.median([f[2] for f in feats]))
    xy = np.stack([f[0] for f in feats])
    desc = np.stack([f[1] for f in feats])
    nkp = np.array([f[2] for f in feats])
    side = np.array([f[3] for f in feats])
    SL.NKP = NKP
    C = SL.putative_counts(desc, nkp)
    rows = []
    n = len(g)
    for i in range(n):
        for j in range(i + 1, n):  # only 274 images -> verify every pair
            inl = SL.ransac_inliers(xy[i], desc[i], nkp[i], side[i], xy[j], desc[j], nkp[j], side[j])
            rows.append((g.image_id[i], g.image_id[j], int(C[i, j]), inl))
    pd.DataFrame(rows, columns=["a", "b", "putative", "inliers"]).to_csv(OUT / "liz_local_pairs.csv", index=False)
    print("done", len(rows), "pairs", round(time.time() - t0), "s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args()
    if a.show:
        m = load_meta()
        show(m[m.dataset == "TexasHornedLizards"].sample(a.show, random_state=2).path, OUT / "liz_preview.jpg")
    else:
        main()
