"""Spot matching in canonical torso coordinates (keypoints -> straightened torso -> spots), lynx side views.

Score of a pair = number of one-to-one spot correspondences consistent with a small residual similarity
transform (the canonical alignment is approximate, RANSAC absorbs the remaining shift / scale).
Also: per-individual reference = canonical spots of all gallery images of that side, compared with the query.

Usage: python canon_match.py [--n 300]
"""
import argparse
import pickle
import time

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree
from skimage.measure import ransac
from skimage.transform import SimilarityTransform

import canonical
import keypoints as kpm
import spots
from paths import DATA, OUT


SHAPE_COLS = ["area", "elongation", "orient", "leak"]  # columns 3.. of the canonical array (with shapes)


def canonical_shape_features(T, shapes):
    """Shape of each spot in body terms: area / torso area, elongation, major-axis angle relative to the
    shoulder->hip axis (deg, in the u-v frame), leak flag. NaN where the spot could not be segmented."""
    f = np.full((len(shapes), 4), np.nan)
    for k, sh in enumerate(shapes):
        if sh:
            ax = np.array(sh["axis"])
            rel = np.degrees(np.arctan2(ax @ T.n, ax @ T.e))
            f[k] = [sh["area"] / (T.L * T.height), sh["elongation"], (rel + 90) % 180 - 90, float(sh["leak"])]
    return f


def canonical_spots(im, shapes=False):
    """Canonical (u, v, contrast[, area, elongation, orient, leak]) of the spots on the torso, or None if the
    torso could not be aligned."""
    kp, sc = kpm.detect(im)
    T = canonical.Torso(np.asarray(im.convert("L")), kp, sc)
    if not T.ok:
        return None
    found = spots.detect(im)
    sp = np.array(found).reshape(-1, 4)
    uv, ok = T.to_uv(sp[:, :2])
    out = np.c_[uv, sp[:, 3]]
    if shapes:
        out = np.c_[out, canonical_shape_features(T, spots.spot_shapes(im, found))]
    return out[ok]


def shape_compatible(fa, fb, area_tol=2.0, elong_tol=1.6, orient_tol=35.0, min_elong=1.5):
    """Boolean per candidate pair: similar relative area, elongation and (for elongated spots) direction.
    Spots without a usable shape (not segmented / leaked) are not filtered."""
    ok = np.ones(len(fa), bool)
    usable = ~np.isnan(fa[:, 0]) & ~np.isnan(fb[:, 0]) & (fa[:, 3] == 0) & (fb[:, 3] == 0)
    ok &= ~usable | (np.abs(np.log(fa[:, 0] / fb[:, 0])) <= np.log(area_tol))
    ok &= ~usable | (np.abs(np.log(fa[:, 1] / fb[:, 1])) <= np.log(elong_tol))
    both_long = usable & (fa[:, 1] >= min_elong) & (fb[:, 1] >= min_elong)
    dang = np.abs((fa[:, 2] - fb[:, 2] + 90) % 180 - 90)
    ok &= ~both_long | (dang <= orient_tol)
    return ok


def score(a, b, radius=0.12, thr=0.03, n_spots=80, seed=0, return_pairs=False, shape=None):
    """a, b: (n, 3) canonical spots (or (n, 7) with shape features). Returns number of consistent one-to-one
    correspondences (and with return_pairs also the matched (index in a, index in b) pairs).
    shape: None, or dict of shape_compatible() tolerances -> candidate pairs must have similar spot shapes."""
    none = (0, np.zeros((0, 2), int)) if return_pairs else 0
    if a is None or b is None or len(a) < 3 or len(b) < 3:
        return none
    ia = np.argsort(-a[:, 2])[:n_spots]
    ib = np.argsort(-b[:, 2])[:n_spots]
    A, B = a[ia, :2], b[ib, :2]
    cand = cKDTree(B).query_ball_point(A, radius)  # already roughly aligned: only nearby spots can match
    pairs = np.array([(i, j) for i, js in enumerate(cand) for j in js]).reshape(-1, 2)
    if shape is not None and len(pairs) and a.shape[1] >= 7 and b.shape[1] >= 7:
        pairs = pairs[shape_compatible(a[ia[pairs[:, 0]], 3:7], b[ib[pairs[:, 1]], 3:7], **shape)]
    if len(pairs) < 3:
        return none
    try:
        _, inl = ransac((A[pairs[:, 0]], B[pairs[:, 1]]), SimilarityTransform, min_samples=3,
                        residual_threshold=thr, max_trials=300, rng=np.random.default_rng(seed))
    except Exception:
        return none
    if inl is None:
        return none
    ip = pairs[inl]
    if not return_pairs:
        return min(len(np.unique(ip[:, 0])), len(np.unique(ip[:, 1])))
    ip = ip[np.unique(ip[:, 0], return_index=True)[1]]
    ip = ip[np.unique(ip[:, 1], return_index=True)[1]]
    return len(ip), np.c_[ia[ip[:, 0]], ib[ip[:, 1]]]


if __name__ == "__main__":
    import warnings

    from sklearn.metrics import roc_auc_score

    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--shapes", action="store_true", help="also segment spot shapes and compare with/without them")
    args = ap.parse_args()

    meta = pd.read_csv(DATA / "metadata.csv")
    m = meta[(meta.dataset == "LynxID2025") & (meta.split == "train") & meta.orientation.isin(["left", "right"])]
    m = m.reset_index(drop=True)
    rng = np.random.default_rng(0)
    groups = m.groupby(["identity", "orientation"]).indices
    multi = [k for k, v in groups.items() if len(v) > 1]
    pairs = []
    for _ in range(args.n // 2):  # positives: same individual, same side
        pairs.append((*rng.choice(groups[multi[rng.integers(len(multi))]], 2, replace=False), 1))
    for _ in range(args.n - args.n // 2):  # negatives: other individual, same side
        a = rng.integers(len(m))
        other = np.nonzero((m.identity != m.identity[a]).values & (m.orientation == m.orientation[a]).values)[0]
        pairs.append((a, rng.choice(other), 0))

    cache_f = OUT / f"canon_{'shapes' if args.shapes else 'spots'}_LynxID2025.pkl"
    cache = pickle.loads(cache_f.read_bytes()) if cache_f.exists() else {}
    need = sorted({int(m.image_id[i]) for a, b, _ in pairs for i in (a, b)} - set(cache))
    t0 = time.time()
    for k, iid in enumerate(need):
        cache[iid] = canonical_spots(Image.open(DATA / m.path[m.image_id == iid].iloc[0]).convert("RGB"), args.shapes)
        if k % 50 == 0:
            print("images", k, len(need), round(time.time() - t0), "s", flush=True)
            cache_f.write_bytes(pickle.dumps(cache))
    cache_f.write_bytes(pickle.dumps(cache))

    variants = {"position only": {}}
    if args.shapes:
        variants.update({
            "+ shape (default)": {"shape": {}},
            "+ shape strict": {"shape": {"area_tol": 1.5, "elong_tol": 1.3, "orient_tol": 20}},
            "+ shape loose": {"shape": {"area_tol": 3.0, "elong_tol": 2.0, "orient_tol": 50}},
            "+ shape, radius 0.2": {"shape": {}, "radius": 0.2},
        })
    fail = sum(v is None for v in cache.values())
    print(f"\ntorso alignment failed on {fail} / {len(cache)} images")
    for name, kw in variants.items():
        r = pd.DataFrame([(y, score(cache[int(m.image_id[a])], cache[int(m.image_id[b])], **kw),
                           cache[int(m.image_id[a])] is not None and cache[int(m.image_id[b])] is not None)
                          for a, b, y in pairs], columns=["y", "score", "aligned"])
        ra = r[r.aligned]
        print(f"{name:22s} pairs both aligned: {len(ra)} (pos {(ra.y == 1).sum()}, neg {(ra.y == 0).sum()})  "
              f"AUC={roc_auc_score(ra.y, ra.score):.3f}  mean score pos={ra[ra.y == 1].score.mean():.1f}"
              f" neg={ra[ra.y == 0].score.mean():.1f}   AUC all (failed=0)={roc_auc_score(r.y, r.score):.3f}")
