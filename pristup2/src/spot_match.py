"""Geometric spot-pattern matching (Groth-style triangle matching + RANSAC), uses only spot positions.

1. take the N most contrasted spots of each image
2. triangles from every spot and pairs of its k nearest neighbours; a triangle is described by
   (b/c, a/c) of its sorted side lengths + handedness -> invariant to translation, rotation, scale
3. similar triangles of A and B vote for point correspondences (vertices ordered by opposite side length)
4. RANSAC fits a similarity / affine transform on the voted correspondences; score = number of inliers

Usage (evaluation on labelled lynx pairs): python spot_match.py [--n 200]
"""
import argparse
import itertools
import pickle

import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import ransac
from skimage.transform import AffineTransform, SimilarityTransform


def triangles(pts, k=6):
    """Returns invariants (m, 2), handedness (m,) and vertex indices (m, 3) ordered by opposite side length."""
    if len(pts) < 3:
        return np.zeros((0, 2)), np.zeros(0), np.zeros((0, 3), int)
    _, nn = cKDTree(pts).query(pts, min(k + 1, len(pts)))
    tris = {tuple(sorted((i, a, b))) for i, row in enumerate(nn) for a, b in itertools.combinations(row[1:], 2)}
    tris = np.array(sorted(tris))
    P = pts[tris]                                                      # (m, 3, 2)
    side = np.linalg.norm(P[:, [1, 2, 0]] - P[:, [2, 0, 1]], axis=2)    # side opposite to vertex 0, 1, 2
    order = np.argsort(side, axis=1)                                   # vertices by opposite side: short..long
    side = np.take_along_axis(side, order, 1)
    verts = np.take_along_axis(tris, order, 1)
    ok = side[:, 0] > 1e-6
    inv = np.stack([side[:, 1] / side[:, 2], side[:, 0] / side[:, 2]], 1)
    Q = pts[verts]
    hand = np.sign(np.cross(Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]))
    # very elongated triangles are unstable, too regular ones are ambiguous
    ok &= (inv[:, 1] > 0.15) & (inv[:, 0] < 0.97)
    return inv[ok], hand[ok], verts[ok]


def shape_features(shapes):
    """(n, 2) scale-free shape of each element: area / median area of the image's elements, elongation.
    NaN where there is no usable shape (not segmented / leaked)."""
    f = np.full((len(shapes), 2), np.nan)
    for k, sh in enumerate(shapes):
        if sh and not sh["leak"]:
            f[k] = [sh["area"], sh["elongation"]]
    if np.isfinite(f[:, 0]).any():
        f[:, 0] /= np.nanmedian(f[:, 0])
    return f


def match(pa, pb, n_spots=60, k=6, eps=0.015, thr=0.03, model="similarity", mirror=False, min_votes=2, seed=0,
          fa=None, fb=None, area_tol=None, elong_tol=None):
    """pa, pb: (n, 2+) arrays of x, y[, r, strength] sorted however.

    Returns (n_inliers, inlier index pairs (q, 2) into pa / pb). thr = RANSAC residual as a fraction of the
    pattern size. With fa / fb (shape_features) and area_tol / elong_tol, a vote for a correspondence only
    counts if the two elements have a similar relative area / elongation.
    """
    def top(p):
        p = np.asarray(p, float)
        if p.ndim != 2 or not len(p):
            return np.zeros((0, 2)), np.zeros(0, int)
        idx = np.argsort(-p[:, 3]) if p.shape[1] > 3 else np.arange(len(p))
        return p[idx[:n_spots], :2], idx[:n_spots]

    (A, ia_orig), (B, ib_orig) = top(pa), top(pb)
    if len(A) < 4 or len(B) < 4:
        return 0, np.zeros((0, 2), int)
    shape_ok = None
    if fa is not None and fb is not None and (area_tol or elong_tol):
        FA, FB = np.asarray(fa)[ia_orig], np.asarray(fb)[ib_orig]

        def shape_ok(x, y):
            a, b = FA[x], FB[y]
            if np.isnan(a[0]) or np.isnan(b[0]):
                return True  # no usable shape -> do not filter
            if area_tol and abs(np.log(a[0] / b[0])) > np.log(area_tol):
                return False
            return not (elong_tol and abs(np.log(a[1] / b[1])) > np.log(elong_tol))
    ia, ha, va = triangles(A, k)
    ib, hb, vb = triangles(B, k)
    if not len(ia) or not len(ib):
        return 0, np.zeros((0, 2), int)
    tree = cKDTree(ib)
    votes = {}
    for t, cand in enumerate(tree.query_ball_point(ia, eps)):
        for u in cand:
            if not mirror and ha[t] != hb[u]:
                continue
            for x, y in zip(va[t], vb[u]):
                if shape_ok is None or shape_ok(x, y):
                    votes[(x, y)] = votes.get((x, y), 0) + 1
    if len(votes) < 3:
        return 0, np.zeros((0, 2), int)
    # loose triangle tolerance makes almost every A x B pair get some votes, so RANSAC would drown in outliers:
    # keep a one-to-one assignment, greedily by number of votes, supported by at least min_votes triangles
    used_a, used_b, pairs = set(), set(), []
    for (x, y), v in sorted(votes.items(), key=lambda kv: -kv[1]):
        if v < min_votes:
            break
        if x not in used_a and y not in used_b:
            used_a.add(x)
            used_b.add(y)
            pairs.append((x, y))
    if len(pairs) < 3:
        return 0, np.zeros((0, 2), int)
    pairs = np.array(pairs)
    src, dst = A[pairs[:, 0]], B[pairs[:, 1]]
    size = np.sqrt(np.prod(np.ptp(B, 0)) + 1e-9)
    Model = SimilarityTransform if model == "similarity" else AffineTransform
    rng = np.random.default_rng(seed)
    try:
        _, inl = ransac((src, dst), Model, min_samples=3, residual_threshold=thr * size, max_trials=500, rng=rng)
    except Exception:
        return 0, np.zeros((0, 2), int)
    if inl is None:
        return 0, np.zeros((0, 2), int)
    ip = pairs[inl]
    # one-to-one: count every spot of A and of B at most once
    _, ua = np.unique(ip[:, 0], return_index=True)
    ip = ip[ua]
    _, ub = np.unique(ip[:, 1], return_index=True)
    ip = ip[ub]
    return len(ip), np.c_[ia_orig[ip[:, 0]], ib_orig[ip[:, 1]]]


if __name__ == "__main__":
    import time

    import pandas as pd
    from PIL import Image
    from sklearn.metrics import roc_auc_score

    import spots
    from paths import DATA, OUT
    from vlm_eval import sample_pairs

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="number of pairs (half positive)")
    ap.add_argument("--dataset", default="LynxID2025")
    args = ap.parse_args()

    meta = pd.read_csv(DATA / "metadata.csv")
    m = meta[(meta.dataset == args.dataset) & (meta.split == "train")].reset_index(drop=True)
    pairs = sample_pairs(m, args.n, np.random.default_rng(1))

    cache_f = OUT / f"spots_{args.dataset}.pkl"
    cache = pickle.loads(cache_f.read_bytes()) if cache_f.exists() else {}
    need = sorted({int(m.image_id[i]) for a, b, _ in pairs for i in (a, b)} - set(cache))
    t0 = time.time()
    for k, iid in enumerate(need):
        cache[iid] = np.array(spots.detect(Image.open(DATA / m.path[m.image_id == iid].iloc[0]).convert("RGB")))
        if k % 50 == 0:
            print("detect", k, len(need), round(time.time() - t0), flush=True)
    cache_f.write_bytes(pickle.dumps(cache))

    rows = []
    for a, b, y in pairs:
        ra, rb = m.loc[a], m.loc[b]
        sa, sb = cache[int(ra.image_id)], cache[int(rb.image_id)]
        row = {"y": y, "same_orient": ra.orientation == rb.orientation}
        for name, kw in {"sim": {}, "sim_mirror": {"mirror": True}, "affine": {"model": "affine"}}.items():
            row[name] = match(sa, sb, **kw)[0]
        rows.append(row)
    r = pd.DataFrame(rows)
    print(f"\n{args.dataset}: {len(r)} pairs, positives with the same orientation: "
          f"{(r.same_orient & (r.y == 1)).sum()} / {(r.y == 1).sum()}")
    for name in ("sim", "sim_mirror", "affine"):
        so = r[r.same_orient | (r.y == 0)]
        print(f"{name:11s} AUC all={roc_auc_score(r.y, r[name]):.3f}  same-orientation positives only="
              f"{roc_auc_score(so.y, so[name]):.3f}   mean inliers pos={r[r.y == 1][name].mean():.1f} "
              f"neg={r[r.y == 0][name].mean():.1f}")
