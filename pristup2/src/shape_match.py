"""Spot-by-spot matching purely by spot shape, trying rotations of each spot around its centre.

Every spot outline is centred on its centroid and scaled to unit area (shape only, size-free), rasterised
on a small grid. A spot of A is rotated in `step`-degree steps and compared with every spot of B by IoU;
the best rotation gives the similarity of the two spots. Optionally the matches must agree on one common
rotation (and size ratio): the whole photo is rotated, not each spot on its own, so true correspondences
share the angle while accidental look-alikes do not.
"""
import itertools

import numpy as np
from skimage.draw import polygon as draw_polygon
from skimage.transform import SimilarityTransform

GRID = 48          # raster size
EXTENT = 2.2       # grid covers [-EXTENT, EXTENT] in units of sqrt(area)


def _normalised(contour, with_centre=False):
    """Contour -> points centred on the polygon centroid, scaled to unit area; plus the area (px^2)
    (and the centroid in image pixels)."""
    p = np.asarray(contour, float)
    x, y = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = cross.sum() / 2
    if abs(area) < 1e-6:
        return (None, 0.0, None) if with_centre else (None, 0.0)
    c = np.array([((x + x1) * cross).sum(), ((y + y1) * cross).sum()]) / (6 * area)
    q = (p - c) / np.sqrt(abs(area))
    return (q, abs(area), c) if with_centre else (q, abs(area))


def _raster(q, angle_deg=0.0):
    th = np.radians(angle_deg)
    rot = q @ np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
    pix = (rot + EXTENT) / (2 * EXTENT) * GRID
    m = np.zeros((GRID, GRID), bool)
    rr, cc = draw_polygon(pix[:, 1], pix[:, 0], (GRID, GRID))
    m[rr, cc] = True
    return m


def prepare(shapes, min_area=0.0):
    """Usable spots of one image: list of (index, normalised points, area, centroid)."""
    out = []
    for k, sh in enumerate(shapes or []):
        if not sh or sh.get("leak") or len(sh["contour"]) < 4 or sh["area"] < min_area:
            continue
        q, area, c = _normalised(sh["contour"], with_centre=True)
        if q is not None:
            out.append((k, q, area, c))
    return out


def similarity(pa, pb, step=10):
    """IoU of every A spot (rotated) with every B spot: best IoU (nA, nB) and its rotation angle (deg)."""
    angles = np.arange(0, 360, step)
    A = np.array([[_raster(p[1], a) for a in angles] for p in pa], np.float32).reshape(len(pa), len(angles), -1)
    B = np.array([_raster(p[1]) for p in pb], np.float32).reshape(len(pb), -1)
    inter = np.einsum("rap,bp->rab", A, B)                       # (nA, angles, nB)
    union = A.sum(2)[:, :, None] + B.sum(1)[None, None, :] - inter
    iou = inter / np.maximum(union, 1)
    best = iou.argmax(1)                                          # (nA, nB)
    return np.take_along_axis(iou, best[:, None, :], 1)[:, 0], angles[best]


def match(shapes_a, shapes_b, min_area=0.0, iou_thr=0.7, step=10, consistent=True, angle_tol=25.0,
          scale_tol=1.6, return_detail=False):
    """Score = number of one-to-one spot correspondences with shape IoU >= iou_thr (and, with `consistent`,
    agreeing on one rotation within angle_tol and one size ratio within scale_tol x).
    Detail: list of (index in A, index in B, IoU, angle, size ratio)."""
    pa, pb = prepare(shapes_a, min_area), prepare(shapes_b, min_area)
    if not pa or not pb:
        return (0, []) if return_detail else 0
    iou, ang = similarity(pa, pb, step)
    ratio = np.sqrt(np.array([p[2] for p in pb])[None, :] / np.array([p[2] for p in pa])[:, None])
    cand = np.argwhere(iou >= iou_thr)
    if not len(cand):
        return (0, []) if return_detail else 0

    def one_to_one(c):
        used_a, used_b, out = set(), set(), []
        for i, j in sorted(c, key=lambda ij: -iou[ij[0], ij[1]]):
            if i not in used_a and j not in used_b:
                used_a.add(i)
                used_b.add(j)
                out.append((i, j))
        return out

    if consistent and len(cand) > 1:
        # every candidate proposes (angle, size ratio); keep the proposal most other candidates agree with
        best = []
        for i0, j0 in cand:
            da = np.abs((ang[cand[:, 0], cand[:, 1]] - ang[i0, j0] + 180) % 360 - 180)
            ds = np.abs(np.log(ratio[cand[:, 0], cand[:, 1]] / ratio[i0, j0]))
            agree = cand[(da <= angle_tol) & (ds <= np.log(scale_tol))]
            m = one_to_one(agree)
            if len(m) > len(best) or (len(m) == len(best) and
                                      sum(iou[i, j] for i, j in m) > sum(iou[i, j] for i, j in best)):
                best = m
        pairs = best
    else:
        pairs = one_to_one(cand)
    if not return_detail:
        return len(pairs)
    return len(pairs), [(pa[i][0], pb[j][0], float(iou[i, j]), float(ang[i, j]), float(ratio[i, j]))
                        for i, j in pairs]


def _angle_diff(a, b):
    return (a - b + 180) % 360 - 180


def top_k(shapes_a, shapes_b, k=3, step=10, use_angle=True, angle_tol=30.0, use_geom=True, geom_tol=0.15,
          min_area=0.0, return_detail=False):
    """Compare only the k largest spots of A and B.

    Every assignment of A's top spots to B's top spots is tried; its score is the mean shape IoU (best rotation
    of each spot), multiplied by
      exp(-(rotation spread / angle_tol)^2)            all spots should be rotated by one common angle,
      exp(-(triangle residual / geom_tol)^2)            the spot centres must fit one similarity transform
         * exp(-(transform angle vs spot angle / angle_tol)^2)   whose rotation agrees with the spots'.
    Returns the best score in [0, 1] (and detail: matches (iA, iB, IoU, angle, size ratio) + the factors)."""
    pa = sorted(prepare(shapes_a, min_area), key=lambda p: -p[2])[:k]
    pb = sorted(prepare(shapes_b, min_area), key=lambda p: -p[2])[:k]
    n = min(len(pa), len(pb))
    if n < 1:
        return (0.0, {"matches": []}) if return_detail else 0.0
    iou, ang = similarity(pa, pb, step)
    ratio = np.sqrt(np.array([p[2] for p in pb])[None, :] / np.array([p[2] for p in pa])[:, None])
    ca, cb = np.array([p[3] for p in pa]), np.array([p[3] for p in pb])
    best = (-1.0, None)
    for ia in itertools.combinations(range(len(pa)), n):
        for ib in itertools.permutations(range(len(pb)), n):
            pairs = list(zip(ia, ib))
            ious = np.array([iou[i, j] for i, j in pairs])
            angs = np.array([ang[i, j] for i, j in pairs], float)
            mean_ang = np.degrees(np.angle(np.exp(1j * np.radians(angs)).mean()))
            spread = float(np.abs(_angle_diff(angs, mean_ang)).max())
            f_angle = np.exp(-(spread / angle_tol) ** 2) if use_angle else 1.0
            f_geom, resid, geom_angle = 1.0, None, None
            if use_geom and n >= 3:
                t = SimilarityTransform()
                src, dst = ca[list(ia)], cb[list(ib)]
                if t.estimate(src, dst):
                    size = np.sqrt(np.ptp(dst, 0).prod() + np.ptp(dst, 0).max() ** 2) + 1e-9
                    resid = float(np.sqrt(((t(src) - dst) ** 2).sum(1).mean()) / size)
                    geom_angle = float(np.degrees(t.rotation))
                    f_geom = np.exp(-(resid / geom_tol) ** 2) * \
                        np.exp(-(_angle_diff(geom_angle, mean_ang) / angle_tol) ** 2)
                else:
                    f_geom = 0.0
            score = float(ious.mean() * f_angle * f_geom)
            if score > best[0]:
                best = (score, {"pairs": pairs, "ious": ious, "angs": angs, "spread": spread, "resid": resid,
                                "geom_angle": geom_angle, "f_angle": float(f_angle), "f_geom": float(f_geom),
                                "mean_iou": float(ious.mean())})
    score, d = best
    if not return_detail:
        return score
    d["matches"] = [(pa[i][0], pb[j][0], float(iou[i, j]), float(ang[i, j]), float(ratio[i, j])) for i, j in d["pairs"]]
    return score, d


def overlay_polygons(shape_a, shape_b, angle):
    """For drawing: A's normalised outline rotated by `angle` and B's normalised outline (unit-area units)."""
    qa, _ = _normalised(shape_a["contour"])
    qb, _ = _normalised(shape_b["contour"])
    th = np.radians(angle)
    rot = qa @ np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
    return np.round(rot, 3).tolist(), np.round(qb, 3).tolist()
