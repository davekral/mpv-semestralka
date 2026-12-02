"""Salamander pair evaluation of the shape based methods (all spots by shape, k largest spots),
with and without the merge / split morphology. Same 200 pairs as before (seed 0).

Usage: python salamander_shape_eval.py
"""
import pickle
import time
import warnings

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

import patterns
import shape_match
import spot_match
from paths import DATA, OUT

warnings.filterwarnings("ignore")
meta = pd.read_csv(DATA / "metadata.csv")
m = meta[(meta.dataset == "SalamanderID2025") & (meta.split == "train")].reset_index(drop=True)
m["o"] = m.orientation.fillna("?")
rng = np.random.default_rng(0)
g = m.groupby(["identity", "o"]).indices
multi = [k for k, v in g.items() if len(v) > 1]
pairs = [(*rng.choice(g[multi[rng.integers(len(multi))]], 2, replace=False), 1) for _ in range(100)]
for _ in range(100):
    a = rng.integers(len(m))
    o = np.nonzero((m.identity != m.identity[a]).values & (m.o == m.o[a]).values)[0]
    pairs.append((a, rng.choice(o), 0))
y = np.array([p[2] for p in pairs])


def shapes_for(close_r, split_r):
    f = OUT / ("salamander_shapes.pkl" if (close_r, split_r) == (0, 0) else f"salamander_shapes_c{close_r}s{split_r}.pkl")
    cache = pickle.loads(f.read_bytes()) if f.exists() else {}
    t0 = time.time()
    for i in sorted({i for a, b, _ in pairs for i in (a, b)} - set(cache)):
        sp, sh = patterns.salamander(Image.open(DATA / m.path[i]).convert("RGB"), close_r=close_r, split_r=split_r)
        cache[i] = (np.asarray(sp, float).reshape(-1, 4), sh)
    f.write_bytes(pickle.dumps(cache))
    print(f"shapes close={close_r} split={split_r}: {len(cache)} images ({time.time() - t0:.0f} s)", flush=True)
    return cache


def run(name, cache, fn):
    s = np.array([fn(cache[a], cache[b]) for a, b, _ in pairs], float)
    print(f"  {name:52s} AUC={roc_auc_score(y, s):.3f}  pos={s[y == 1].mean():.3f} neg={s[y == 0].mean():.3f}",
          flush=True)


for close_r, split_r in ((0, 0), (2, 4)):
    cache = shapes_for(close_r, split_r)
    run("triangles", cache, lambda A, B: spot_match.match(A[0], B[0])[0])
    run("all spots by shape, IoU>=0.9 + common rotation", cache,
        lambda A, B: shape_match.match(A[1], B[1], iou_thr=0.9))
    for k in (2, 3, 4):
        run(f"top {k}: shape + rotation + triangle of centres", cache, lambda A, B: shape_match.top_k(A[1], B[1], k=k))
    run("top 3: shape only (no rotation / geometry check)", cache,
        lambda A, B: shape_match.top_k(A[1], B[1], use_angle=False, use_geom=False))
    run("top 3: shape + rotation (no geometry)", cache, lambda A, B: shape_match.top_k(A[1], B[1], use_geom=False))
    run("top 3: geom_tol 0.08, angle_tol 20", cache,
        lambda A, B: shape_match.top_k(A[1], B[1], geom_tol=0.08, angle_tol=20))
