"""Pattern matching for salamanders (yellow spots) and sea turtles (head scales) on labelled pairs.

Positives: same individual, same orientation; negatives: other individual, same orientation.
Score = number of RANSAC-consistent correspondences from triangle matching (spot_match.match),
with / without the shape filter. Usage: python pattern_eval.py [--n 200]
"""
import argparse
import pickle
import time
import warnings

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

import patterns
import spot_match
from paths import DATA, OUT

DATASETS = {"SalamanderID2025": patterns.salamander, "SeaTurtleID2022": patterns.turtle}
VARIANTS = {
    "similarity": {},
    "affine": {"model": "affine"},
    "similarity + shape": {"area_tol": 2.0, "elong_tol": 1.6},
    "affine + shape": {"model": "affine", "area_tol": 2.0, "elong_tol": 1.6},
    "similarity + shape strict": {"area_tol": 1.5, "elong_tol": 1.3},
}

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    meta = pd.read_csv(DATA / "metadata.csv")
    for ds, detector in DATASETS.items():
        m = meta[(meta.dataset == ds) & (meta.split == "train")].reset_index(drop=True)
        m["orient"] = m.orientation.fillna("?")
        rng = np.random.default_rng(0)
        groups = m.groupby(["identity", "orient"]).indices
        multi = [k for k, v in groups.items() if len(v) > 1]
        pairs = [(*rng.choice(groups[multi[rng.integers(len(multi))]], 2, replace=False), 1) for _ in range(args.n // 2)]
        for _ in range(args.n - args.n // 2):
            a = rng.integers(len(m))
            other = np.nonzero((m.identity != m.identity[a]).values & (m.orient == m.orient[a]).values)[0]
            pairs.append((a, rng.choice(other), 0))

        cache_f = OUT / f"patterns_{ds}.pkl"
        cache = pickle.loads(cache_f.read_bytes()) if cache_f.exists() else {}
        need = sorted({int(m.image_id[i]) for a, b, _ in pairs for i in (a, b)} - set(cache))
        t0 = time.time()
        for k, iid in enumerate(need):
            sp, sh = detector(Image.open(DATA / m.path[m.image_id == iid].iloc[0]).convert("RGB"))
            cache[iid] = (np.array(sp).reshape(-1, 4), spot_match.shape_features(sh))
            if k % 100 == 0:
                print(ds, "images", k, len(need), round(time.time() - t0), "s", flush=True)
        cache_f.write_bytes(pickle.dumps(cache))

        n_el = [len(v[0]) for v in cache.values()]
        print(f"\n{ds}: {len(pairs)} pairs, elements per image median {np.median(n_el):.0f}, "
              f"images with < 4 elements: {np.mean(np.array(n_el) < 4):.0%}")
        for name, kw in VARIANTS.items():
            scores = []
            for a, b, y in pairs:
                (pa, fa), (pb, fb) = cache[int(m.image_id[a])], cache[int(m.image_id[b])]
                scores.append(spot_match.match(pa, pb, fa=fa, fb=fb, **kw)[0])
            s, y = np.array(scores), np.array([p[2] for p in pairs])
            print(f"  {name:26s} AUC={roc_auc_score(y, s):.3f}   mean score pos={s[y == 1].mean():.1f} "
                  f"neg={s[y == 0].mean():.1f}", flush=True)
