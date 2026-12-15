"""Transductive re-ranking of a similarity matrix (all images of one dataset: gallery + queries).

k-reciprocal re-ranking (Zhong et al., CVPR 2017): two images are close if their k-reciprocal neighbourhoods
overlap (Jaccard). Uses the structure of the whole set, which helps when individuals have many images (lynx).
Returns a similarity (1 - final distance), where final = (1 - lam) * jaccard + lam * original distance.
"""
import numpy as np


def k_reciprocal(S, k1=20, k2=6, lam=0.3):
    n = len(S)
    D = np.clip(1.0 - S, 0, None).astype(np.float32)
    D = D / max(D.max(), 1e-6)
    rank = np.argsort(D, axis=1)
    V = np.zeros((n, n), np.float32)
    k1p = k1 + 1
    fwd = rank[:, :k1p]
    for i in range(n):
        f = fwd[i]
        back = fwd[f]                         # neighbours of neighbours
        recip = f[(back == i).any(1)]
        exp = recip
        half = int(np.around(k1 / 2)) + 1
        for c in recip:
            fc = rank[c, :half]
            bc = rank[fc, :half]
            rc = fc[(bc == c).any(1)]
            if len(np.intersect1d(rc, recip)) > 2 / 3 * len(rc):
                exp = np.append(exp, rc)
        exp = np.unique(exp)
        w = np.exp(-D[i, exp])
        V[i, exp] = w / w.sum()
    if k2 > 1:
        V = V[rank[:, :k2]].mean(1)
    # Jaccard distance through sum of min over shared support
    mins = np.zeros((n, n), np.float32)
    for i in range(n):
        nz = np.nonzero(V[i])[0]
        mins[i] = np.minimum(V[i, nz][None, :], V[:, nz]).sum(1)
    jac = 1 - mins / (2 - mins)
    final = (1 - lam) * jac + lam * D
    return 1.0 - final
