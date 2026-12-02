"""Shared utilities: data loading, similarity matrices, validation splits, clustering, ARI."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
DATASETS = ["LynxID2025", "SalamanderID2025", "SeaTurtleID2022", "TexasHornedLizards"]


def load_meta():
    return pd.read_csv(DATA / "metadata.csv")


def load_feats(name, tta=True):
    """L2-normalized global descriptors aligned with metadata rows (orig + optional h-flip TTA)."""
    z = np.load(OUT / f"features_{name}.npz")
    f = z["orig"].astype(np.float32)
    if tta:
        f = f + z["flip"].astype(np.float32)
    return z["image_id"], f / np.linalg.norm(f, axis=1, keepdims=True)


def validation_split(meta_ds, seed, new_frac=0.4, query_frac=0.3):
    """Simulate the test situation on labelled train data of one dataset.

    A fraction of identities is 'new' (all their images go to the query set, no gallery);
    for the remaining 'known' identities a fraction of images is moved to the query set.
    Returns boolean mask (query) aligned with meta_ds.
    """
    rng = np.random.default_rng(seed)
    ids = meta_ds.identity.unique()
    new = set(rng.choice(ids, int(len(ids) * new_frac), replace=False))
    q = np.zeros(len(meta_ds), bool)
    for ident, rows in meta_ds.groupby("identity").indices.items():
        if ident in new:
            q[rows] = True
        elif len(rows) > 1:
            k = max(1, int(round(len(rows) * query_frac)))
            q[rng.choice(rows, k, replace=False)] = True
    return q


def cluster_with_gallery(S, is_query, gallery_labels, t_known, t_new, linkage="average"):
    """Cluster query items given a labelled gallery.

    S: (n, n) similarity of all items (gallery + query) of one dataset.
    1) query -> known identity if max similarity to any gallery image of that identity > t_known
    2) remaining queries: agglomerative clustering (average linkage) with similarity threshold t_new
    Returns list of labels for query items (strings; known identities keep their name).
    """
    q_idx = np.where(is_query)[0]
    g_idx = np.where(~is_query)[0]
    labels = np.empty(len(q_idx), dtype=object)
    unassigned = np.ones(len(q_idx), bool)
    if len(g_idx) and t_known is not None:
        g_lab = np.asarray(gallery_labels)
        uniq, inv = np.unique(g_lab, return_inverse=True)
        Sq = S[np.ix_(q_idx, g_idx)]
        best = np.full((len(q_idx), len(uniq)), -np.inf)
        np.maximum.at(best.T, inv, Sq.T)
        b = best.argmax(1)
        ok = best[np.arange(len(q_idx)), b] > t_known
        labels[ok] = uniq[b[ok]]
        unassigned = ~ok
    u = q_idx[unassigned]
    if len(u):
        cl = agglomerative(S[np.ix_(u, u)], t_new, linkage)
        labels[unassigned] = [f"new_{c}" for c in cl]
    return labels


def agglomerative(S, thr, linkage="average"):
    """Agglomerative clustering on a similarity matrix, stop when best link < thr."""
    from scipy.cluster.hierarchy import fcluster, linkage as sp_linkage
    from scipy.spatial.distance import squareform

    n = len(S)
    if n == 1:
        return np.zeros(1, int)
    D = 1.0 - (S + S.T) / 2
    np.fill_diagonal(D, 0)
    Z = sp_linkage(squareform(np.clip(D, 0, None), checks=False), method=linkage)
    return fcluster(Z, t=1.0 - thr, criterion="distance")


def ari(true, pred):
    return adjusted_rand_score(true, pred)
