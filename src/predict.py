"""Stage 1 pipeline: global descriptors (MegaDescriptor + MiewID) -> gallery matching + agglomerative clustering.

Reads any metadata file in the data/metadata.csv format and writes a Kaggle submission:
    python src/predict.py --meta data/metadata.csv --out outputs/submission.csv        # real test
    python src/predict.py --meta data/val/meta_s0.csv --out outputs/val/sub_s0.csv     # local pseudo-test
Per-dataset parameters come from outputs/params_global.json (written by tune_global.py).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, agglomerative_capped, cluster_with_gallery, feats_for  # noqa: E402

DEFAULT = {"w": 0.5, "t_known": 0.7, "t_new": 0.6}


def similarity(image_ids, w, tta=True):
    mega, miew = feats_for(image_ids, tta=tta)
    return w * mega @ mega.T + (1 - w) * miew @ miew.T


def meta_relations(g):
    """Pairwise metadata relations of one dataset: same capture date, opposite flank (left vs right)."""
    d = pd.to_datetime(g.date.astype(str).str[:10], errors="coerce").to_numpy()
    same_date = (d[:, None] == d[None, :]) & ~pd.isna(d)[:, None]
    o = g.orientation.fillna("unknown").astype(str).to_numpy()
    lr = np.isin(o, ["left", "right"])
    opposite = lr[:, None] & lr[None, :] & (o[:, None] != o[None, :])
    return same_date, opposite


def adjust(S, g, p):
    """Metadata as a similarity correction: + date_bonus for the same day, - flank_penalty for left vs right."""
    if not (p.get("date_bonus") or p.get("flank_penalty")):
        return S
    same_date, opposite = meta_relations(g)
    return S + p.get("date_bonus", 0) * same_date - p.get("flank_penalty", 0) * opposite


def local_matrix(image_ids, csv, cap, col="inliers", _cache={}):
    """Dense matrix of verified local matches (column `col`, e.g. RANSAC inliers, / cap, clipped to 1); 0 for
    pairs not verified."""
    if csv not in _cache:
        t = pd.read_csv(OUT / csv)
        _cache[csv] = t
    t = _cache[csv]
    pos = pd.Series(np.arange(len(image_ids)), index=np.asarray(image_ids))
    t = t[t.a.isin(pos.index) & t.b.isin(pos.index)]
    L = np.zeros((len(image_ids), len(image_ids)), np.float32)
    ia, ib = pos.loc[t.a].values, pos.loc[t.b].values
    v = np.clip(t[col].values / cap, 0, 1)
    L[ia, ib] = v
    L[ib, ia] = v
    return L


def ft_feats(image_ids, fname, _cache={}):
    """Embeddings of a fine-tuned backbone (finetune.py -> outputs/ft/<fname>), orig + flip, L2-normalized."""
    if fname not in _cache:
        z = np.load(OUT / "ft" / fname)
        f = z["orig"].astype(np.float32) + z["flip"].astype(np.float32)
        _cache[fname] = (pd.Series(np.arange(len(f)), index=z["image_id"]), f / np.linalg.norm(f, axis=1, keepdims=True))
    pos, f = _cache[fname]
    return f[pos.loc[np.asarray(image_ids)].values]


def dataset_similarity(g, p, tta=True):
    """Per-dataset similarity: global descriptors (or rotation-invariant MiewID, or a fine-tuned backbone mixed
    in with weight ft_w) + metadata + local matches."""
    if p.get("sim") == "rot_miew":
        from salamander_feats import salamander_sim
        S = salamander_sim(g.image_id.values)
    else:
        S = similarity(g.image_id.values, p["w"], tta)
    if p.get("ft"):
        f = ft_feats(g.image_id.values, p["ft"])
        S = (1 - p.get("ft_w", 1.0)) * S + p.get("ft_w", 1.0) * (f @ f.T)
    S = adjust(S, g, p)
    if p.get("local_alpha"):
        S = S + p["local_alpha"] * local_matrix(g.image_id.values, p["local_csv"], p["local_cap"],
                                                p.get("local_col", "inliers"))
    return S


def predict(meta, params, tta=True):
    rows = []
    for ds, g in meta.groupby("dataset"):
        is_q = (g.split == "test").values
        if not is_q.any():
            continue
        p = {**DEFAULT, **params.get(ds, {})}
        if p.get("method") == "local_cc":
            # identities = connected components of verified local matches (no labels needed, e.g. lizards)
            from scipy.sparse.csgraph import connected_components
            A = local_matrix(g.image_id.values, p["local_csv"], 1e6) * 1e6 >= p["min_inliers"]
            _, lab = connected_components(A[np.ix_(is_q, is_q)], directed=False)
            rows += [(i, f"cluster_{ds}_cc{l}") for i, l in zip(g.image_id.values[is_q], lab)]
            continue
        S = dataset_similarity(g, p, tta)
        if p.get("cap"):
            # known cluster size (sea turtles: exactly 5 test images per individual) -> size-capped HAC over
            # the test images only (no gallery anchoring: test dates never match train dates)
            cl = agglomerative_capped(S[np.ix_(is_q, is_q)], p["t_new"], p["cap"])
            rows += [(i, f"cluster_{ds}_cap{c}") for i, c in zip(g.image_id.values[is_q], cl)]
            continue
        has_gallery = (~is_q).any()
        lab = cluster_with_gallery(S, is_q, g.identity.values[~is_q],
                                   p["t_known"] if has_gallery else None, p["t_new"])
        rows += [(i, f"cluster_{ds}_{l}") for i, l in zip(g.image_id.values[is_q], lab)]
    return pd.DataFrame(rows, columns=["image_id", "cluster"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/metadata.csv")
    ap.add_argument("--out", default=str(OUT / "submission.csv"))
    ap.add_argument("--params", default=str(OUT / "params_global.json"))
    ap.add_argument("--notta", action="store_true")
    a = ap.parse_args()
    params = json.loads(Path(a.params).read_text()) if Path(a.params).exists() else {}
    sub = predict(pd.read_csv(a.meta), params, tta=not a.notta)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(a.out, index=False)
    print(f"{a.out}: {len(sub)} images, {sub.cluster.nunique()} clusters")
