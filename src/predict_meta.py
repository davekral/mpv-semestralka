"""Stage 2: pair classifier on global similarities + image metadata (date, orientation).

For each dataset a gradient-boosted model predicts P(same individual) for an image pair from
    s_mega, s_miew                 cosine similarities of the global descriptors (flip TTA)
    same_date, log_days            capture date relation (salamander, sea turtle)
    orient_rel                     0 same view, 1 opposite flank (left/right), 2 other different, 3 unknown
It is trained on labelled pairs of the gallery (train split) only, then the probabilities replace the raw
similarity in the stage-1 clustering (gallery anchoring + average-linkage HAC).
Monotone constraints: P(same) never decreases with s_mega / s_miew.

    python src/predict_meta.py --meta data/metadata.csv --out outputs/submission_meta.csv
    python src/predict_meta.py --tune              # writes outputs/params_meta.json (tuning seeds 100..)
    python src/localval.py eval -- python src/predict_meta.py --meta {meta} --out {out}
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, ari, cluster_with_gallery, feats_for, load_meta  # noqa: E402
from predict import predict as predict_global  # noqa: E402

FEATURES = {  # sea-turtle test images have no orientation -> not used for turtles
    "LynxID2025": ["s_mega", "s_miew", "orient_rel"],
    "SalamanderID2025": ["s_mega", "s_miew", "same_date", "log_days", "orient_rel"],
    "SeaTurtleID2022": ["s_mega", "s_miew", "same_date", "log_days"],
}
PARAMS = OUT / "params_meta.json"
K_NEIGH, N_RAND = 50, 20


class Ctx:
    """Per-dataset arrays needed to build pair features."""

    def __init__(self, g):
        self.mega, self.miew = feats_for(g.image_id.values)
        self.Sm, self.Sw = self.mega @ self.mega.T, self.miew @ self.miew.T
        d = pd.to_datetime(g.date.astype(str).str[:10], errors="coerce")
        self.day = np.where(d.isna(), np.nan, (d - pd.Timestamp("2000-01-01")).dt.days.astype(float))
        self.orient = g.orientation.fillna("unknown").astype(str).to_numpy()

    def pair_features(self, a, b, cols):
        f = {"s_mega": self.Sm[a, b], "s_miew": self.Sw[a, b]}
        dd = np.abs(self.day[a] - self.day[b])
        f["same_date"] = np.where(np.isnan(dd), np.nan, (dd == 0).astype(float))
        f["log_days"] = np.log1p(dd)
        oa, ob = self.orient[a], self.orient[b]
        unk = (oa == "unknown") | (ob == "unknown")
        lr = np.isin(oa, ["left", "right"]) & np.isin(ob, ["left", "right"]) & (oa != ob)
        f["orient_rel"] = np.select([unk, oa == ob, lr], [3, 0, 1], 2).astype(float)
        return np.column_stack([f[c] for c in cols])


def train_pairs(ctx, idx, labels, rng):
    """Labelled pairs among `idx`: top-K neighbours by mean similarity + random pairs."""
    S = (ctx.Sm[np.ix_(idx, idx)] + ctx.Sw[np.ix_(idx, idx)]) / 2
    np.fill_diagonal(S, -np.inf)
    k = min(K_NEIGH, len(idx) - 1)
    nb = np.argpartition(-S, k, axis=1)[:, :k]
    a = np.concatenate([np.repeat(np.arange(len(idx)), k), np.repeat(np.arange(len(idx)), N_RAND)])
    b = np.concatenate([nb.ravel(), rng.integers(0, len(idx), len(idx) * N_RAND)])
    keep = a != b
    a, b = np.minimum(a[keep], b[keep]), np.maximum(a[keep], b[keep])
    ab = np.unique(np.column_stack([a, b]), axis=0)
    y = labels[ab[:, 0]] == labels[ab[:, 1]]
    return idx[ab[:, 0]], idx[ab[:, 1]], y


def fit(ctx, cols, gal, labels, seed=0):
    a, b, y = train_pairs(ctx, gal, labels, np.random.default_rng(seed))
    mono = [1 if c.startswith("s_") else 0 for c in cols]
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31,
                                         monotonic_cst=mono, random_state=seed)
    return clf.fit(ctx.pair_features(a, b, cols), y)


def prob_matrix(ctx, clf, cols, q, gal):
    """P(same) for query-query and query-gallery blocks (gallery-gallery is unused -> 0)."""
    n = len(ctx.orient)
    P = np.zeros((n, n), np.float32)
    for rows, other in ((q, q), (q, gal)):
        if not len(other):
            continue
        a = np.repeat(rows, len(other))
        b = np.tile(other, len(rows))
        for s in range(0, len(a), 2_000_000):
            p = clf.predict_proba(ctx.pair_features(a[s:s + 2_000_000], b[s:s + 2_000_000], cols))[:, 1]
            P[a[s:s + 2_000_000], b[s:s + 2_000_000]] = p
    P = np.maximum(P, P.T)
    np.fill_diagonal(P, 1)
    return P


def dataset_probs(g):
    """Fit on the gallery of one dataset and return (P, is_query, gallery labels)."""
    ds = g.dataset.iloc[0]
    cols = FEATURES[ds]
    is_q = (g.split == "test").to_numpy()
    q, gal = np.where(is_q)[0], np.where(~is_q)[0]
    ctx = Ctx(g)
    clf = fit(ctx, cols, gal, g.identity.to_numpy(dtype=object)[gal])
    return prob_matrix(ctx, clf, cols, q, gal), is_q, g.identity.to_numpy(dtype=object)[gal]


def predict(meta, params):
    rows = []
    rest = meta[~meta.dataset.isin(FEATURES)]
    for ds, g in meta[meta.dataset.isin(FEATURES)].groupby("dataset"):
        g = g.reset_index(drop=True)
        if not (g.split == "test").any():
            continue
        P, is_q, glab = dataset_probs(g)
        p = params[ds]
        lab = cluster_with_gallery(P, is_q, glab, p["t_known"], p["t_new"])
        rows += [(i, f"cluster_{ds}_{l}") for i, l in zip(g.image_id[is_q], lab)]
    out = pd.DataFrame(rows, columns=["image_id", "cluster"])
    if len(rest):  # lizards: no labelled pairs -> stage-1 global clustering (params_global.json)
        glob = json.loads((OUT / "params_global.json").read_text())
        out = pd.concat([out, predict_global(rest, glob)])
    return out


def tune(seeds):
    from localval import make_split
    meta = load_meta()
    TK = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.1]
    TN = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    res = []
    for seed in seeds:
        pmeta, sol = make_split(meta, seed)
        truth = sol.set_index("image_id").identity
        for ds, g in pmeta.groupby("dataset"):
            g = g.reset_index(drop=True)
            P, is_q, glab = dataset_probs(g)
            y = truth.loc[g.image_id[is_q]].to_numpy()
            for tk, tn in itertools.product(TK, TN):
                res.append((ds, seed, tk, tn, ari(y, cluster_with_gallery(P, is_q, glab, tk, tn))))
            print(ds, seed, flush=True)
    r = pd.DataFrame(res, columns=["ds", "seed", "t_known", "t_new", "ari"])
    mean = r.groupby(["ds", "t_known", "t_new"]).ari.mean().reset_index()
    params = {}
    for ds, g in mean.groupby("ds"):
        print(g.sort_values("ari").tail(4).round(4).to_string(index=False))
        b = g.loc[g.ari.idxmax()]
        params[ds] = {"t_known": float(b.t_known), "t_new": float(b.t_new), "val_ari": round(float(b.ari), 4)}
    PARAMS.write_text(json.dumps(params, indent=2))
    print(json.dumps(params, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/metadata.csv")
    ap.add_argument("--out", default=str(OUT / "submission_meta.csv"))
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
    a = ap.parse_args()
    if a.tune:
        tune(a.seeds)
    else:
        sub = predict(pd.read_csv(a.meta), json.loads(PARAMS.read_text()))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        sub.to_csv(a.out, index=False)
        print(f"{a.out}: {len(sub)} images, {sub.cluster.nunique()} clusters")
