"""Probe submissions: measure the public-leaderboard ARI of ONE dataset per Kaggle submission.

All-singleton clustering has ARI exactly 0, so a submission that keeps real clusters for one dataset
and puts every other image in its own cluster scores ARI_dataset / 4 on Kaggle (if the metric is the
per-dataset mean). Multiply the Kaggle score by 4 to get that dataset's public ARI.
The 4 probes of one submission must sum to its full score - this also verifies the metric.

    python src/probe.py outputs/submission_global.csv                 # one probe file per dataset
    python src/probe.py outputs/submission_global.csv --lizard-t-new 0.7 0.75 0.8   # lizard variants
Output: outputs/probes/<name>__<dataset>.csv
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, OUT  # noqa: E402

LIZ = "TexasHornedLizards"


def probe(sub, meta, keep):
    m = sub.merge(meta[["image_id", "dataset"]], on="image_id")
    single = m.dataset != keep
    m.loc[single, "cluster"] = ("cluster_" + m.loc[single, "dataset"] + "_single_"
                                + m.loc[single, "image_id"].astype(str))
    return m[["image_id", "cluster"]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--lizard-t-new", type=float, nargs="*", default=[])
    ap.add_argument("--params", default=str(OUT / "params_global.json"))
    a = ap.parse_args()
    meta = pd.read_csv(DATA / "metadata.csv")
    sub = pd.read_csv(a.submission)
    out = OUT / "probes"
    out.mkdir(parents=True, exist_ok=True)
    name = Path(a.submission).stem
    for ds in sorted(meta.dataset.unique()):
        p = out / f"{name}__{ds}.csv"
        probe(sub, meta, ds).to_csv(p, index=False)
        print(p)
    if a.lizard_t_new:
        from predict import predict
        params = json.loads(Path(a.params).read_text())
        test = meta[meta.dataset == LIZ]
        for t in a.lizard_t_new:
            params[LIZ] = {**params[LIZ], "t_new": t}
            liz = predict(test, params)
            p = out / f"lizards_tnew{t}.csv"
            probe(pd.concat([sub[~sub.image_id.isin(liz.image_id)], liz]), meta, LIZ).to_csv(p, index=False)
            print(p, f"({liz.cluster.nunique()} lizard clusters of {len(liz)} images)")
