"""Kaggle-style scoring of a submission (image_id, cluster) against a solution (image_id, identity, dataset).

Competition metric (AnimalCLEF 2026): ARI computed separately for each dataset, final score = mean.
`global` = one ARI over all images together (printed only to compare, in case the course
leaderboard computes it that way; check against a submission you already know the Kaggle score of).

    python src/score.py outputs/val/sub_s0.csv --solution data/val/solution_s0.csv
    python src/score.py submission.csv --check          # format check of a real Kaggle submission
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_rand_score

DATA = Path(__file__).resolve().parents[1] / "data"


def score(sub, sol):
    sub = sub.drop_duplicates("image_id")
    m = sol.merge(sub[["image_id", "cluster"]], on="image_id", how="left")
    missing = m.cluster.isna().sum()
    if missing:
        print(f"WARNING: {missing} images without a cluster -> each gets its own singleton", file=sys.stderr)
        m.loc[m.cluster.isna(), "cluster"] = [f"__missing_{i}" for i in range(missing)]
    m["cluster"] = m.cluster.astype(str)
    per = {ds: adjusted_rand_score(g.identity, g.cluster) for ds, g in m.groupby("dataset")}
    glob = adjusted_rand_score(m.dataset + "/" + m.identity, m.dataset + "/" + m.cluster)
    return {"per_dataset": per, "mean": sum(per.values()) / len(per), "global": glob}


def check(sub):
    """Validate a submission for the real Kaggle test set against sample_submission.csv."""
    sample = pd.read_csv(DATA / "sample_submission.csv")
    meta = pd.read_csv(DATA / "metadata.csv")
    ok = True
    if list(sub.columns) != list(sample.columns):
        print("columns", list(sub.columns), "expected", list(sample.columns)); ok = False
    if sub.image_id.duplicated().any():
        print("duplicate image_id:", sub.image_id[sub.image_id.duplicated()].head().tolist()); ok = False
    miss = set(sample.image_id) - set(sub.image_id)
    extra = set(sub.image_id) - set(sample.image_id)
    if miss or extra:
        print(f"missing {len(miss)} / extra {len(extra)} image_ids"); ok = False
    m = sub.merge(meta[["image_id", "dataset"]], on="image_id")
    bad = ~m.apply(lambda r: str(r.cluster).startswith(f"cluster_{r.dataset}_"), axis=1)
    if bad.any():
        print(f"{bad.sum()} cluster names do not start with cluster_<dataset>_, e.g.",
              m.cluster[bad].head(3).tolist()); ok = False
    shared = m.groupby("cluster").dataset.nunique()
    if (shared > 1).any():
        print(f"{(shared > 1).sum()} clusters span several datasets (prefix cluster names by dataset)"); ok = False
    print(m.groupby("dataset").agg(images=("image_id", "size"), clusters=("cluster", "nunique")).to_string())
    print("OK" if ok else "PROBLEMS FOUND")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--solution")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    s = pd.read_csv(a.submission)
    if a.check:
        sys.exit(0 if check(s) else 1)
    r = score(s, pd.read_csv(a.solution))
    for ds, v in r["per_dataset"].items():
        print(f"{ds:20s} {v:.4f}")
    print(f"{'mean':20s} {r['mean']:.4f}\n{'global':20s} {r['global']:.4f}")
