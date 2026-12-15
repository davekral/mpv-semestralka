"""Local validation that mimics the Kaggle test set, so you don't burn the 5 daily submissions.

Idea: from the labelled *train* part of each dataset we cut a pseudo-test set with the same
structure as the real test set (known vs. new identities, images per identity), hide its labels and
write a metadata file in exactly the same format as data/metadata.csv. Any pipeline that reads
metadata.csv and writes a Kaggle submission can therefore run on it unchanged:

    python src/localval.py make                      # writes data/val/meta_s<seed>.csv + solution_s<seed>.csv
    python src/localval.py eval -- python src/predict.py --meta {meta} --out {out}
    python src/score.py outputs/val/sub_s0.csv --solution data/val/solution_s0.csv

Real test structure (AnimalCLEF 2026 overview, Table 1):
    Lynx        946 images,  41 identities: 19 known (in train), 22 new
    Salamander  689 images, 538 identities: 479 known, 59 new
    SeaTurtle   500 images, 100 identities: 50 known, 50 new, 5 images each
    Lizards     274 images, 217 identities, all new, no train data -> cannot be validated locally
"""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, OUT, load_meta  # noqa: E402
from score import score  # noqa: E402

VAL = DATA / "val"
SEEDS = [0, 1, 2, 3, 4]

# new: fraction of train identities that become unseen individuals (all their images -> pseudo-test)
# known: fraction of the remaining identities (with >= 2 images) that also appear in pseudo-test
# k_known: how many of a known identity's images move to pseudo-test (float = fraction, int = count)
# k_new: images taken from a new identity (None = all); the rest of that identity is dropped entirely
# temporal: pseudo-test images come from the identity's latest dates and the gallery keeps only strictly
# older dates (at least gap_days before the query). Needed for sea turtles: real test is 2023-24, train 2010-22 (no shared dates); a random
# split put same-day photos into the gallery for ~49 % of queries and overestimated turtle ARI.
SPEC = {
    "LynxID2025": dict(new=22 / 99, known=19 / 77, k_known=0.5, k_new=None),
    "SalamanderID2025": dict(new=59 / 646, known=0.82, k_known=0.3, k_new=None),
    "SeaTurtleID2022": dict(new=50, known=50, k_known=5, k_new=5, temporal=True, gap_days=365),
}


# Calibration to the Kaggle public leaderboard, from probe submissions on 2026-12-02 (kaggle_log.csv):
# factor = Kaggle ARI / local ARI of the same pipeline (submission_global, params_global.json).
# Local validation over-estimates lynx and turtles (test is harder: other years / sites), salamanders less.
# One data point per species -> treat as a rough correction; re-measure with probes after big changes.
CALIBRATION = {
    "LynxID2025": 0.231 / 0.3595,
    "SalamanderID2025": 0.115 / 0.1465,
    "SeaTurtleID2022": 0.638 / 0.8244,
}
LIZ = "TexasHornedLizards"
LIZARD_ARI = 0.322  # Kaggle probe, MiewID, t_new 0.75 (cannot be validated locally: no train data)


def _cut(d, spec):
    """Gallery images must be older than this date (query date minus gap_days)."""
    return str((pd.Timestamp(d) - pd.Timedelta(days=spec.get("gap_days", 0))).date())


def _latest(rows, dates, k, rng, spread=3):
    """k images of one identity from its latest dates, round-robin over up to `spread` distinct dates
    (real turtle test identities span several encounters, not one photo session).
    Returns (chosen, earliest date used)."""
    order = sorted(set(dates[rows]), reverse=True)[:spread]
    pools = [list(rng.permutation(rows[dates[rows] == d])) for d in order]
    chosen, used = [], set()
    while len(chosen) < k and any(pools):
        for d, p in zip(order, pools):
            if p and len(chosen) < k:
                chosen.append(p.pop())
                used.add(d)
    return np.array(chosen), min(used)


def _count(x, n):
    return int(round(x * n)) if isinstance(x, float) else int(x)


def make_split(meta, seed):
    """Return (pseudo-metadata in metadata.csv format, solution with hidden identities)."""
    rng = np.random.default_rng(seed)
    parts, sol = [], []
    for ds, spec in SPEC.items():
        g = meta[(meta.dataset == ds) & (meta.split == "train")].copy()
        groups = g.groupby("identity").indices
        ids = np.array(sorted(groups))
        temporal = spec.get("temporal", False)
        dates = g.date.astype(str).str[:10].values
        min_new = spec["k_new"] or 1
        cand_new = [i for i in ids if len(groups[i]) >= min_new]
        new = set(rng.choice(cand_new, min(_count(spec["new"], len(ids)), len(cand_new)), replace=False))
        min_known = (spec["k_known"] + 1) if isinstance(spec["k_known"], int) else 2

        def ok_known(i):
            if len(groups[i]) < min_known:
                return False
            if not temporal:
                return True
            q, d = _latest(groups[i], dates, spec["k_known"], np.random.default_rng(0))
            return (dates[groups[i]] < _cut(d, spec)).any()  # needs older images left for the gallery

        cand_known = [i for i in ids if i not in new and ok_known(i)]
        known = set(rng.choice(cand_known, min(_count(spec["known"], len(cand_known)), len(cand_known)),
                               replace=False))
        split = np.array(["train"] * len(g), dtype=object)
        for ident, rows in groups.items():
            if ident in new:
                if spec["k_new"] is None:
                    take = rows
                elif temporal:
                    take, _ = _latest(rows, dates, spec["k_new"], rng)
                else:
                    take = rng.choice(rows, spec["k_new"], replace=False)
                split[rows] = "drop"
                split[take] = "test"
            elif ident in known and temporal:
                take, d = _latest(rows, dates, spec["k_known"], rng)
                split[rows[dates[rows] >= _cut(d, spec)]] = "drop"  # gallery keeps only older dates
                split[take] = "test"
            elif ident in known:
                k = spec["k_known"]
                k = min(len(rows) - 1, max(1, int(round(k * len(rows))))) if isinstance(k, float) else k
                split[rng.choice(rows, k, replace=False)] = "test"
        g["split"] = split
        g = g[g.split != "drop"]
        sol.append(g.loc[g.split == "test", ["image_id", "identity", "dataset"]])
        g.loc[g.split == "test", "identity"] = np.nan
        parts.append(g)
    return pd.concat(parts), pd.concat(sol)


def describe(pmeta, sol):
    rows = []
    known_ids = set(pmeta.loc[pmeta.split == "train", "identity"])
    for ds, s in sol.groupby("dataset"):
        ids = s.identity.unique()
        rows.append((ds, len(s), len(ids), sum(i in known_ids for i in ids), sum(i not in known_ids for i in ids),
                     (pmeta[(pmeta.dataset == ds) & (pmeta.split == "train")]).shape[0]))
    return pd.DataFrame(rows, columns=["dataset", "test_imgs", "test_ids", "known", "new", "gallery_imgs"])


def cmd_make(args):
    VAL.mkdir(parents=True, exist_ok=True)
    meta = load_meta()
    for seed in args.seeds:
        pmeta, sol = make_split(meta, seed)
        pmeta.to_csv(VAL / f"meta_s{seed}.csv", index=False)
        sol.to_csv(VAL / f"solution_s{seed}.csv", index=False)
        print(f"seed {seed}\n{describe(pmeta, sol).to_string(index=False)}\n")


def cmd_eval(args):
    """Run an arbitrary pipeline command on every pseudo-test split and score it."""
    out_dir = OUT / "val"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = []
    for seed in args.seeds:
        meta_p, out_p = VAL / f"meta_s{seed}.csv", out_dir / f"sub_s{seed}.csv"
        if not meta_p.exists():
            sys.exit(f"{meta_p} missing, run `python src/localval.py make` first")
        cmd = [c.format(meta=meta_p, out=out_p, seed=seed) for c in args.cmd]
        print("$", " ".join(shlex.quote(c) for c in cmd), flush=True)
        subprocess.run(cmd, check=True)
        r = score(pd.read_csv(out_p), pd.read_csv(VAL / f"solution_s{seed}.csv"))
        r["seed"] = seed
        res.append(r)
    report(res)


def report(res):
    """Print per-seed scores, mean +- std, and the Kaggle-comparable 4-species estimate."""
    df = pd.DataFrame([{**r["per_dataset"], "mean3": r["mean"], "global": r["global"], "seed": r["seed"]}
                       for r in res]).set_index("seed")
    print("\nper seed ARI\n" + df.round(4).to_string())
    print("\nmean +- std over seeds")
    for c in df.columns:
        print(f"  {c:18s} {df[c].mean():.4f} +- {df[c].std(ddof=0):.4f}")
    print("\nKaggle estimate (calibrated by probe submissions, see kaggle_log.csv)")
    est = []
    for ds, f in CALIBRATION.items():
        loc = df[ds].mean()
        est.append(loc * f)
        print(f"  {ds:18s} local {loc:.4f} x {f:.2f} = {loc * f:.4f}")
    print(f"  {LIZ:18s} {LIZARD_ARI:.4f}  (measured on Kaggle; valid only for unchanged lizard params)")
    print(f"  => expected Kaggle ~ {(sum(est) + LIZARD_ARI) / 4:.4f}"
          f"   (uncalibrated mean3 would say {df['mean3'].mean():.4f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd_name", required=True)
    m = sub.add_parser("make")
    m.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    e = sub.add_parser("eval", help="localval.py eval [--seeds ..] -- <command with {meta} {out} {seed}>")
    e.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    e.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.cmd_name == "eval":
        a.cmd = [c for c in a.cmd if c != "--"] or ["python", "src/predict.py", "--meta", "{meta}", "--out", "{out}"]
        if a.cmd[0] == "python":
            a.cmd[0] = sys.executable
    {"make": cmd_make, "eval": cmd_eval}[a.cmd_name](a)
