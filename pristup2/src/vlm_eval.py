"""Pure-VLM experiment on labelled train data (no global descriptors, no local matching).

Two tests per dataset:
  pairs  - verification: are images A and B the same individual? -> accuracy, ROC AUC
           (half positive pairs, half negative pairs; negatives share the orientation when possible)
  groups - small clustering task: a numbered grid of images from a few individuals, VLM groups them -> ARI

Results are appended to outputs/vlm_<test>.jsonl, so an interrupted run can be resumed.
Usage: python vlm_eval.py [--test pairs|groups|both] [--n 20] [--model opus] [--workers 2]
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from paths import DATA, OUT
from vlm import SPECIES_HINT, ask

EVAL_DATASETS = ["LynxID2025", "SalamanderID2025", "SeaTurtleID2022"]  # TexasHornedLizards has no train labels

PAIR_SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "p_same": {"type": "number", "minimum": 0, "maximum": 1}},
    "required": ["reason", "p_same"],
    "additionalProperties": False,
}
GROUP_SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"},
                   "groups": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}}},
    "required": ["reason", "groups"],
    "additionalProperties": False,
}

PAIR_PROMPT = """You are an expert in photo identification of individual animals ({species}).
Read the two images and decide whether they show the SAME individual animal.
Image A: {a}
Image B: {b}
{hint} Individual markings are what matters; ignore pose, background, lighting, camera and image quality.
Animals of the same species look alike, so only a matching unique pattern means the same individual.
Answer with p_same = probability (0-1) that A and B are the same individual, and a short reason."""

GROUP_PROMPT = """You are an expert in photo identification of individual animals ({species}).
Read the image {grid}. It is a grid of {n} numbered photos (numbers 1..{n} in the top-left corners).
Group the photos by individual animal: photos of the same individual go into the same group.
The number of individuals is unknown (anything from 1 to {n}); a photo may be alone in its group.
{hint} Individual markings are what matters; ignore pose, background, lighting, camera and image quality.
Return groups as a list of lists of photo numbers, every number 1..{n} exactly once, and a short reason."""


def sample_pairs(m, n, rng):
    groups = m.groupby("identity").indices
    multi = [i for i, r in groups.items() if len(r) > 1]
    pairs = []
    for _ in range(n // 2):
        a, b = rng.choice(groups[rng.choice(multi)], 2, replace=False)
        pairs.append((a, b, 1))
    for _ in range(n - n // 2):
        a = rng.integers(len(m))
        other = m.index[(m.identity != m.identity[a]) & (m.orientation == m.orientation[a])]
        if len(other) == 0:
            other = m.index[m.identity != m.identity[a]]
        pairs.append((a, rng.choice(other), 0))
    return pairs


def sample_group(m, rng, n_ids=4, per_id=3):
    """A few individuals (some with more images, possibly singletons) -> shuffled rows of m."""
    groups = m.groupby("identity").indices
    multi = [i for i, r in groups.items() if len(r) > 1]
    ids = rng.choice(multi, n_ids, replace=False)
    rows = np.concatenate([rng.choice(groups[i], min(len(groups[i]), rng.integers(1, per_id + 1)), replace=False)
                           for i in ids])
    return rng.permutation(rows)


def make_grid(paths, out, cell=384, cols=4):
    rows = -(-len(paths) // cols)
    grid = Image.new("RGB", (cols * cell, rows * cell), "white")
    draw = ImageDraw.Draw(grid)
    try:
        font = ImageFont.truetype("arial.ttf", 40)
    except OSError:
        font = ImageFont.load_default()
    for k, p in enumerate(paths):
        im = ImageOps.pad(Image.open(DATA / p).convert("RGB"), (cell - 8, cell - 8), color=(0, 0, 0))
        x, y = (k % cols) * cell + 4, (k // cols) * cell + 4
        grid.paste(im, (x, y))
        draw.rectangle([x, y, x + 56, y + 50], fill="yellow")
        draw.text((x + 8, y + 2), str(k + 1), fill="black", font=font)
    grid.save(out, quality=92)


def load_done(path):
    if not path.exists():
        return {}
    return {r["key"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def run_jobs(jobs, path, workers):
    done = load_done(path)
    todo = [j for j in jobs if j[0] not in done]
    print(f"{path.name}: {len(done)} done, {len(todo)} to run", flush=True)

    def work(job):
        key, fn = job
        try:
            rec = fn()
        except Exception as e:  # keep going, failed jobs are retried on the next run
            print("FAIL", key, repr(e)[:200], flush=True)
            return
        rec["key"] = key
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(key, {k: v for k, v in rec.items() if k not in ("reason", "key")}, flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, todo))
    return load_done(path)


def pair_jobs(meta, args):
    jobs = []
    for ds in EVAL_DATASETS:
        m = meta[(meta.dataset == ds) & (meta.split == "train")].reset_index(drop=True)
        rng = np.random.default_rng(args.seed)
        for k, (a, b, y) in enumerate(sample_pairs(m, args.n, rng)):
            ra, rb = m.loc[a], m.loc[b]

            def fn(ra=ra, rb=rb, y=y, ds=ds):
                prompt = PAIR_PROMPT.format(species=ra.species, a=DATA / ra.path, b=DATA / rb.path,
                                            hint=SPECIES_HINT.get(ra.species, ""))
                ans, cost = ask(prompt, PAIR_SCHEMA, args.model, args.effort)
                return {"ds": ds, "a": int(ra.image_id), "b": int(rb.image_id), "y": y,
                        "p_same": ans["p_same"], "reason": ans["reason"], "cost": cost}
            jobs.append((f"{args.model}/{ds}/{k}", fn))
    return jobs


def group_jobs(meta, args):
    grids = OUT / "grids"
    grids.mkdir(parents=True, exist_ok=True)
    jobs = []
    for ds in EVAL_DATASETS:
        m = meta[(meta.dataset == ds) & (meta.split == "train")].reset_index(drop=True)
        rng = np.random.default_rng(args.seed)
        for k in range(max(1, args.n // 4)):
            rows = sample_group(m, rng)
            sub = m.loc[rows]
            png = grids / f"{ds}_{k}.jpg"

            def fn(sub=sub, png=png, ds=ds):
                make_grid(sub.path.tolist(), png)
                prompt = GROUP_PROMPT.format(species=sub.species.iloc[0], grid=png, n=len(sub),
                                             hint=SPECIES_HINT.get(sub.species.iloc[0], ""))
                ans, cost = ask(prompt, GROUP_SCHEMA, args.model, args.effort)
                pred = np.full(len(sub), -1)
                for g, members in enumerate(ans["groups"]):
                    for i in members:
                        if 1 <= i <= len(sub):
                            pred[i - 1] = g
                missing = pred < 0  # photos the model forgot become singletons
                pred[missing] = len(ans["groups"]) + np.arange(missing.sum())
                return {"ds": ds, "image_ids": sub.image_id.tolist(), "true": sub.identity.tolist(),
                        "pred": pred.tolist(), "ari": adjusted_rand_score(sub.identity, pred),
                        "reason": ans["reason"], "cost": cost}
            jobs.append((f"{args.model}/{ds}/{k}", fn))
    return jobs


def report_pairs(res):
    r = pd.DataFrame(res.values())
    for (model, ds), g in r.assign(model=r.key.str.split("/").str[0]).groupby(["model", "ds"]):
        acc = ((g.p_same > 0.5) == (g.y == 1)).mean()
        auc = roc_auc_score(g.y, g.p_same) if g.y.nunique() == 2 else float("nan")
        print(f"pairs  {model:8s} {ds:18s} n={len(g):3d}  acc={acc:.3f}  auc={auc:.3f}")


def report_groups(res):
    r = pd.DataFrame(res.values())
    for (model, ds), g in r.assign(model=r.key.str.split("/").str[0]).groupby(["model", "ds"]):
        print(f"groups {model:8s} {ds:18s} n={len(g):3d}  mean ARI={g.ari.mean():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="both", choices=["pairs", "groups", "both"])
    ap.add_argument("--n", type=int, default=20, help="pairs per dataset (groups: n/4 grids per dataset)")
    ap.add_argument("--model", default="opus")
    ap.add_argument("--effort", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    meta = pd.read_csv(DATA / "metadata.csv")
    if args.test in ("pairs", "both"):
        report_pairs(run_jobs(pair_jobs(meta, args), OUT / "vlm_pairs.jsonl", args.workers))
    if args.test in ("groups", "both"):
        report_groups(run_jobs(group_jobs(meta, args), OUT / "vlm_groups.jsonl", args.workers))
