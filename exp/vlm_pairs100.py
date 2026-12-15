"""Opus as a pair judge: 100 pairs per species (50 same individual / 50 different), on HARD pairs.

Unlike pristup2/src/vlm_eval.py (random pairs, easy negatives), the negatives here are the most
MiewID-similar image of a different individual, i.e. exactly the confusions our pipeline has to resolve.
Positives are random pairs of the same individual (turtles: taken on different days, as in the test).
Lizards have no labels: pseudo-labels from local matching (positive >= 12 inliers, ~0 false matches by the mirror test, negative = MiewID
nearest neighbour with <= 4 inliers), so their numbers are only indicative.

For comparison the same pairs are scored by MiewID cosine similarity (AUC, and accuracy at the best
threshold chosen on these very pairs, which favours MiewID).

Images are sent as anonymous copies (data/anon/<random>.jpg): the original path contains the identity folder.
Results: pristup2/outputs/vlm_pairs100_anon.jsonl (resumable); the first, non-anonymized run is vlm_pairs100.jsonl.
Usage: python exp/vlm_pairs100.py [--ds LynxID2025 ...] [--workers 4] [--report]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "pristup2" / "src")]
from common import OUT, feats_for, load_meta  # noqa: E402
from vlm import SPECIES_HINT, ask  # noqa: E402
from vlm_eval import PAIR_PROMPT, PAIR_SCHEMA, run_jobs  # noqa: E402

DATA = ROOT / "data"
RES = ROOT / "pristup2" / "outputs" / "vlm_pairs100.jsonl"
ANON = DATA / "anon"  # copies under random names: the original path holds the identity folder


def anon(path):
    """Copy an image to data/anon/<random>.jpg (no metadata), so the file name tells nothing."""
    import secrets
    from PIL import Image
    ANON.mkdir(exist_ok=True)
    out = ANON / f"{secrets.token_hex(8)}.jpg"
    Image.open(DATA / path).convert("RGB").save(out, quality=95)
    return out
N = 100


def labelled_pairs(m, rng, ds):
    S = feats_for(m.image_id, ("miew",))[0]
    S = S @ S.T
    ident = m.identity.values
    groups = m.groupby("identity").indices
    multi = [i for i, r in groups.items() if len(r) > 1]
    pairs, seen = [], set()
    while len(pairs) < N // 2:
        rows = groups[rng.choice(multi)]
        a = rng.choice(rows)
        cand = [b for b in rows if b != a]
        if ds == "SeaTurtleID2022":  # test turtles are photographed years later: no same-day pairs
            cand = [b for b in cand if m.date[b] != m.date[a]]
        if not cand:
            continue
        b = rng.choice(cand)
        if (min(a, b), max(a, b)) not in seen:
            seen.add((min(a, b), max(a, b)))
            pairs.append((a, b, 1))
    while len(pairs) < N:
        a = rng.integers(len(m))
        s = np.where(ident == ident[a], -9, S[a])
        b = int(s.argmax())  # hardest negative: most similar image of another individual
        if (min(a, b), max(a, b)) not in seen:
            seen.add((min(a, b), max(a, b)))
            pairs.append((a, b, 0))
    return [(a, b, y, float(S[a, b])) for a, b, y in pairs]


def lizard_pairs(m, rng):
    loc = pd.read_csv(OUT / "liz_local_pairs.csv")
    inl = {(min(a, b), max(a, b)): k for a, b, k in loc[["a", "b", "inliers"]].values}
    pos_id = {iid: r for r, iid in enumerate(m.image_id)}
    S = feats_for(m.image_id, ("miew",))[0]
    S = S @ S.T
    strong = loc[loc.inliers >= 12].sample(N // 2, random_state=0)
    pairs = [(pos_id[a], pos_id[b], 1) for a, b in strong[["a", "b"]].values]
    seen = {(min(a, b), max(a, b)) for a, b, _ in pairs}
    while len(pairs) < N:
        a = rng.integers(len(m))
        for b in np.argsort(-S[a])[1:]:
            key = tuple(sorted((int(m.image_id[a]), int(m.image_id[b]))))
            if inl.get(key, 0) <= 4:
                break
        if (min(a, b), max(a, b)) not in seen:
            seen.add((min(a, b), max(a, b)))
            pairs.append((a, int(b), 0))
    return [(a, b, y, float(S[a, b])) for a, b, y in pairs]


def jobs(meta, datasets):
    out = []
    for ds in datasets:
        split = "test" if ds == "TexasHornedLizards" else "train"
        m = meta[(meta.dataset == ds) & (meta.split == split)].reset_index(drop=True)
        rng = np.random.default_rng(0)
        pairs = lizard_pairs(m, rng) if ds == "TexasHornedLizards" else labelled_pairs(m, rng, ds)
        for k, (a, b, y, s) in enumerate(pairs):
            ra, rb = m.loc[a], m.loc[b]

            def fn(ra=ra, rb=rb, y=y, s=s, ds=ds):
                prompt = PAIR_PROMPT.format(species=ra.species, a=anon(ra.path), b=anon(rb.path),
                                            hint=SPECIES_HINT.get(ra.species, ""))
                ans, cost = ask(prompt, PAIR_SCHEMA, "opus")
                return {"ds": ds, "a": int(ra.image_id), "b": int(rb.image_id), "y": y, "miew": s,
                        "oa": ra.orientation if isinstance(ra.orientation, str) else "",
                        "ob": rb.orientation if isinstance(rb.orientation, str) else "",
                        "p_same": ans["p_same"], "reason": ans["reason"], "cost": cost}
            out.append((f"{ds}/{k}", fn))
    return out


def best_acc(y, s):
    return max(((s > t) == y).mean() for t in np.unique(s))


def report(res):
    r = pd.DataFrame(res.values())
    print(f"{'druh':20s} {'n':>4s} {'Opus acc':>9s} {'Opus AUC':>9s} {'MiewID AUC':>11s} {'MiewID acc*':>12s} "
          f"{'TPR':>5s} {'TNR':>5s} {'$':>6s}")
    for ds, g in r.groupby("ds"):
        y, p = g.y.values == 1, g.p_same.values
        print(f"{ds:20s} {len(g):4d} {((p > .5) == y).mean():9.3f} {roc_auc_score(y, p):9.3f} "
              f"{roc_auc_score(y, g.miew):11.3f} {best_acc(y, g.miew.values):12.3f} "
              f"{(p[y] > .5).mean():5.2f} {(p[~y] <= .5).mean():5.2f} {g.cost.sum():6.2f}")
    sal = r[(r.ds == "SalamanderID2025") & (r.y == 1)]
    if len(sal):
        x = sal.oa != sal.ob
        print(f"mlok, pozitivní páry: stejný pohled TPR {(sal.p_same[~x] > .5).mean():.2f} (n={(~x).sum()}), "
              f"shora x hlava TPR {(sal.p_same[x] > .5).mean():.2f} (n={x.sum()})")
    print("* práh zvolený na těchže párech (pro MiewID optimistické)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--ds", nargs="+", default=["LynxID2025"])
    ap.add_argument("--out", default=str(RES.with_name("vlm_pairs100_anon.jsonl")))
    args = ap.parse_args()
    meta = load_meta()
    if args.report:
        from vlm_eval import load_done
        report(load_done(Path(args.out)))
    else:
        report(run_jobs(jobs(meta, args.ds), Path(args.out), args.workers))
