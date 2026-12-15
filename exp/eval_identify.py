"""How reliable is single-image identification (src/identify.py)? Measured on the local pseudo-test splits.

For every sampled pseudo-test photo: gallery = the split's train photos only, the photo is identified on its
own (no other test photos), result compared with the hidden truth (data/val/solution_s<seed>.csv).

Leakage guards
- gallery = rows with split == "train" of that split's metadata; queries = split == "test" (disjoint, asserted)
- fine-tuned embeddings come from the model trained on that split's gallery only (outputs/ft/<ds>_s<seed>.npz,
  finetune.py --meta data/val/meta_s<seed>.csv); the final *_full model saw the queries' labels -> forbidden
- query identity is read from the solution file only when the result is scored; query input = pixels
  (+ date / view from metadata, which the real test also has); nothing from its path
- the known/new threshold is tuned on splits 100-102 and reported on the other splits (0-4 / 0-2)
- turtles: pseudo-test is temporal (gallery >= 1 year older), as in the real test
Lizards have no labelled data -> cannot be measured.

    .venv/Scripts/python exp/eval_identify.py --n 150          # writes outputs/identify_eval.csv (resumable)
    .venv/Scripts/python exp/eval_identify.py --report         # thresholds + table, writes identify_params.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import DATA, OUT  # noqa: E402
from identify import Identifier, stored  # noqa: E402

SPLITS = {  # (tuning splits, evaluation splits) that have a fine-tuned model trained on their gallery only
    "SeaTurtleID2022": ([100, 101, 102], [0, 1, 2]),
    "SalamanderID2025": ([100, 101, 102], [0, 1, 2]),
    "LynxID2025": ([100, 101, 102], [0, 1, 2, 3, 4]),
}
FT = {"LynxID2025": "LynxID2025_s{}", "SalamanderID2025": "SalamanderID2025_B_s{}", "SeaTurtleID2022": "SeaTurtleID2022_s{}"}
CSV = OUT / "identify_eval.csv"


def run(n, seed_sample=0):
    done = pd.read_csv(CSV) if CSV.exists() else pd.DataFrame(columns=["ds", "split", "image_id"])
    for ds, (tune, ev) in SPLITS.items():
        for s in tune + ev:
            if ((done.ds == ds) & (done.split == s)).any():
                continue
            meta = pd.read_csv(DATA / "val" / f"meta_s{s}.csv")
            meta = meta[meta.dataset == ds]
            gal = meta[meta.split == "train"].assign(label=lambda d: d.identity)
            qry = meta[meta.split == "test"]
            assert not set(gal.image_id) & set(qry.image_id), "query photo in gallery"
            assert qry.identity.isna().all(), "query identity visible in split metadata"
            ft = FT[ds].format(s)
            assert "full" not in ft and (OUT / "ft" / f"{ft}.npz").exists(), ft
            qry = qry.sample(min(n, len(qry)), random_state=seed_sample)
            truth = pd.read_csv(DATA / "val" / f"solution_s{s}.csv").set_index("image_id").identity
            known_ids = set(gal.identity)
            idf = Identifier(ds, gal, ft=ft)
            rows, t0 = [], time.time()
            for k, r in enumerate(qry.itertuples()):
                q = {}
                if "miew" in idf.G:
                    q["miew"] = stored("miew", [r.image_id])[0]
                if "mega" in idf.G:
                    q["mega"] = stored("mega", [r.image_id])[0]
                if "rot" in idf.G:
                    q["rot"] = stored("rot", [r.image_id])[0]
                q["ft"] = stored("ft", [r.image_id], ft)[0]
                view = r.orientation if ds == "SalamanderID2025" and isinstance(r.orientation, str) else None
                top = idf.rank(q, DATA / r.path, r.date if isinstance(r.date, str) else None, view, k=5)
                true = truth.loc[r.image_id]                         # scoring only from here on
                rows.append(dict(ds=ds, split=s, image_id=r.image_id, known=true in known_ids,
                                 score1=top.score[0], inl1=top.inliers[0], top1=top.label[0] == true,
                                 top5=bool((top.label == true).any()), score2=top.score[1] if len(top) > 1 else np.nan))
                if k % 50 == 0:
                    print(ds, s, k, len(qry), f"{time.time() - t0:.0f}s", flush=True)
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_csv(CSV, index=False)
            print(ds, s, "done", f"{time.time() - t0:.0f}s", flush=True)


def decide(d, t):
    """Correct decision: known photo assigned to its own individual, or new photo declared new."""
    assigned = d.score1 > t
    return np.where(d.known, assigned & d.top1, ~assigned)


def report():
    d = pd.read_csv(CSV)
    params, lines = {}, []
    for ds, (tune, ev) in SPLITS.items():
        a = d[(d.ds == ds) & d.split.isin(tune)]
        grid = np.round(np.arange(0.3, 1.6, 0.005), 3)
        acc = [decide(a, t).mean() for t in grid]
        t = float(grid[int(np.argmax(acc))])
        params[ds] = t
        e = d[(d.ds == ds) & d.split.isin(ev)]
        k, nw = e[e.known], e[~e.known]
        per_split = e.groupby("split").apply(lambda x: decide(x, t).mean())
        lines.append(dict(
            species=ds, threshold=t, queries=len(e), known=len(k), new=len(nw),
            top1_known=k.top1.mean(), top5_known=k.top5.mean(),
            known_assigned_right=(k.top1 & (k.score1 > t)).mean(),
            known_assigned_wrong=(~k.top1 & (k.score1 > t)).mean(),
            new_said_new=(nw.score1 <= t).mean(),
            decision_acc=decide(e, t).mean(), decision_acc_min_split=per_split.min(), decision_acc_max_split=per_split.max()))
    (OUT / "identify_params.json").write_text(json.dumps(params, indent=2))
    out = pd.DataFrame(lines).set_index("species").T
    print(out.to_string(float_format=lambda x: f"{x:.3f}"))
    out.to_csv(OUT / "identify_report.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    report() if a.report else run(a.n)
