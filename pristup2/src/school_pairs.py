"""Pair verification with a school Ollama VLM on exactly the pairs Claude saw (outputs/vlm_pairs.jsonl).

Usage: python school_pairs.py [model]   (default gemma4:26b); results -> outputs/school_pairs_<model>.jsonl
"""
import json
import sys

import pandas as pd
from sklearn.metrics import roc_auc_score

import school_models
from paths import DATA, OUT
from vlm import SPECIES_HINT
from vlm_eval import PAIR_SCHEMA

PROMPT = """You are an expert in photo identification of individual animals ({species}).
Do the two images (first = A, second = B) show the SAME individual animal?
{hint} Individual markings are what matters; ignore pose, background, lighting, camera and image quality.
Animals of the same species look alike, so only a matching unique pattern means the same individual.
Answer in JSON with a short reason and p_same = probability (0-1) that A and B are the same individual."""

model = sys.argv[1] if len(sys.argv) > 1 else "gemma4:26b"
out = OUT / f"school_pairs_{model.replace(':', '_')}.jsonl"
meta = pd.read_csv(DATA / "metadata.csv").set_index("image_id")
pairs = pd.read_json(OUT / "vlm_pairs.jsonl", lines=True)
done = set(pd.read_json(out, lines=True).key) if out.exists() else set()
c = school_models.client()

for p in pairs[~pairs.key.isin(done)].itertuples():
    ra, rb = meta.loc[p.a], meta.loc[p.b]
    try:
        r = c.chat(model=model, format=PAIR_SCHEMA, options={"temperature": 0},
                   messages=[{"role": "user", "images": [str(DATA / ra.path), str(DATA / rb.path)],
                              "content": PROMPT.format(species=ra.species, hint=SPECIES_HINT.get(ra.species, ""))}])
        ans = json.loads(r.message.content)
    except Exception as e:
        print("FAIL", p.key, repr(e)[:200], flush=True)
        continue
    rec = {"key": p.key, "ds": p.ds, "y": p.y, "p_same": ans["p_same"], "reason": ans["reason"]}
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    print(p.key, p.y, ans["p_same"], flush=True)

r = pd.read_json(out, lines=True).merge(pairs[["key", "p_same"]].rename(columns={"p_same": "p_claude"}), on="key")
for ds, g in r.groupby("ds"):
    auc = lambda s: roc_auc_score(g.y, s) if g.y.nunique() == 2 else float("nan")  # noqa: E731
    print(f"{ds:18s} n={len(g):3d}  {model}: acc={((g.p_same > 0.5) == (g.y == 1)).mean():.3f} auc={auc(g.p_same):.3f}"
          f"   | claude: acc={((g.p_claude > 0.5) == (g.y == 1)).mean():.3f} auc={auc(g.p_claude):.3f}")
