# Kaggle GPU kernel: local feature matching (ALIKED + LightGlue) on candidate pairs.
# Candidates = top-K nearest neighbours by global descriptors (output of kernel 01), within one dataset.
#   test images  -> top-K among train+test of the same dataset
#   train images -> top-K among train (subsampled queries), used to train the pair scorer
# Output: pairs.csv with columns a, b (image_id), n_matches, conf_sum, conf_mean, n50, n80
import glob
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

# Offline setup (kernel has no internet): LightGlue source, kornia wheels and weights come from the
# private dataset kralik/animalclef-zcu-weights; weights are copied into the torch hub cache.
LG = os.path.dirname(glob.glob("/kaggle/input/**/LightGlue-main/lightglue/__init__.py", recursive=True)[0])
WHEELS = glob.glob("/kaggle/input/**/wheels/*.whl", recursive=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", *WHEELS], check=False)
sys.path.insert(0, os.path.dirname(LG))
hub = os.path.join(torch.hub.get_dir(), "checkpoints")
os.makedirs(hub, exist_ok=True)
for w in ("aliked-n16.pth", "aliked_lightglue_v0-1_arxiv.pth"):
    shutil.copy(glob.glob(f"/kaggle/input/**/{w}", recursive=True)[0], hub)
from lightglue import ALIKED, LightGlue  # noqa: E402
from lightglue.utils import load_image, rbd  # noqa: E402

K_TEST, K_TRAIN, MAX_TRAIN_Q, MAX_SIDE = 20, 10, 2500, 512
meta_path = glob.glob("/kaggle/input/**/metadata.csv", recursive=True)[0]
ROOT = os.path.dirname(meta_path)
meta = pd.read_csv(meta_path)
dev = "cuda"


def load_feats(name):
    z = np.load(glob.glob(f"/kaggle/input/**/features_{name}.npz", recursive=True)[0])
    assert (z["image_id"] == meta.image_id.values).all()
    f = z["orig"].astype(np.float32) + z["flip"].astype(np.float32)
    return f / np.linalg.norm(f, axis=1, keepdims=True)


feats = [load_feats("mega"), load_feats("miew")]

pairs = set()
rng = np.random.default_rng(0)
for ds, g in meta.groupby("dataset"):
    idx = g.index.values
    sim = sum(f[idx] @ f[idx].T for f in feats) / len(feats)
    np.fill_diagonal(sim, -1)
    is_test = (g.split == "test").values
    q_train = np.where(~is_test)[0]
    if len(q_train) > MAX_TRAIN_Q:
        q_train = rng.choice(q_train, MAX_TRAIN_Q, replace=False)
    for q in np.where(is_test)[0]:
        for n in np.argsort(-sim[q])[:K_TEST]:
            pairs.add(tuple(sorted((idx[q], idx[n]))))
    sim_tr = sim.copy()
    sim_tr[:, is_test] = -1
    for q in q_train:
        for n in np.argsort(-sim_tr[q])[:K_TRAIN]:
            pairs.add(tuple(sorted((idx[q], idx[n]))))
pairs = sorted(pairs)
print("pairs", len(pairs), flush=True)

extractor = ALIKED(max_num_keypoints=1024, detection_threshold=0.01, resize=MAX_SIDE).eval().to(dev)
matcher = LightGlue(features="aliked", depth_confidence=-1, width_confidence=-1).eval().to(dev)

need = sorted({i for p in pairs for i in p})
cache = {}
t0 = time.time()
with torch.no_grad():
    for k, i in enumerate(need):
        img = load_image(os.path.join(ROOT, meta.path[i]))
        f = extractor.extract(img.to(dev))
        cache[i] = {kk: v.half() if v.dtype == torch.float32 else v for kk, v in f.items()}
        if k % 1000 == 0:
            print("extract", k, len(need), round(time.time() - t0), flush=True)

    rows = []
    for k, (a, b) in enumerate(pairs):
        fa = {kk: v.float() if v.dtype == torch.float16 else v for kk, v in cache[a].items()}
        fb = {kk: v.float() if v.dtype == torch.float16 else v for kk, v in cache[b].items()}
        out = rbd(matcher({"image0": fa, "image1": fb}))
        sc = out["scores"].float().cpu().numpy()
        rows.append((meta.image_id[a], meta.image_id[b], len(sc), float(sc.sum()),
                     float(sc.mean()) if len(sc) else 0.0, int((sc > 0.5).sum()), int((sc > 0.8).sum())))
        if k % 5000 == 0:
            print("match", k, len(pairs), round(time.time() - t0), flush=True)

pd.DataFrame(rows, columns=["a", "b", "n_matches", "conf_sum", "conf_mean", "n50", "n80"]).to_csv(
    "/kaggle/working/pairs.csv", index=False)
print("done", round(time.time() - t0))
