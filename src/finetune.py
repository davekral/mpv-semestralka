"""Fine-tune MiewID (msv3) on the labelled train images of one species with an ArcFace head, then embed every
image of that species (orig + h-flip) with the fine-tuned backbone.

Honest validation: pass a pseudo-test metadata file (data/val/meta_s<seed>.csv); only its `split == train`
rows (= the gallery of that split) are used for training, so the pseudo-test queries are never seen.
For the real test pass data/metadata.csv (trains on the whole train set).

    .venv/Scripts/python src/finetune.py --ds LynxID2025 --meta data/val/meta_s0.csv --tag s0
    .venv/Scripts/python src/finetune.py --ds LynxID2025 --meta data/metadata.csv --tag full
Output: outputs/ft/<ds>_<tag>.npz (image_id, orig, flip) in the same format as features_*.npz
        outputs/models/<ds>_<tag>.pt (fine-tuned backbone state_dict); src/embed_ft.py rebuilds the npz from it.

Final models (used by params_v3.json):
    finetune.py --ds LynxID2025       --meta data/metadata.csv --tag full
    finetune.py --ds SalamanderID2025 --meta data/metadata.csv --tag B_full --rot 180 --epochs 25 --min_imgs 1
    finetune.py --ds SeaTurtleID2022  --meta data/metadata.csv --tag full --epochs 8
"""
import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, OUT, load_meta  # noqa: E402

SIZE, MEAN, STD = 440, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
HF_MODEL = "conservationxlabs/miewid-msv3"


class Imgs(Dataset):
    def __init__(self, paths, labels=None, train=False, rot=0):
        self.paths, self.labels, self.train = list(paths), labels, train
        aug = [T.RandomResizedCrop(SIZE, scale=(0.5, 1.0), ratio=(0.75, 1.33)),
               T.RandomApply([T.ColorJitter(0.3, 0.3, 0.2, 0.03)], p=0.8),
               T.RandomGrayscale(0.1),
               T.RandomApply([T.RandomRotation(rot)], p=0.5 if rot else 0.0)]
        self.aug = T.Compose(aug)
        self.norm = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
        self.cache = {}

    def __len__(self):
        return len(self.paths)

    def load(self, i):
        im = Image.open(DATA / self.paths[i]).convert("RGB")
        s = 640 / max(im.size)
        if s < 1:
            im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BILINEAR)
        return ImageOps.pad(im, (SIZE, SIZE), color=(0, 0, 0))

    def __getitem__(self, i):
        im = self.load(i)
        if self.train:
            return self.norm(self.aug(im)), self.labels[i]
        return self.norm(im)


class ArcFace(nn.Module):
    def __init__(self, d, n, s=30.0, m=0.4, k=1):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n * k, d) * 0.01)
        self.s, self.m, self.n, self.k = s, m, n, k

    def forward(self, x, y):
        cos = F.linear(F.normalize(x), F.normalize(self.W))
        if self.k > 1:  # sub-center ArcFace: max over sub-centers
            cos = cos.view(-1, self.n, self.k).max(-1).values
        cos = cos.clamp(-1 + 1e-6, 1 - 1e-6)
        th = torch.acos(cos)
        tgt = torch.cos(th + self.m)
        onehot = F.one_hot(y, self.n).bool()
        return self.s * torch.where(onehot, tgt, cos)


def embed(model, paths, bs=32):
    dl = DataLoader(Imgs(paths), batch_size=bs, num_workers=2)
    orig, flip = [], []
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x in dl:
            x = x.cuda()
            for out, xx in ((orig, x), (flip, torch.flip(x, dims=[3]))):
                out.append(F.normalize(model(xx).float(), dim=-1).cpu().numpy())
    return np.concatenate(orig).astype(np.float16), np.concatenate(flip).astype(np.float16)


def load_backbone(weights=None):
    """MiewID-msv3 from the Hugging Face hub, optionally with a fine-tuned state_dict (outputs/models/*.pt)."""
    from transformers import AutoModel
    model = AutoModel.from_pretrained(HF_MODEL, trust_remote_code=True)
    if weights is not None:
        model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model.cuda()


def save_embeddings(model, ds, tag):
    g = load_meta()
    g = g[g.dataset == ds]
    orig, flip = embed(model, g.path.values)
    (OUT / "ft").mkdir(exist_ok=True)
    np.savez_compressed(OUT / "ft" / f"{ds}_{tag}.npz", image_id=g.image_id.values, orig=orig, flip=flip)
    print("saved", OUT / "ft" / f"{ds}_{tag}.npz", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--margin", type=float, default=0.4)
    ap.add_argument("--subcenters", type=int, default=1)
    ap.add_argument("--rot", type=float, default=15)
    ap.add_argument("--min_imgs", type=int, default=2)
    a = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)

    pm = pd.read_csv(a.meta)
    tr = pm[(pm.dataset == a.ds) & (pm.split == "train")]
    cnt = tr.identity.value_counts()
    tr = tr[tr.identity.isin(cnt[cnt >= a.min_imgs].index)]
    ids = sorted(tr.identity.unique())
    y = tr.identity.map({k: i for i, k in enumerate(ids)}).values
    print(a.ds, a.tag, "train images", len(tr), "identities", len(ids), flush=True)

    model = load_backbone()
    head = ArcFace(2152, len(ids), m=a.margin, k=a.subcenters).cuda()
    # class-balanced-ish sampling: weight each image by 1/sqrt(class size)
    w = 1.0 / np.sqrt(pd.Series(y).map(pd.Series(y).value_counts()).values)
    sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=len(y), replacement=True)
    dl = DataLoader(Imgs(tr.path.values, y, train=True, rot=a.rot), batch_size=a.bs, sampler=sampler,
                    num_workers=3, drop_last=True, persistent_workers=True)
    opt = torch.optim.AdamW([{"params": model.parameters(), "lr": a.lr},
                             {"params": head.parameters(), "lr": a.lr * 20}], weight_decay=1e-4)
    steps = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 100) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler()
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        # keep BatchNorm statistics of the pretrained model (small batches)
        for m in model.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.eval()
        tot, acc, n = 0.0, 0, 0
        for x, yy in dl:
            x, yy = x.cuda(non_blocking=True), yy.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                f = model(x)
            logits = head(f.float(), yy)
            loss = F.cross_entropy(logits, yy)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(yy)
            acc += (logits.argmax(1) == yy).sum().item()
            n += len(yy)
        print(f"epoch {ep} loss {tot / n:.3f} acc {acc / n:.3f} {time.time() - t0:.0f}s", flush=True)

    del dl  # stop the persistent training workers before spawning inference workers (Windows commit limit)
    import gc
    gc.collect()
    (OUT / "models").mkdir(exist_ok=True)
    wpath = OUT / "models" / f"{a.ds}_{a.tag}.pt"
    torch.save(model.state_dict(), wpath)
    print("saved", wpath, flush=True)
    save_embeddings(model, a.ds, a.tag)
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
