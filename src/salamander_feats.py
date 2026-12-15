"""Rotation-augmented MiewID embeddings for salamanders.

Salamanders are photographed in arbitrary in-plane rotation (held in a hand, head up/down/sideways), and
MiewID is not rotation invariant. We embed every image at ROTS angles; the similarity of a pair is the max
over relative rotations (salamander_sim). Output: outputs/sal_rot_miew.npz (image_id, emb[n, R, d]).

    .venv/Scripts/python src/salamander_feats.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, OUT, load_meta  # noqa: E402

ROTS = [0, 45, 90, 135, 180, 225, 270, 315]
SIZE, MEAN, STD = 440, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def tensors(path):
    im = Image.open(DATA / path).convert("RGB")
    out = []
    for r in ROTS:
        x = ImageOps.pad(im.rotate(r, expand=True, fillcolor=(0, 0, 0)), (SIZE, SIZE), color=(0, 0, 0))
        out.append((torch.from_numpy(np.asarray(x).copy()).permute(2, 0, 1).float() / 255
                    - torch.tensor(MEAN).view(3, 1, 1)) / torch.tensor(STD).view(3, 1, 1))
    return torch.stack(out)


@torch.no_grad()
def main():
    meta = load_meta()
    g = meta[meta.dataset == "SalamanderID2025"]
    model = AutoModel.from_pretrained("conservationxlabs/miewid-msv3", trust_remote_code=True).cuda().half().eval()
    embs = []
    for k, p in enumerate(g.path):
        f = model(tensors(p).cuda().half())
        if not torch.is_tensor(f):
            f = f.pooler_output if hasattr(f, "pooler_output") else f[0]
        embs.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        if k % 200 == 0:
            print(k, len(g), flush=True)
    np.savez_compressed(OUT / "sal_rot_miew.npz", image_id=g.image_id.values, emb=np.stack(embs).astype(np.float16))


def load_rot():
    z = np.load(OUT / "sal_rot_miew.npz")
    return pd.Series(np.arange(len(z["image_id"])), index=z["image_id"]), z["emb"].astype(np.float32)


def salamander_sim(image_ids, _cache={}):
    """Rotation-invariant similarity: max over relative rotations of a vs b (rotation 0 of a vs all of b)."""
    if "rot" not in _cache:
        _cache["rot"] = load_rot()
    pos, emb = _cache["rot"]
    e = emb[pos.loc[np.asarray(image_ids)].values]          # n, R, d
    S = np.einsum("id,jrd->ijr", e[:, 0], e).max(-1)        # a at 0 deg vs b at every rotation
    return np.maximum(S, S.T)


if __name__ == "__main__":
    main()
