# Kaggle GPU kernel: global descriptors (MegaDescriptor-L-384, MiewID-msv3) for all images.
# Output: features_<model>.npz with keys image_id, orig, flip (L2-normalized embeddings).
import glob
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
import timm
from transformers import AutoModel


def find(pattern):
    """Locate a file in the attached private weights dataset (kernel runs without internet)."""
    return glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)[0]


meta_path = glob.glob("/kaggle/input/**/metadata.csv", recursive=True)[0]
ROOT = os.path.dirname(meta_path)
meta = pd.read_csv(meta_path)
print(ROOT, len(meta), flush=True)
dev = "cuda"


class Imgs(Dataset):
    def __init__(self, paths, size, mean, std):
        self.paths, self.size = paths, size
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(os.path.join(ROOT, self.paths[i])).convert("RGB")
        im = ImageOps.pad(im, (self.size, self.size), color=(0, 0, 0))
        x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255
        return (x - self.mean) / self.std


@torch.no_grad()
def extract(model, size, mean, std, name):
    dl = DataLoader(Imgs(meta.path.tolist(), size, mean, std), batch_size=32, num_workers=4)
    orig, flip = [], []
    for k, x in enumerate(dl):
        x = x.to(dev).half()
        for out, xx in ((orig, x), (flip, torch.flip(x, dims=[3]))):
            f = model(xx)
            if not torch.is_tensor(f):
                f = f.pooler_output if hasattr(f, "pooler_output") else f[0]
            out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        if k % 50 == 0:
            print(name, k * 32, flush=True)
    np.savez_compressed(f"/kaggle/working/features_{name}.npz", image_id=meta.image_id.values,
                        orig=np.concatenate(orig).astype(np.float16), flip=np.concatenate(flip).astype(np.float16))


m = timm.create_model("swin_large_patch4_window12_384", num_classes=0, pretrained=False)
m.load_state_dict(torch.load(find("megadescriptor_l384_fp16.pth"), map_location="cpu"))
m = m.to(dev).half().eval()
extract(m, 384, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), "mega")
del m
torch.cuda.empty_cache()

m = AutoModel.from_pretrained(os.path.dirname(find("miewid/config.json")), trust_remote_code=True).to(dev).half().eval()
extract(m, 440, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), "miew")
print("done")
