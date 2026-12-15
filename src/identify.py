"""Identify the individual in ONE new photo: known individual from the gallery, or a new one.

Same models, similarity weights and local matching as the final batch pipeline (params_v3.json):
    lynx        0.25 MiewID + 0.75 fine-tuned MiewID + 0.6 * min(ALIKED+LightGlue inliers / 100, 1)  (top-50)
    salamander  0.5 rotation-max MiewID + 0.5 fine-tuned + 0.8 * min(RootSIFT inliers / 20, 1)    (top-30)
    turtle      0.5 (0.25 MegaDescriptor + 0.75 MiewID) + 0.5 fine-tuned + 0.2 same capture date
    lizard      RootSIFT + RANSAC on the belly; same individual if >= 12 inliers (no labels exist)
Score of an individual = best score over its gallery photos. Known if the best score > threshold
(outputs/identify_params.json, tuned on validation splits 100-102 by exp/eval_identify.py), else new.

The query is given only as pixels (+ optional date / view); nothing is read from its file name.

    .venv/Scripts/python src/identify.py photo.jpg --species salamander [--view top] [--date 2024-05-01]
    .venv/Scripts/python src/identify.py photo.jpg --species lynx --with-test outputs/submission_v3.csv
Gallery = labelled train photos (+ test photos labelled by a submission with --with-test; lizards always).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lizard_local as LZ  # noqa: E402
import salamander_local as SL  # noqa: E402
from common import DATA, OUT, load_meta  # noqa: E402

SPECIES = {"lynx": "LynxID2025", "salamander": "SalamanderID2025", "turtle": "SeaTurtleID2022",
           "lizard": "TexasHornedLizards"}
FT_FILE = {"LynxID2025": "LynxID2025_full", "SalamanderID2025": "SalamanderID2025_B_full",
           "SeaTurtleID2022": "SeaTurtleID2022_full"}
LYNX_TOPK, SAL_TOPK, LIZ_MIN = 50, 30, 12
PARAMS = json.loads((OUT / "params_v3.json").read_text())


def thresholds():
    p = OUT / "identify_params.json"
    t = json.loads(p.read_text()) if p.exists() else {}
    # fallback: the batch pipeline's known-individual threshold
    return {ds: t.get(ds, PARAMS.get(ds, {}).get("t_known", 0.8)) for ds in SPECIES.values()}


def l2(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


# ---------------------------------------------------------------- global descriptors of a query (live)
class Encoder:
    """Computes the global descriptors of a new image exactly like the offline feature scripts
    (features.py: MiewID / MegaDescriptor, finetune.py: fine-tuned MiewID, salamander_feats.py: rotations)."""

    def __init__(self):
        self.m = {}

    def model(self, name, ft=None):
        key = (name, ft)
        if key not in self.m:
            if name == "mega":
                import timm
                self.m[key] = timm.create_model("hf-hub:BVRA/MegaDescriptor-L-384", num_classes=0,
                                                pretrained=True).cuda().half().eval()
            elif ft is None:
                from transformers import AutoModel
                self.m[key] = AutoModel.from_pretrained("conservationxlabs/miewid-msv3",
                                                        trust_remote_code=True).cuda().half().eval()
            else:
                from finetune import load_backbone
                self.m[key] = load_backbone(OUT / "models" / f"{ft}.pt").eval()
        return self.m[key]

    @staticmethod
    def _tensor(im, size, mean, std):
        x = torch.from_numpy(np.asarray(ImageOps.pad(im, (size, size), color=(0, 0, 0))).copy())
        x = x.permute(2, 0, 1).float() / 255
        return ((x - torch.tensor(mean).view(3, 1, 1)) / torch.tensor(std).view(3, 1, 1))[None].cuda()

    @staticmethod
    def _out(f):
        if not torch.is_tensor(f):
            f = f.pooler_output if hasattr(f, "pooler_output") else f[0]
        return F.normalize(f.float(), dim=-1).cpu().numpy()[0].astype(np.float16).astype(np.float32)

    @torch.no_grad()
    def tta(self, im, name, size, mean, std):
        m = self.model(name)
        x = self._tensor(im, size, mean, std).half()
        return l2(self._out(m(x)) + self._out(m(torch.flip(x, dims=[3]))))

    @torch.no_grad()
    def ft(self, im, ft):
        from finetune import SIZE, MEAN, STD
        s = 640 / max(im.size)
        if s < 1:
            im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BILINEAR)
        x = self._tensor(im, SIZE, MEAN, STD)
        m = self.model("miew", ft)
        with torch.autocast("cuda", dtype=torch.float16):
            a, b = self._out(m(x)), self._out(m(torch.flip(x, dims=[3])))
        return l2(a + b)

    @torch.no_grad()
    def rot(self, im):
        from salamander_feats import ROTS, MEAN, STD, SIZE
        x = torch.stack([self._tensor(im.rotate(r, expand=True, fillcolor=(0, 0, 0)), SIZE, MEAN, STD)[0]
                         for r in ROTS]).half()
        f = self.model("miew")(x)
        if not torch.is_tensor(f):
            f = f.pooler_output if hasattr(f, "pooler_output") else f[0]
        return F.normalize(f.float(), dim=-1).cpu().numpy().astype(np.float16).astype(np.float32)

    def query(self, ds, im):
        q = {}
        if ds in ("LynxID2025", "SeaTurtleID2022"):
            q["miew"] = self.tta(im, "miew", 440, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        if ds == "SeaTurtleID2022":
            q["mega"] = self.tta(im, "mega", 384, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        if ds == "SalamanderID2025":
            q["rot"] = self.rot(im)
        if ds in FT_FILE:
            q["ft"] = self.ft(im, FT_FILE[ds])
        return q


# ---------------------------------------------------------------- stored descriptors of gallery photos
def _npz_tta(path):
    z = np.load(path)
    return pd.Series(np.arange(len(z["image_id"])), index=z["image_id"]), \
        l2(z["orig"].astype(np.float32) + z["flip"].astype(np.float32))


_STORE = {}


def stored(kind, image_ids, ft=None):
    """Offline descriptors (outputs/*.npz) of the given image_ids. kind: miew | mega | ft | rot."""
    key = (kind, ft)
    if key not in _STORE:
        if kind in ("miew", "mega"):
            _STORE[key] = _npz_tta(OUT / f"features_{kind}.npz")
        elif kind == "ft":
            _STORE[key] = _npz_tta(OUT / "ft" / f"{ft}.npz")
        else:
            z = np.load(OUT / "sal_rot_miew.npz")
            _STORE[key] = (pd.Series(np.arange(len(z["image_id"])), index=z["image_id"]), z["emb"].astype(np.float32))
    pos, f = _STORE[key]
    return f[pos.loc[np.asarray(image_ids)].values]


# ---------------------------------------------------------------- local matching
class Local:
    def __init__(self):
        self.cache = {}
        self.lg = None

    # lynx: ALIKED + LightGlue, RANSAC fundamental matrix (as lynx_local.py)
    @torch.no_grad()
    def aliked(self, path):
        key = ("aliked", str(path))
        if key not in self.cache:
            import lynx_local as LL
            from lightglue import ALIKED, LightGlue
            from lightglue.utils import numpy_image_to_torch
            if self.lg is None:
                self.ext = ALIKED(max_num_keypoints=LL.NKP, detection_threshold=0.01, resize=LL.MAX_SIDE).eval().cuda()
                self.lg = LightGlue(features="aliked").eval().cuda()
            f = self.ext.extract(numpy_image_to_torch(LL.load(path)).cuda())
            self.cache[key] = {k: v.half() if v.dtype == torch.float32 else v for k, v in f.items()}
        return self.cache[key]

    @torch.no_grad()
    def lynx_inliers(self, qpath, gpaths):
        fa = {k: v.float() if v.dtype == torch.float16 else v for k, v in self.aliked(qpath).items()}
        out = []
        for p in gpaths:
            fb = {k: v.float() if v.dtype == torch.float16 else v for k, v in self.aliked(p).items()}
            m = self.lg({"image0": fa, "image1": fb})["matches"][0]
            inl = 0
            if len(m) >= 8:
                pa = fa["keypoints"][0][m[:, 0]].cpu().numpy()
                pb = fb["keypoints"][0][m[:, 1]].cpu().numpy()
                try:
                    _, mask = cv2.findFundamentalMat(pa, pb, cv2.USAC_MAGSAC, 3.0, 0.999, 2000)
                    inl = 0 if mask is None else int(mask.sum())
                except cv2.error:
                    inl = 0
            out.append(inl)
        return np.array(out)

    # salamander: RootSIFT on yellow spots (as salamander_local.py; gallery from its cache sal_sift.npz)
    def sal_gallery(self, image_ids):
        if "sal" not in self.cache:
            z = np.load(OUT / "sal_sift.npz")
            self.cache["sal"] = (pd.Series(np.arange(len(z["image_id"])), index=z["image_id"]),
                                 z["xy"], z["desc"], z["nkp"], z["side"])
        pos, xy, desc, nkp, side = self.cache["sal"]
        i = pos.loc[np.asarray(image_ids)].values
        return xy[i], desc[i], nkp[i], side[i]

    @torch.no_grad()
    def putative(self, qd, qn, gdesc, gn, chunk=128):
        """Mutual-NN + ratio-test match counts of one query against many images (salamander_local logic)."""
        K = SL.NKP
        q = torch.from_numpy(qd).cuda().half()
        qv = torch.arange(K, device="cuda") < qn
        out = []
        for s in range(0, len(gdesc), chunk):
            D = torch.from_numpy(np.asarray(gdesc[s:s + chunk], np.float16)).cuda()
            gv = torch.arange(K, device="cuda")[None] < torch.from_numpy(gn[s:s + chunk]).cuda()[:, None]
            Sb = torch.einsum("kd,nld->nkl", q, D).float()
            Sb[:, ~qv, :] = -2
            Sb = Sb.masked_fill(~gv[:, None, :], -2)
            top2 = Sb.topk(2, dim=2)
            dist = torch.sqrt(torch.clamp(2 - 2 * top2.values, min=0))
            ratio_ok = dist[..., 0] < SL.RATIO * dist[..., 1]
            nn21 = Sb.argmax(dim=1)
            mutual = torch.gather(nn21, 1, top2.indices[..., 0]) == torch.arange(K, device="cuda")[None]
            ok = ratio_ok & mutual & qv[None] & (top2.values[..., 0] > -1)
            out.append(ok.sum(1).cpu().numpy())
        return np.concatenate(out)

    def sal_inliers(self, qpath, image_ids):
        """RootSIFT inliers of the query against the SAL_TOPK gallery photos with most putative matches."""
        qxy, qd, qn, qs = SL.extract(qpath)
        gxy, gd, gn, gs = self.sal_gallery(image_ids)
        C = self.putative(qd, qn, gd, gn)
        inl = np.zeros(len(image_ids))
        for j in np.argsort(-C)[:SAL_TOPK]:
            if C[j] > 0:
                inl[j] = SL.ransac_inliers(qxy, qd, qn, qs, gxy[j], gd[j].astype(np.float32), gn[j], gs[j])
        return inl

    # lizard: RootSIFT on the belly, RANSAC against every gallery photo (as lizard_local.py)
    def liz(self, path):
        key = ("liz", str(path))
        if key not in self.cache:
            self.cache[key] = LZ.extract(path)[:4]
        return self.cache[key]

    def liz_inliers(self, qpath, gpaths):
        qxy, qd, qn, qs = self.liz(qpath)
        return np.array([SL.ransac_inliers(qxy, qd, qn, qs, *self.liz(p)) for p in gpaths])


# ---------------------------------------------------------------- identification
class Identifier:
    """gallery: DataFrame with image_id, label (individual), path, date, orientation of one species.
    ft: name of the fine-tuned embeddings in outputs/ft/ the gallery descriptors come from (the model that
    embedded the query must be the same one)."""

    def __init__(self, ds, gallery, ft=None):
        self.ds, self.g = ds, gallery.reset_index(drop=True)
        self.ft = ft or FT_FILE.get(ds)
        self.local = Local()
        ids = self.g.image_id.values
        if ds in ("LynxID2025", "SeaTurtleID2022"):
            self.G = {"miew": stored("miew", ids)}
        if ds == "SeaTurtleID2022":
            self.G["mega"] = stored("mega", ids)
        if ds == "SalamanderID2025":
            self.G = {"rot": stored("rot", ids)}
        if ds in FT_FILE:
            self.G["ft"] = stored("ft", ids, self.ft)

    def scores(self, q, qpath, qdate=None, qview=None):
        """Score of every gallery photo for the query (global descriptors q, local features from qpath)."""
        g, ds, p = self.g, self.ds, PARAMS[self.ds]
        if ds == "TexasHornedLizards":
            inl = self.local.liz_inliers(qpath, [DATA / x for x in g.path])
            return inl.astype(float), inl
        if ds == "SalamanderID2025":
            e = self.G["rot"]                                                     # n, R, d
            rot = np.maximum(np.einsum("d,nrd->nr", q["rot"][0], e).max(1),       # query 0 deg vs gallery rotations
                             np.einsum("nd,rd->nr", e[:, 0], q["rot"]).max(1))    # gallery 0 deg vs query rotations
            s = (1 - p["ft_w"]) * rot + p["ft_w"] * (self.G["ft"] @ q["ft"])
            same = np.ones(len(g), bool) if qview is None else (g.orientation.fillna("unknown").values == qview)
            inl = np.zeros(len(g))
            if same.any():
                inl[same] = self.local.sal_inliers(qpath, g.image_id.values[same])
            return s + p["local_alpha"] * np.clip(inl / p["local_cap"], 0, 1), inl
        glob = (1 - p["w"]) * (self.G["miew"] @ q["miew"]) + (p["w"] * (self.G["mega"] @ q["mega"]) if p["w"] else 0)
        s = (1 - p["ft_w"]) * glob + p["ft_w"] * (self.G["ft"] @ q["ft"])
        if p.get("date_bonus") and qdate is not None:
            s = s + p["date_bonus"] * (pd.to_datetime(g.date.astype(str).str[:10], errors="coerce")
                                       == pd.Timestamp(str(qdate)[:10])).values
        inl = np.zeros(len(g))
        if p.get("local_alpha"):
            top = np.argsort(-s)[:LYNX_TOPK]
            inl[top] = self.local.lynx_inliers(qpath, [DATA / x for x in g.path.values[top]])
            s = s + p["local_alpha"] * np.clip(inl / p["local_cap"], 0, 1)
        return s, inl

    def rank(self, q, qpath, qdate=None, qview=None, k=5):
        s, inl = self.scores(q, qpath, qdate, qview)
        t = pd.DataFrame({"label": self.g.label.values, "score": s, "inliers": inl, "image_id": self.g.image_id.values})
        best = t.sort_values("score", ascending=False).drop_duplicates("label")
        return best.head(k).reset_index(drop=True)


def gallery_for(ds, with_test=None):
    m = load_meta()
    m = m[m.dataset == ds]
    g = m[m.split == "train"].assign(label=lambda d: d.identity)
    if with_test or ds == "TexasHornedLizards":
        sub = pd.read_csv(with_test or OUT / "submission_v3.csv")
        t = m[m.split == "test"].merge(sub, on="image_id")
        g = pd.concat([g, t.assign(label="test:" + t.cluster)])
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--species", required=True, choices=list(SPECIES))
    ap.add_argument("--view", help="salamander: top / right (matches only photos of the same view)")
    ap.add_argument("--date", help="capture date YYYY-MM-DD (turtles: same-day bonus)")
    ap.add_argument("--with-test", help="also use test photos labelled by this submission")
    ap.add_argument("-k", type=int, default=5)
    a = ap.parse_args()
    ds = SPECIES[a.species]
    path = Path(a.image).resolve()
    im = Image.open(path).convert("RGB")
    q = Encoder().query(ds, im)
    top = Identifier(ds, gallery_for(ds, a.with_test)).rank(q, path, a.date, a.view, a.k)
    t = thresholds()[ds]
    best = top.iloc[0]
    known = best.inliers >= LIZ_MIN if ds == "TexasHornedLizards" else best.score > t
    print(f"{a.species}: " + (f"KNOWN individual {best.label}" if known else "NEW individual (no match above threshold)"))
    print(f"threshold {t:.3f}" if ds != "TexasHornedLizards" else f"threshold {LIZ_MIN} inliers")
    print(top.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
