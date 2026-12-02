"""Animal body keypoints with ViTPose++ (transformers), AP-10K expert (17 keypoints), CPU.

The box for the top-down pose model comes from the animal silhouette (lynx images have a black background).
"""
import os

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

MODEL_ID = os.environ.get("POSE_MODEL", "usyd-community/vitpose-plus-base")
AP10K = 3  # ViTPose++ expert index of AP-10K (animals)
# the HF ViTPose++ checkpoint returns keypoints in COCO order (verified visually on lynx images)
NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
         "l_front_paw", "r_front_paw", "l_hip", "r_hip", "l_knee", "r_knee", "l_back_paw", "r_back_paw"]
K = {n: i for i, n in enumerate(NAMES)}
SKELETON = [("nose", "l_eye"), ("nose", "r_eye"), ("l_eye", "l_ear"), ("r_eye", "r_ear"),
            ("l_shoulder", "r_shoulder"), ("l_hip", "r_hip"), ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"),
            ("l_shoulder", "l_elbow"), ("l_elbow", "l_front_paw"), ("r_shoulder", "r_elbow"),
            ("r_elbow", "r_front_paw"), ("l_hip", "l_knee"), ("l_knee", "l_back_paw"),
            ("r_hip", "r_knee"), ("r_knee", "r_back_paw")]
_model = _proc = None


def load():
    global _model, _proc
    if _model is None:
        from transformers import VitPoseForPoseEstimation, VitPoseImageProcessor
        torch.set_num_threads(os.cpu_count())
        _proc = VitPoseImageProcessor.from_pretrained(MODEL_ID)
        _model = VitPoseForPoseEstimation.from_pretrained(MODEL_ID).eval()
    return _model, _proc


def silhouette_box(im, black=8, margin=0.05):
    m = ndi.binary_opening(np.asarray(im.convert("L")) > black, iterations=2)
    ys, xs = np.nonzero(m)
    if not len(xs):
        return [0, 0, im.width, im.height]
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    mx, my = (x1 - x0) * margin, (y1 - y0) * margin
    x0, y0 = max(0, x0 - mx), max(0, y0 - my)
    return [float(x0), float(y0), float(min(im.width, x1 + mx) - x0), float(min(im.height, y1 + my) - y0)]


@torch.no_grad()
def detect(im):
    """Returns keypoints (17, 2) in image pixels and their scores (17,)."""
    model, proc = load()
    box = [silhouette_box(im)]  # COCO format x, y, w, h
    inp = proc(im, boxes=[box], return_tensors="pt")
    out = model(pixel_values=inp["pixel_values"], dataset_index=torch.tensor([AP10K]))
    res = proc.post_process_pose_estimation(out, boxes=[box])[0][0]
    return res["keypoints"].numpy(), res["scores"].numpy()


def draw(im, kp, sc, min_score=0.3):
    im = im.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    w = max(2, round(max(im.size) / 250))
    for a, b in SKELETON:
        if sc[K[a]] >= min_score and sc[K[b]] >= min_score:
            d.line([tuple(kp[K[a]]), tuple(kp[K[b]])], fill=(0, 220, 255), width=w)
    for i, (x, y) in enumerate(kp):
        if sc[i] >= min_score:
            c = (80, 255, 80) if NAMES[i].startswith("l_") else (255, 80, 200) if NAMES[i].startswith("r_") else (255, 255, 0)
            d.ellipse([x - 2 * w, y - 2 * w, x + 2 * w, y + 2 * w], fill=c)
    return im
