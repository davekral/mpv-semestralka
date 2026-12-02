"""SAM 2.1 segmentation (transformers, CPU friendly) for the playground app.

Two modes:
  points - user clicks positive / negative points -> one mask
  auto   - grid of point prompts -> many small masks (e.g. lynx spots), filtered by score / area and deduplicated;
           the image can be split into tiles x tiles crops, so that small spots get more resolution
"""
import os
from collections import OrderedDict

import numpy as np
import torch
from PIL import Image
from transformers import Sam2Model, Sam2Processor

MODEL_ID = os.environ.get("SAM_MODEL", "facebook/sam2.1-hiera-small")
_model = _proc = None
_cache = OrderedDict()  # (key, crop box) -> image embeddings


def load():
    global _model, _proc
    if _model is None:
        torch.set_num_threads(os.cpu_count())
        _proc = Sam2Processor.from_pretrained(MODEL_ID)
        _model = Sam2Model.from_pretrained(MODEL_ID).eval()
    return _model, _proc


@torch.no_grad()
def embed(key, im):
    """Image embeddings (the expensive part), cached for the last few images / crops."""
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    model, proc = load()
    pv = proc(images=im, return_tensors="pt")["pixel_values"]
    _cache[key] = model.get_image_embeddings(pv)
    if len(_cache) > 24:
        _cache.popitem(last=False)
    return _cache[key]


@torch.no_grad()
def decode(emb, size, points, labels, multimask):
    """points: list of objects, each a list of (x, y); returns low-res logits (n_obj, k, 256, 256) and iou scores."""
    model, proc = load()
    points = [[[float(c) for c in p] for p in obj] for obj in points]  # processor wants lists, not tuples
    inp = proc(input_points=[points], input_labels=[labels], original_sizes=[list(size)], return_tensors="pt")
    out = model(input_points=inp["input_points"], input_labels=inp["input_labels"], image_embeddings=emb,
                multimask_output=multimask)
    return out.pred_masks[0], out.iou_scores[0]


def upsample(logits, size):
    """Low-res logits (n, 256, 256) -> boolean masks at the original (h, w)."""
    _, proc = load()
    return proc.post_process_masks(logits[None, :, None], [list(size)])[0][:, 0].numpy().astype(bool)


def segment_points(key, im, points, labels):
    """One object from clicked points (label 1 = foreground, 0 = background)."""
    h, w = im.height, im.width
    emb = embed((key, None), im)
    logits, scores = decode(emb, (h, w), [points], [labels], multimask=len(points) == 1)
    best = int(scores[0].argmax())
    return upsample(logits[0, best:best + 1], (h, w))[0], float(scores[0, best])


def segment_auto(key, im, grid=32, tiles=1, min_area=20, max_area_frac=0.02, min_score=0.7, skip_black=True,
                 batch=256):
    """Grid of single-point prompts over the image (or each of tiles x tiles overlapping crops).

    Keeps masks with predicted IoU >= min_score and min_area <= area <= max_area_frac * image area,
    removes duplicates by mask IoU (greedy NMS by score). Returns list of (mask, score) at full resolution.
    """
    arr = np.asarray(im)
    H, W = arr.shape[:2]
    full = np.zeros((0, H, W), bool)
    cand, cand_scores = [], []
    step_x, step_y = W / tiles, H / tiles
    pad_x, pad_y = int(step_x * 0.15), int(step_y * 0.15)
    for ty in range(tiles):
        for tx in range(tiles):
            x0, y0 = max(0, int(tx * step_x) - pad_x), max(0, int(ty * step_y) - pad_y)
            x1, y1 = min(W, int((tx + 1) * step_x) + pad_x), min(H, int((ty + 1) * step_y) + pad_y)
            crop = im.crop((x0, y0, x1, y1)) if tiles > 1 else im
            cw, ch = x1 - x0, y1 - y0
            gx = (np.arange(grid) + 0.5) * cw / grid
            gy = (np.arange(grid) + 0.5) * ch / grid
            pts = [(float(x), float(y)) for y in gy for x in gx]
            if skip_black:  # segmented datasets have a black background - no point prompting there
                pts = [p for p in pts if arr[int(p[1]) + y0, int(p[0]) + x0].max() > 12]
            if not pts:
                continue
            emb = embed((key, (x0, y0, x1, y1)), crop)
            for b in range(0, len(pts), batch):
                chunk = pts[b:b + batch]
                logits, scores = decode(emb, (ch, cw), [[p] for p in chunk], [[1] for _ in chunk], multimask=True)
                # per point take the smallest of the 3 multimask outputs that is confident enough:
                # spots are the "small part" answer, the bigger ones tend to be the whole animal
                areas = (logits > 0).flatten(2).sum(-1).float() * (ch * cw) / logits[0, 0].numel()
                ok = (scores >= min_score) & (areas >= min_area) & (areas <= max_area_frac * H * W)
                for i in range(len(chunk)):
                    idx = torch.nonzero(ok[i]).flatten()
                    if len(idx):
                        j = int(idx[areas[i, idx].argmin()])
                        cand.append(((x0, y0, x1, y1), logits[i, j]))
                        cand_scores.append(float(scores[i, j]))
    if not cand:
        return []
    order = np.argsort(cand_scores)[::-1]
    kept, kept_masks = [], []
    for k in order:
        (x0, y0, x1, y1), lg = cand[k]
        m = np.zeros((H, W), bool)
        m[y0:y1, x0:x1] = upsample(lg[None], (y1 - y0, x1 - x0))[0]
        area = m.sum()
        if area < min_area:
            continue
        if any((m & km).sum() > 0.5 * min(area, km.sum()) for km in kept_masks):
            continue
        kept_masks.append(m)
        kept.append((m, cand_scores[k]))
    return kept


def overlay(im, masks, alpha=0.5, seed=0):
    """Colour each mask over the image; returns a PIL image."""
    out = np.asarray(im.convert("RGB")).astype(np.float32)
    rng = np.random.default_rng(seed)
    for m in masks:
        c = rng.integers(60, 256, 3)
        out[m] = out[m] * (1 - alpha) + c * alpha
        edge = m & ~np.pad(m, 1, mode="edge")[2:, 1:-1] | m & ~np.pad(m, 1, mode="edge")[:-2, 1:-1] \
            | m & ~np.pad(m, 1, mode="edge")[1:-1, 2:] | m & ~np.pad(m, 1, mode="edge")[1:-1, :-2]
        out[edge] = c
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))
