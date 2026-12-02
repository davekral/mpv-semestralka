"""Pattern elements of the other species, segmented directly as regions (position + shape in one go).

  salamander : yellow spots on the black body, segmented by colour (HSV)
  turtle     : scales (scutes) of the head - dark plates separated by lighter sutures, local threshold
Each detector returns (spots, shapes) in the same format as spots.detect / spots.spot_shapes:
spots = [(x, y, r, strength)], shapes = [dict(contour, area, elongation, orientation, axis, solidity, rosette, leak)].
"""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import sato
from skimage.measure import approximate_polygon, find_contours, label, regionprops
from skimage.morphology import disk
from skimage.segmentation import watershed


def _resize(im, max_side, min_side=0):
    s = max_side / max(im.size)
    if min(im.size) * s < min_side:  # tiny turtle crops: upscale a bit so sutures are a few pixels wide
        s = min_side / min(im.size)
    s = min(s, 4.0)
    return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BILINEAR), s


def _region_shape(reg_mask, bbox, scale):
    """Shape dict of one region (reg_mask is the region's bbox-sized boolean image)."""
    r0, c0 = bbox[0], bbox[1]
    filled = ndi.binary_fill_holes(reg_mask)
    p = regionprops(filled.astype(np.uint8))[0]
    cont = max(find_contours(np.pad(filled, 1).astype(float), 0.5), key=len)
    cont = approximate_polygon(cont, tolerance=0.5) - 1
    ry, rx = np.nonzero(filled)
    ax = np.linalg.eigh(np.cov(np.vstack([rx, ry])) + 1e-9 * np.eye(2))[1][:, -1]
    major, minor = p.axis_major_length, max(p.axis_minor_length, 1e-3)
    return {
        "contour": [[round((c + c0) / scale, 1), round((rr + r0) / scale, 1)] for rr, c in cont],
        "area": round(float(filled.sum()) / scale ** 2, 1),
        "elongation": round(float(major / minor), 2),
        "orientation": round(float((np.degrees(np.arctan2(-ax[1], ax[0])) + 90) % 180 - 90), 1),
        "axis": [round(float(ax[0]), 4), round(float(ax[1]), 4)],
        "solidity": round(float(p.solidity), 3),
        "rosette": False,
        "leak": False,
    }


def _collect(lab, strength_img, scale, min_area, max_area, min_solidity=0.0, keep=None):
    spots, shapes = [], []
    for reg in regionprops(lab):
        if not (min_area <= reg.area <= max_area) or reg.solidity < min_solidity:
            continue
        if keep is not None and not keep(reg):
            continue
        y, x = reg.centroid
        strength = float(strength_img[lab == reg.label].mean())
        spots.append((x / scale, y / scale, np.sqrt(reg.area / np.pi) / scale, round(strength, 3)))
        shapes.append(_region_shape(reg.image, reg.bbox, scale))
    return spots, shapes


def merge_split(m, close_r=0, split_r=0):
    """Light morphological clean-up of a binary spot mask, returns labels.

    close_r: closing with a disk of this radius joins fragments of one spot (cut by a glare line, a crease)
             while keeping the outline; holes are filled.
    split_r: spots joined only by a neck thinner than ~2 x split_r are separated: erosion leaves one core per
             spot, the cores are grown back by watershed inside the original mask (outline kept). Small spots
             that vanish in the erosion keep their own label.
    """
    if close_r > 0:
        m = ndi.binary_closing(m, structure=disk(close_r), border_value=0)
        m = ndi.binary_fill_holes(m)
    if split_r <= 0:
        return label(m)
    cores = label(ndi.binary_erosion(m, structure=disk(split_r)))
    whole = label(m)
    covered = np.unique(whole[cores > 0])
    lost = np.isin(whole, covered, invert=True) & (whole > 0)  # spots too small to survive the erosion
    lost_lab = label(lost)
    markers = cores.copy()
    markers[lost] = lost_lab[lost] + cores.max()
    return watershed(-ndi.distance_transform_edt(m), markers, mask=m)


def salamander(im, max_side=1000, hue_min=25, hue_max=65, min_sat=0.5, min_val=0.35, min_area=12, min_dark=0.35,
               close_r=0, split_r=0, **_):
    """Yellow spots (hue in degrees) that lie on the black body: at least min_dark of a thin ring around the
    spot must be dark (this removes yellow-green moss, leaves, skin). Strength = mean saturation x value.
    close_r / split_r: morphological merging of fragments / separating of touching spots (merge_split)."""
    small, s = _resize(im.convert("RGB"), max_side)
    hsv = np.asarray(small.convert("HSV"), np.float32) / 255
    h, sat, val = hsv[..., 0] * 360, hsv[..., 1], hsv[..., 2]
    m = (h >= hue_min) & (h <= hue_max) & (sat >= min_sat) & (val >= min_val)
    m = ndi.binary_opening(m, iterations=1)
    m = ndi.binary_fill_holes(m)
    dark = val < 0.25
    lab = merge_split(m, int(close_r), int(split_r))
    m = lab > 0

    def on_black_body(reg):
        r0, c0, r1, c1 = reg.bbox
        pad = max(3, int(0.3 * np.sqrt(reg.area)))
        r0, c0, r1, c1 = max(0, r0 - pad), max(0, c0 - pad), min(m.shape[0], r1 + pad), min(m.shape[1], c1 + pad)
        own = lab[r0:r1, c0:c1] == reg.label
        ring = ndi.binary_dilation(own, iterations=pad) & ~ndi.binary_dilation(own, iterations=1)
        ring &= ~m[r0:r1, c0:c1]  # neighbouring (split) spots are not background
        return not ring.any() or dark[r0:r1, c0:c1][ring].mean() >= min_dark

    max_area = 0.15 * m.size  # a huge yellow region is background, not a spot
    return _collect(lab, sat * val, s, min_area, max_area, keep=on_black_body)


def turtle(im, max_side=600, min_side=360, ridge=60, min_dist=0.035, min_area_frac=0.002, max_area_frac=0.08,
           min_solidity=0.8, min_enclosure=1.4, min_edge=0.015, **_):
    """Head scales: the sutures between scales are thin light lines -> ridge filter (Sato, light ridges).
    Scales are grown by watershed on the ridge map from the centres of the suture-free areas (markers = maxima
    of the distance to the nearest ridge pixel above the `ridge` percentile), so even a suture with gaps
    separates two scales. A scale is kept if its border runs along sutures: mean ridge response on the border
    >= min_enclosure x the response inside and >= min_edge in absolute terms (water / sand / blurry areas
    have no such border).
    Strength = that enclosure ratio."""
    small, s = _resize(im.convert("RGB"), max_side, min_side)
    g = np.asarray(small.convert("L"), np.float32) / 255
    rid = sato(g, sigmas=[1, 2, 3], black_ridges=False)
    free = rid < np.percentile(rid, ridge)
    dist = ndi.distance_transform_edt(free)
    md = max(3, int(min_dist * min(g.shape)))
    peaks = peak_local_max(dist, min_distance=md, threshold_abs=md / 2, labels=label(free))
    markers = np.zeros(g.shape, int)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    lab = watershed(rid, markers, watershed_line=True)
    ratio = np.zeros(lab.max() + 1, np.float32)
    edge_mean = np.zeros(lab.max() + 1, np.float32)
    H, W = g.shape
    for reg in regionprops(lab):
        r0, c0, r1, c1 = reg.bbox
        r0, c0, r1, c1 = max(0, r0 - 3), max(0, c0 - 3), min(H, r1 + 3), min(W, c1 + 3)
        own = lab[r0:r1, c0:c1] == reg.label
        inner = ndi.binary_erosion(own, iterations=2)
        edge = ndi.binary_dilation(own, iterations=2) & ~inner
        sub = rid[r0:r1, c0:c1]
        if inner.any() and edge.any():
            edge_mean[reg.label] = sub[edge].mean()
            ratio[reg.label] = edge_mean[reg.label] / (sub[inner].mean() + 1e-6)
    strength = ratio[lab]
    return _collect(lab, strength, s, min_area_frac * g.size, max_area_frac * g.size, min_solidity,
                    keep=lambda reg: ratio[reg.label] >= min_enclosure and edge_mean[reg.label] >= min_edge)


DETECTORS = {"salamander": salamander, "turtle": turtle}
