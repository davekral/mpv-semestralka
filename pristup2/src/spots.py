"""Classical dark-spot detection on lynx coats (no deep learning, runs on CPU in well under a second).

Lynx images have the background removed (black), so the animal mask is simply "not black".
Pipeline: grayscale -> local contrast normalisation (CLAHE) inside the animal -> LoG blob detection on the
inverted image (dark spots = bright blobs) -> keep blobs that are clearly darker than their surrounding ring.
spot_shapes() then segments every detected spot (local threshold) and measures its shape.
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage import exposure
from skimage.feature import blob_log
from skimage.measure import approximate_polygon, find_contours, label, regionprops


def animal_mask(gray, black=8, erode=6):
    m = ndi.binary_fill_holes(gray > black)
    return ndi.binary_erosion(m, iterations=erode)  # the cut-out edge is dark and would produce fake spots


def _prepare(im, max_side, smooth):
    """Downscaled, normalised grayscale gn (dark = spots) and animal mask; None if there is no animal."""
    scale = min(1.0, max_side / max(im.size))
    small = im.convert("L").resize((round(im.width * scale), round(im.height * scale)), Image.BILINEAR)
    g = np.asarray(small, np.float32) / 255
    mask = animal_mask(np.asarray(small))
    if mask.sum() < 500:
        return None
    # normalise inside the animal only, so the black background does not dominate CLAHE / ranges
    lo, hi = np.percentile(g[mask], [1, 99])
    gn = np.clip((g - lo) / max(hi - lo, 1e-3), 0, 1)
    gn = ndi.gaussian_filter(gn, smooth)  # fur texture is finer than the spots
    return scale, gn, mask


def detect(im, max_side=800, min_sigma=2.5, max_sigma=10, threshold=0.08, min_contrast=0.15, smooth=1.0):
    """Returns list of (x, y, r, contrast) in original image coordinates."""
    prep = _prepare(im, max_side, smooth)
    if prep is None:
        return []
    scale, gn, mask = prep
    # CLAHE only for finding candidates (night / low-contrast photos); contrast is checked on gn below
    inv = np.where(mask, 1 - exposure.equalize_adapthist(gn, clip_limit=0.02), 0)
    blobs = blob_log(inv, min_sigma=min_sigma, max_sigma=max_sigma, num_sigma=8, threshold=threshold, overlap=0.3)
    out = []
    H, W = gn.shape
    yy, xx = np.mgrid[:H, :W]
    for y, x, s in blobs:
        r = s * np.sqrt(2)
        if not mask[int(y), int(x)]:
            continue
        y0, y1, x0, x1 = int(max(0, y - 3 * r)), int(min(H, y + 3 * r + 1)), int(max(0, x - 3 * r)), int(min(W, x + 3 * r + 1))
        d = np.hypot(yy[y0:y1, x0:x1] - y, xx[y0:y1, x0:x1] - x)
        mk = mask[y0:y1, x0:x1]
        inner = gn[y0:y1, x0:x1][(d <= r) & mk]
        ring = gn[y0:y1, x0:x1][(d > 1.5 * r) & (d <= 2.5 * r) & mk]
        if len(inner) < 3 or len(ring) < 6:
            continue
        c = float(np.median(ring) - np.median(inner))
        if c >= min_contrast:
            out.append((x / scale, y / scale, r / scale, c))
    return out


def spot_shapes(im, found, max_side=800, smooth=1.0, **_):
    """Segment every detected spot and describe its shape.

    For each spot a local window (4.5 r) is thresholded halfway between the spot's dark core and the surrounding
    fur; the connected dark region under the spot centre is its shape. Returns a list aligned with `found` of
    dicts (or None where segmentation failed): contour [[x, y], ...] in image pixels, area (px^2), elongation
    (major / minor axis), orientation (deg, 0 = horizontal), axis (unit major-axis vector), solidity, rosette (dark ring with a lighter
    centre), leak (region ran into a bigger dark area and was clipped to 3.5 r).
    """
    prep = _prepare(im, max_side, smooth)
    if prep is None:
        return [None] * len(found)
    scale, gn, mask = prep
    H, W = gn.shape
    out = []
    for x, y, r, _c in found:
        x, y, r = x * scale, y * scale, max(r * scale, 1.5)
        R = int(np.ceil(4.5 * r)) + 2  # elongated spots are much longer than the LoG radius
        x0, y0, x1, y1 = max(0, int(x) - R), max(0, int(y) - R), min(W, int(x) + R + 1), min(H, int(y) + R + 1)
        win, mk = gn[y0:y1, x0:x1], mask[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(yy - y, xx - x)
        core, ring = win[(d <= r) & mk], win[(d > 1.5 * r) & (d <= 2.5 * r) & mk]
        if len(core) < 3 or len(ring) < 6:
            out.append(None)
            continue
        level = (np.percentile(core, 25) + np.median(ring)) / 2
        bw = (win < level) & mk
        leak = False
        lab = label(bw)
        cy, cx = int(round(y)) - y0, int(round(x)) - x0
        k = lab[cy, cx] if 0 <= cy < lab.shape[0] and 0 <= cx < lab.shape[1] else 0
        if k == 0:  # centre is light (rosette or offset spot): take the component closest to the centre
            ids = np.unique(lab[(d <= r) & (lab > 0)])
            if not len(ids):
                out.append(None)
                continue
            k = min(ids, key=lambda i: d[lab == i].min())
        reg = lab == k
        if reg.sum() > np.pi * (3.5 * r) ** 2 or reg[0].any() or reg[-1].any() or reg[:, 0].any() or reg[:, -1].any():
            reg &= d <= 3.5 * r  # merged with a neighbouring dark area / the shadow along the body edge
            leak = True
        if reg.sum() < 4:
            out.append(None)
            continue
        filled = ndi.binary_fill_holes(reg)
        p = regionprops(filled.astype(np.uint8))[0]
        cont = max(find_contours(np.pad(filled, 1).astype(float), 0.5), key=len)
        cont = approximate_polygon(cont, tolerance=0.4) - 1  # (row, col) in the padded window
        major, minor = p.axis_major_length, max(p.axis_minor_length, 1e-3)
        ry, rx = np.nonzero(filled)
        ax = np.linalg.eigh(np.cov(np.vstack([rx, ry])) + 1e-9 * np.eye(2))[1][:, -1]  # major axis (x, y)
        out.append({
            "contour": [[round((c + x0) / scale, 1), round((rr + y0) / scale, 1)] for rr, c in cont],
            "area": round(float(filled.sum()) / scale ** 2, 1),
            "elongation": round(float(major / minor), 2),
            # angle of the major axis as seen in the image: 0 = horizontal, + = counter-clockwise
            "orientation": round(float((np.degrees(np.arctan2(-ax[1], ax[0])) + 90) % 180 - 90), 1),
            "axis": [round(float(ax[0]), 4), round(float(ax[1]), 4)],
            "solidity": round(float(p.solidity), 3),
            "rosette": bool(filled.sum() - reg.sum() > 0.15 * filled.sum()),
            "leak": leak,
        })
    return out


def draw(im, spots, color=(255, 40, 40)):
    im = im.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    w = max(1, round(max(im.size) / 400))
    for x, y, r, _ in spots:
        r = max(r, 2)
        d.ellipse([x - r, y - r, x + r, y + r], outline=color, width=w)
    return im
