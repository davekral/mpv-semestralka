"""Salamander body detection and orientation (head up), classical CV on CPU.

Body mask = dark pixels (black skin) + yellow spots, closed, the component that carries most of the spots.
Body axis = principal axis of the mask (falls back to the spots' axis when the body merges with a dark
background). Head end = the end with more body mass and bigger yellow spots (head + parotoid glands are wide
and carry big patches, the tail is thin with small spots).

Body frame: origin at the head end of the axis, u = along the body towards the tail, v = across, both in
units of body length; Aligned image = photo rotated head-up and cropped to the body.
"""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.measure import label

import patterns


class Body:
    def __init__(self, im, spots=None, max_side=800, dark_val=0.3):
        """spots: optional (x, y, r, strength) list of the yellow spots (patterns.salamander), image pixels."""
        self.ok = False
        self.W, self.H = im.size
        if spots is None:
            spots = patterns.salamander(im)[0]
        sp = np.asarray(spots, float).reshape(-1, 4)
        if len(sp) < 3:
            return
        small, s = patterns._resize(im.convert("RGB"), max_side)
        hsv = np.asarray(small.convert("HSV"), np.float32) / 255
        val = hsv[..., 2]
        spot_mask = np.zeros(val.shape, bool)
        yy, xx = np.mgrid[:val.shape[0], :val.shape[1]]
        for x, y, r, _ in sp:  # rough discs at the spot positions (seeds for picking the body component)
            cx, cy, rr = x * s, y * s, max(2, r * s)
            y0, y1, x0, x1 = int(max(0, cy - rr)), int(cy + rr + 1), int(max(0, cx - rr)), int(cx + rr + 1)
            spot_mask[y0:y1, x0:x1] |= (yy[y0:y1, x0:x1] - cy) ** 2 + (xx[y0:y1, x0:x1] - cx) ** 2 <= rr ** 2
        body = (val < dark_val) | spot_mask
        body = ndi.binary_closing(body, iterations=3)
        body = ndi.binary_fill_holes(body)
        body = ndi.binary_opening(body, iterations=2)
        lab = label(body)
        hits = np.bincount(lab[spot_mask], minlength=lab.max() + 1)
        hits[0] = 0
        if hits.max() == 0:
            return
        body = lab == hits.argmax()
        self.mask_frac = float(body.mean())
        w = sp[:, 2] ** 2  # spot area ~ r^2
        if self.mask_frac < 0.4:
            ys, xs = np.nonzero(body)
            pts = np.c_[xs, ys] / s
            self.source = "body"
        else:  # body merged with a dark background -> axis from the spots alone
            pts = sp[:, :2]
            self.source = "spots"
        c = pts.mean(0)
        evals, evecs = np.linalg.eigh(np.cov((pts - c).T) + 1e-9 * np.eye(2))
        e = evecs[:, -1]
        t = (pts - c) @ e
        lo, hi = np.percentile(t, [1, 99])
        if hi - lo < 10:
            return
        # head end: more body mass and more spot area in the outer 30 % of the axis
        q = 0.3 * (hi - lo)
        mass_lo, mass_hi = (t < lo + q).sum(), (t > hi - q).sum()
        ts = (sp[:, :2] - c) @ e
        spot_lo, spot_hi = w[ts < lo + q].sum(), w[ts > hi - q].sum()
        vote = np.log((mass_hi + 1) / (mass_lo + 1)) + np.log((spot_hi + 1) / (spot_lo + 1))
        if vote > 0:  # the head is at the "hi" end -> flip so that u grows from head to tail
            e, lo, hi = -e, -hi, -lo
        self.e = e                              # unit vector head -> tail (image coords, y down)
        self.n = np.array([-e[1], e[0]])        # across the body
        self.c = c
        self.head = c + lo * e
        self.tail = c + hi * e
        self.L = float(hi - lo)
        self.height = self.L                    # canonical_shape_features() divides areas by L * height
        self.width = float(np.percentile(np.abs((pts - c) @ self.n), 95) * 2)
        self.vote = float(abs(vote))
        self.ok = True

    def to_uv(self, xy):
        """Image points -> body frame (u from head 0 to tail 1, v across), all in body lengths."""
        d = np.asarray(xy, float).reshape(-1, 2) - self.head
        return np.c_[d @ self.e, d @ self.n] / self.L

    # ---- aligned image: rotated head-up, cropped to the body ----
    def angle(self):
        """PIL rotation angle (deg, counter-clockwise) that turns the head->tail vector to point down."""
        # _rot maps d -> (dx cos + dy sin, -dx sin + dy cos); sin = -e_x, cos = e_y sends e onto (0, 1)
        return float(np.degrees(np.arctan2(-self.e[0], self.e[1])))

    def aligned_box(self, margin=0.12):
        """Crop box (integer pixels, in the rotated, expanded image) around the body."""
        half_w = max(self.width / 2, 0.12 * self.L) * (1 + margin) + margin * self.L
        p0 = self._rot(self.head[None])[0]
        box = (p0[0] - half_w, p0[1] - margin * self.L, p0[0] + half_w, p0[1] + (1 + margin) * self.L)
        return tuple(int(round(v)) for v in box)

    def _rot(self, xy):
        """Image points -> coordinates in Image.rotate(angle, expand=True) of this photo."""
        th = np.radians(self.angle())
        cos, sin = np.cos(th), np.sin(th)
        corners = np.array([[0, 0], [self.W, 0], [0, self.H], [self.W, self.H]], float) - [self.W / 2, self.H / 2]
        rc = np.c_[corners[:, 0] * cos + corners[:, 1] * sin, -corners[:, 0] * sin + corners[:, 1] * cos]
        nw, nh = np.ceil(rc.max(0) - rc.min(0))
        d = np.asarray(xy, float).reshape(-1, 2) - [self.W / 2, self.H / 2]
        return np.c_[d[:, 0] * cos + d[:, 1] * sin + nw / 2, -d[:, 0] * sin + d[:, 1] * cos + nh / 2]

    def to_aligned(self, xy):
        """Image points -> pixel coordinates in aligned_image()."""
        x0, y0, _, _ = self.aligned_box()
        return self._rot(xy) - [x0, y0]

    def aligned_image(self, im):
        rot = im.convert("RGB").rotate(self.angle(), resample=Image.BILINEAR, expand=True)
        return rot.crop(self.aligned_box())
