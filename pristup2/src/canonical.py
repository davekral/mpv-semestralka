"""Canonical torso coordinates for side views: straightens the lynx body so spots can be compared by body position.

  u = position along the shoulder -> hip axis (0 = shoulder, 1 = hip)
  v = distance below the back line (dorsal contour of the silhouette) / torso height
The back line is traced on the silhouette perpendicular to the axis, so a bent back is straightened out.
Legs are not used (they move the most when walking); left and right flank are separate coordinate systems
and must only be compared with the same side.
"""
import numpy as np
from scipy import ndimage as ndi

from keypoints import K

U_RANGE = (-0.15, 1.15)
V_RANGE = (0.0, 1.05)


def _mean(kp, sc, names, min_score):
    idx = [K[n] for n in names if sc[K[n]] >= min_score]
    return kp[idx].mean(0) if idx else None


def _walk(mask, p, d, max_len):
    """Distance from p along direction d until the silhouette ends (0 if p is outside)."""
    t = np.arange(0, max_len, 1.0)
    q = np.round(p[None] + t[:, None] * d[None]).astype(int)
    inside = (q[:, 0] >= 0) & (q[:, 0] < mask.shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < mask.shape[0])
    inside[inside] = mask[q[inside, 1], q[inside, 0]]
    out = np.nonzero(~inside)[0]
    return float(out[0]) if len(out) else float(max_len)


class Torso:
    def __init__(self, gray, kp, sc, min_score=0.3, black=8):
        self.ok = False
        S = _mean(kp, sc, ["l_shoulder", "r_shoulder"], min_score)
        H = _mean(kp, sc, ["l_hip", "r_hip"], min_score)
        paws = _mean(kp, sc, ["l_front_paw", "r_front_paw", "l_back_paw", "r_back_paw"], min_score)
        if S is None or H is None or paws is None:
            return
        L = np.linalg.norm(H - S)
        if L < 20:
            return
        e = (H - S) / L
        n = np.array([-e[1], e[0]])
        if (paws - S) @ n < 0:  # n points towards the belly / legs
            n = -n
        mask = ndi.binary_opening(gray > black, iterations=2)
        mask = ndi.binary_fill_holes(mask)
        self.S, self.e, self.n, self.L = S, e, n, L
        self.us = np.linspace(U_RANGE[0] - 0.1, U_RANGE[1] + 0.1, 61)
        back, belly = [], []
        for u in self.us:
            p = S + u * L * e
            back.append(_walk(mask, p, -n, 2 * L))
            belly.append(_walk(mask, p, n, 2 * L))
        back, belly = np.array(back), np.array(belly)
        # torso height from the middle of the body, where the belly is not hidden by legs
        mid = (self.us > 0.3) & (self.us < 0.7) & (back > 0)
        if mid.sum() < 3:
            return
        self.height = float(np.median(back[mid] + np.minimum(belly[mid], np.median(belly[mid]))))
        self.back = ndi.median_filter(back, 5)
        self.ok = self.height > 10

    def to_uv(self, xy):
        """Image points (n, 2) -> canonical (n, 2) and a validity flag (inside the torso box)."""
        d = np.asarray(xy, float) - self.S
        u = d @ self.e / self.L
        back = np.interp(u, self.us, self.back)
        v = (d @ self.n + back) / self.height
        ok = (u >= U_RANGE[0]) & (u <= U_RANGE[1]) & (v >= V_RANGE[0]) & (v <= V_RANGE[1])
        return np.stack([u, v], 1), ok

    def from_uv(self, uv):
        uv = np.asarray(uv, float)
        back = np.interp(uv[:, 0], self.us, self.back)
        return self.S + uv[:, :1] * self.L * self.e + (uv[:, 1:] * self.height - back[:, None]) * self.n
