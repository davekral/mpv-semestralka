"""Export data for the presentation deck (outputs/deck/): the 3D map (all species + salamanders), one salamander
individual with its photos and the local spot matches (RootSIFT + RANSAC inliers) between every pair of its photos.

Needs outputs/viz/data.json (viz_export.py) and outputs/submission_best.csv.

    .venv/Scripts/python src/deck_export.py --cluster cluster_SalamanderID2025_new_20
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, OUT, load_meta  # noqa: E402
from salamander_feats import salamander_sim  # noqa: E402
from salamander_local import RATIO, extract  # noqa: E402

DS = "SalamanderID2025"
PHOTO = 900


def match(fa, fb):
    """Mutual-NN + ratio matches and RANSAC inlier mask, same as salamander_local.ransac_inliers."""
    xa, da, na, _ = fa
    xb, db, nb, sb = fb
    S = da[:na] @ db[:nb].T
    j, i2 = S.argmax(1), S.argmax(0)
    srt = np.sort(S, 1)
    d1, d2 = np.sqrt(np.clip(2 - 2 * srt[:, -1], 0, None)), np.sqrt(np.clip(2 - 2 * srt[:, -2], 0, None))
    keep = (i2[j] == np.arange(na)) & (d1 < RATIO * d2)
    pa, pb = xa[:na][keep], xb[:nb][j[keep]]
    _, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=0.015 * sb,
                                         maxIters=500, confidence=0.99)
    return pa, pb, inl.ravel().astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cluster", default=f"cluster_{DS}_new_20")
    ap.add_argument("--out", default=str(OUT / "deck"))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    viz = json.loads((OUT / "viz" / "data.json").read_text())
    meta = load_meta()
    t = meta[(meta.dataset == DS) & (meta.split == "test")].reset_index(drop=True)
    assert t.image_id.tolist() == viz[DS]["image_id"]
    sub = pd.read_csv(OUT / "submission_best.csv").set_index("image_id").cluster
    old = pd.read_csv(OUT / "submission_global.csv").set_index("image_id").cluster
    members = t.index[sub.loc[t.image_id].values == a.cluster].tolist()
    g = t.loc[members].sort_values("date")
    members = g.index.tolist()

    # photos (EXIF-transposed, same orientation as cv2 sees them) + keypoint coordinates normalised to [0, 1]
    feats, photos = {}, []
    for i in members:
        row = t.loc[i]
        im = ImageOps.exif_transpose(Image.open(DATA / row.path)).convert("RGB")
        w, h = im.size
        im.thumbnail((PHOTO, PHOTO))
        name = f"img/{row.image_id}.jpg"
        im.save(out / name, quality=84, optimize=True)
        f = extract(row.path)
        s = f[3] / max(w, h)                     # extract() resized to max side f[3]
        feats[i] = (f, (w * s, h * s))
        photos.append({"idx": int(i), "image_id": int(row.image_id), "src": name, "date": str(row.date)[:10],
                       "orientation": row.orientation, "w": im.size[0], "h": im.size[1],
                       "old_cluster": str(old.loc[row.image_id])})

    S = salamander_sim(g.image_id.values)
    pairs = []
    for (ka, ia), (kb, ib) in combinations(enumerate(members), 2):
        (fa, (wa, ha)), (fb, (wb, hb)) = feats[ia], feats[ib]
        pa, pb, inl = match(fa, fb)
        pairs.append({
            "a": ka, "b": kb, "inliers": int(inl.sum()), "putative": int(len(inl)), "miew": round(float(S[ka, kb]), 3),
            "m": [[round(float(x / wa), 4), round(float(y / ha), 4), round(float(u / wb), 4), round(float(v / hb), 4), int(k)]
                  for (x, y), (u, v), k in zip(pa, pb, inl)],
        })
        print(photos[ka]["image_id"], photos[kb]["image_id"], "inliers", inl.sum(), "of", len(inl),
              "miew", round(float(S[ka, kb]), 3))

    deck = {
        "all": {"species": viz["ALL"]["species"], "sp": viz["ALL"]["sp"], "local": viz["ALL"]["local"],
                "points": [p[:3] for p in viz["ALL"]["points"]]},
        "sal": {k: viz[DS][k] for k in ("points", "known", "orientation", "n", "clusters", "true_population")},
        "individual": {"cluster": a.cluster, "members": members, "photos": photos, "pairs": pairs,
                       "old_clusters": int(len({p["old_cluster"] for p in photos}))},
    }
    (out / "deck.json").write_text(json.dumps(deck, separators=(",", ":"), ensure_ascii=False))
    print("members", members, "old pipeline clusters", deck["individual"]["old_clusters"])


if __name__ == "__main__":
    main()
