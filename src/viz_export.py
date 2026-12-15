"""Export data for the 3D cluster map web page.

For every dataset: test images, the similarity the pipeline actually clusters on (params file), a 3D t-SNE of
the corresponding distance, the predicted clusters (submission file) and a JPEG sprite sheet of thumbnails.
Output directory (default outputs/viz): data.json + sprite_<dataset>.jpg

    python src/viz_export.py --params outputs/params_best.json --sub outputs/submission_best.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.manifold import TSNE

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, OUT, load_meta  # noqa: E402
from predict import DEFAULT, dataset_similarity, local_matrix, similarity  # noqa: E402

THUMB, COLS = 72, 32
TRUE_POP = {"LynxID2025": 41, "SalamanderID2025": 538, "SeaTurtleID2022": 100, "TexasHornedLizards": 217}


def sprite(paths, out):
    rows = (len(paths) + COLS - 1) // COLS
    sheet = Image.new("RGB", (COLS * THUMB, rows * THUMB), (20, 22, 28))
    for k, p in enumerate(paths):
        im = ImageOps.exif_transpose(Image.open(DATA / p)).convert("RGB")
        im.thumbnail((THUMB, THUMB))
        sheet.paste(ImageOps.pad(im, (THUMB, THUMB), color=(20, 22, 28)), ((k % COLS) * THUMB, (k // COLS) * THUMB))
    sheet.save(out, quality=72, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default=str(OUT / "params_best.json"))
    ap.add_argument("--sub", default=str(OUT / "submission_best.csv"))
    ap.add_argument("--out", default=str(OUT / "viz"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    params = json.loads(Path(a.params).read_text())
    meta = load_meta()
    sub = pd.read_csv(a.sub).set_index("image_id").cluster
    data = {}
    for ds, g in meta.groupby("dataset"):
        p = {**DEFAULT, **params.get(ds, {})}
        if p.get("method") == "local_cc":  # lizards: MiewID + verified local matches for the layout
            S = similarity(g.image_id.values, 0.0) + 0.5 * local_matrix(g.image_id.values, p["local_csv"], 15)
        else:
            S = dataset_similarity(g, p)
        t = g[g.split == "test"].reset_index(drop=True)
        q = (g.split == "test").values
        S = S[np.ix_(q, q)]
        D = np.clip(S.max() - S, 0, None)
        np.fill_diagonal(D, 0)
        D = (D + D.T) / 2
        xyz = TSNE(3, metric="precomputed", init="random", perplexity=min(30, len(t) // 4), random_state=0).fit_transform(D)
        xyz = (xyz - xyz.mean(0)) / np.abs(xyz).max()
        cl = sub.loc[t.image_id].values
        codes, uniq = pd.factorize(cl)
        sizes = np.bincount(codes)
        sprite(t.path, out / f"sprite_{ds}.jpg")
        data[ds] = {
            "n": len(t), "clusters": int(len(uniq)), "true_population": TRUE_POP[ds],
            "multi": int((sizes > 1).sum()), "largest": int(sizes.max()),
            "points": [[round(float(x), 4), round(float(y), 4), round(float(z), 4), int(c)]
                       for (x, y, z), c in zip(xyz, codes)],
            "known": [bool(f"{ds}_{ds}" in str(u)) for u in uniq],  # anchored to a train identity
            "orientation": t.orientation.fillna("").tolist(),
            "image_id": t.image_id.tolist(), "thumb": THUMB, "cols": COLS,
        }
        print(ds, len(t), "images", len(uniq), "clusters", flush=True)

    # all species together: common MiewID space, so species separate on their own
    test = meta[meta.split == "test"]
    order = [ds for ds in data]
    test = pd.concat([test[test.dataset == ds] for ds in order]).reset_index(drop=True)
    S = similarity(test.image_id.values, 0.0)
    D = np.clip(1 - S, 0, None)
    np.fill_diagonal(D, 0)
    xyz = TSNE(3, metric="precomputed", init="random", perplexity=40, random_state=0).fit_transform((D + D.T) / 2)
    xyz = (xyz - xyz.mean(0)) / np.abs(xyz).max()
    codes, uniq = pd.factorize(sub.loc[test.image_id].values)
    local_idx = np.concatenate([np.arange(data[ds]["n"]) for ds in order])
    sp_idx = np.concatenate([[k] * data[ds]["n"] for k, ds in enumerate(order)])
    data["ALL"] = {
        "n": len(test), "clusters": int(len(uniq)), "true_population": sum(TRUE_POP.values()),
        "species": order, "sp": sp_idx.tolist(), "local": local_idx.tolist(),
        "points": [[round(float(x), 4), round(float(y), 4), round(float(z), 4), int(c)]
                   for (x, y, z), c in zip(xyz, codes)],
        "known": [any(f"{ds}_{ds}" in str(u) for ds in order) for u in uniq],
        "orientation": test.orientation.fillna("").tolist(), "image_id": test.image_id.tolist(),
        "thumb": THUMB, "cols": COLS,
    }
    print("ALL", len(test), "images", len(uniq), "clusters")
    (out / "data.json").write_text(json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    main()
