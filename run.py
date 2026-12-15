"""One-step reproduction of the final submission (Kaggle public LB 0.74257).

    python run.py                 # quick: download precomputed embeddings from the GitHub release and cluster
                                  #        (CPU only, no images needed, ~1-2 min) -> outputs/submission.csv
    python run.py --full          # recompute everything from the images on a GPU (~1 h), using the released
                                  #        fine-tuned weights
    python run.py --full --train  # same, but also re-train the three fine-tuned MiewID models (+~35 min)

At the end the result is compared with the submitted file outputs/submission_v3.csv (ARI per species).
See README.md for the setup (venv, torch with CUDA, Kaggle data).
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
PY = sys.executable
REPO, TAG = "davekral/mpv-semestralka", "v1.0"
COMPETITION = "animal-clef-26-zcu-fav"
PARAMS = OUT / "params_v3.json"
REFERENCE = OUT / "submission_v3.csv"

# release assets: name -> (local path, sha256)
EMBEDDINGS = {
    "features_mega.npz": (OUT / "features_mega.npz",
        "73523a347ed7d58c1d12122f4f37a9d1cc34a9ca72cb84817521b75633d25955"),
    "features_miew.npz": (OUT / "features_miew.npz",
        "cad95078ef4af47aa944263b7f83bb05a1836a59bd8341750469b17b336ff764"),
    "sal_rot_miew.npz": (OUT / "sal_rot_miew.npz",
        "3b65b947175fc779e719898f95ea426f94a0312b2ce75e0eb0b390de35782062"),
    "LynxID2025_full.npz": (OUT / "ft" / "LynxID2025_full.npz",
        "955153d06dc8e53290c46fd4ee4e1876c830ceaf27ac6c3b1350d2c6f7f9bd6e"),
    "SalamanderID2025_B_full.npz": (OUT / "ft" / "SalamanderID2025_B_full.npz",
        "a3a5c66789f0a36e5db07324e5c3881b23b103ecbf95256121e30bb59b3005e3"),
    "SeaTurtleID2022_full.npz": (OUT / "ft" / "SeaTurtleID2022_full.npz",
        "d064b1d1665e22656473bc17394a0ca457e99459cabf64617d5ce46a50b13da3"),
}
WEIGHTS = {
    "LynxID2025_full.pt": (OUT / "models" / "LynxID2025_full.pt",
        "d468f5a9e4ae3ae838c8a76d6b1e69b46d05ca8da8c1eb19f923458bf1a969d4"),
    "SalamanderID2025_B_full.pt": (OUT / "models" / "SalamanderID2025_B_full.pt",
        "ce904716607dd60734c2ac1a11623dc935c93421c709b3ed991d8ccd2e83a152"),
    "SeaTurtleID2022_full.pt": (OUT / "models" / "SeaTurtleID2022_full.pt",
        "5048880a4675420ef04c3afa7f9c79c5f085f2aea519b3fcc99b07c23c4ed50c"),
}
FINETUNE = [  # the three final models used by params_v3.json
    ["--ds", "LynxID2025", "--tag", "full"],
    ["--ds", "SalamanderID2025", "--tag", "B_full", "--rot", "180", "--epochs", "25", "--min_imgs", "1"],
    ["--ds", "SeaTurtleID2022", "--tag", "full", "--epochs", "8"],
]


def step(title):
    print(f"\n=== {title} ===", flush=True)


def run(*args):
    show = [str(Path(a).relative_to(ROOT)) if isinstance(a, Path) and a.is_relative_to(ROOT) else str(a) for a in args]
    print("$ python", " ".join(show), flush=True)
    subprocess.run([PY, *map(str, args)], cwd=ROOT, check=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def download(assets):
    """Fetch release assets that are missing. Public repo: plain HTTPS; private repo: GitHub CLI (`gh auth login`)."""
    for name, (path, digest) in assets.items():
        if path.exists() and (digest is None or sha256(path) == digest):
            print(f"ok      {path.relative_to(ROOT)}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://github.com/{REPO}/releases/download/{TAG}/{name}"
        print(f"get     {name}", flush=True)
        try:
            tmp = path.with_suffix(path.suffix + ".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(path)
        except Exception as e:  # private repo -> 404 without a token
            if shutil.which("gh") is None:
                sys.exit(f"Cannot download {url} ({e}). Install the GitHub CLI and run `gh auth login`, "
                         f"or download the release assets of {TAG} manually into {path.parent}.")
            subprocess.run(["gh", "release", "download", TAG, "-R", REPO, "-p", name, "-D", str(path.parent),
                            "--clobber"], check=True)
        if digest and sha256(path) != digest:
            sys.exit(f"Checksum mismatch: {path}")


def ensure_images():
    if (DATA / "images").is_dir():
        print("ok      data/images")
        return
    zip_path = DATA / "data.zip"
    if not zip_path.exists():
        if shutil.which("kaggle") is None:
            sys.exit("data/images is missing. Download the competition data (needs a Kaggle account and the rules "
                     f"accepted):\n  pip install kaggle\n  kaggle competitions download -c {COMPETITION} -p data\n"
                     "then run this script again (it unpacks data/data.zip).")
        subprocess.run(["kaggle", "competitions", "download", "-c", COMPETITION, "-p", str(DATA)], check=True)
        zips = sorted(DATA.glob("*.zip"))
        zips[0].rename(zip_path)
    print("unzip   data/data.zip", flush=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA)
    if not (DATA / "images").is_dir():
        found = [p for p in DATA.rglob("images") if p.is_dir()]
        if not found:
            sys.exit("data/images not found after unpacking data/data.zip")
        found[0].rename(DATA / "images")


def compare():
    """ARI per species between the new submission and the submitted reference."""
    import pandas as pd
    from sklearn.metrics import adjusted_rand_score
    meta = pd.read_csv(DATA / "metadata.csv")
    new = pd.read_csv(OUT / "submission.csv").set_index("image_id").cluster
    ref = pd.read_csv(REFERENCE).set_index("image_id").cluster
    print(f"\nComparison with {REFERENCE.relative_to(ROOT)} (submitted, Kaggle public LB 0.74257):")
    for ds, g in meta[meta.split == "test"].groupby("dataset"):
        ids = g.image_id.values
        print(f"  {ds:20s} ARI {adjusted_rand_score(ref.loc[ids], new.loc[ids]):.4f}")
    same = new.sort_index().equals(ref.sort_index())  # content, not bytes (git may change line endings)
    print("  identical file:", "YES" if same else "no (small differences are possible after recomputing on a GPU)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="recompute everything from the images (GPU)")
    ap.add_argument("--train", action="store_true", help="with --full: re-train the fine-tuned models too")
    a = ap.parse_args()
    src = ROOT / "src"

    if not a.full:
        step("1/2 precomputed embeddings from the GitHub release")
        download(EMBEDDINGS)
    else:
        step("1/7 data")
        ensure_images()
        step("2/7 global embeddings: MegaDescriptor-L-384 + MiewID-msv3 (orig + flip)")
        run(ROOT / "kernels" / "01_features" / "features.py")
        step("3/7 salamanders: MiewID at 8 rotations")
        run(src / "salamander_feats.py")
        step("4/7 fine-tuned MiewID (ArcFace) per species")
        if a.train:
            for args in FINETUNE:
                run(src / "finetune.py", *args, "--meta", "data/metadata.csv")
        else:
            download(WEIGHTS)
            run(src / "embed_ft.py", "--all")
        step("5/7 local matching: lynx (ALIKED + LightGlue on MiewID top-50)")
        run(src / "lynx_local.py")
        step("6/7 local matching: salamanders (RootSIFT on spots + RANSAC) and lizards (RootSIFT on belly + RANSAC)")
        run(src / "salamander_local.py")
        run(src / "lizard_local.py")

    step(("2/2" if not a.full else "7/7") + " similarity + clustering -> outputs/submission.csv")
    run(src / "predict.py", "--params", PARAMS, "--out", OUT / "submission.csv")
    compare()


if __name__ == "__main__":
    main()
