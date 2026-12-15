"""Extract EXIF (time, camera, GPS) from images -> data/exif.csv. Only Texas horned lizards carry EXIF."""
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ExifTags

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, load_meta  # noqa: E402

GPS_TAGS = ExifTags.GPSTAGS


def _deg(v, ref):
    d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
    return -d if ref in ("S", "W") else d


def read(path):
    im = Image.open(path)
    ex = im.getexif()
    sub = ex.get_ifd(0x8769)
    gps = {GPS_TAGS.get(k, k): v for k, v in ex.get_ifd(0x8825).items()}
    r = {"width": im.size[0], "height": im.size[1],
         "datetime": sub.get(36867) or ex.get(306), "make": ex.get(271), "model": ex.get(272),
         "software": ex.get(305)}
    try:
        r["lat"] = _deg(gps["GPSLatitude"], gps.get("GPSLatitudeRef"))
        r["lon"] = _deg(gps["GPSLongitude"], gps.get("GPSLongitudeRef"))
    except Exception:
        r["lat"] = r["lon"] = None
    return r


if __name__ == "__main__":
    meta = load_meta()
    rows = [{"image_id": i, "dataset": ds, **read(DATA / p)} for i, ds, p in zip(meta.image_id, meta.dataset, meta.path)]
    df = pd.DataFrame(rows)
    df["datetime"] = pd.to_datetime(df.datetime, format="%Y:%m:%d %H:%M:%S", errors="coerce")
    df.to_csv(DATA / "exif.csv", index=False)
    print(df.groupby("dataset")[["datetime", "make", "lat"]].agg(lambda s: s.notna().mean()).round(2))
