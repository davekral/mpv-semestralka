"""Local web app for trying VLM prompts on dataset images (school Ollama models + Claude via `claude -p`).

Run:  ZCU_OLLAMA_USER=... ZCU_OLLAMA_PASS=... python app.py   ->  http://127.0.0.1:5000
"""
import io
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import pandas as pd
from flask import Flask, abort, jsonify, request, send_file
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import inspect  # noqa: E402
import threading  # noqa: E402

import canon_match  # noqa: E402
import canonical  # noqa: E402
import keypoints  # noqa: E402
import numpy as np  # noqa: E402
import patterns  # noqa: E402
import salamander_body  # noqa: E402
import shape_match  # noqa: E402
import school_models  # noqa: E402
import spot_match  # noqa: E402
import spots  # noqa: E402
import vlm  # noqa: E402
from paths import DATA  # noqa: E402

CLAUDE_MODELS = ["claude:opus", "claude:sonnet", "claude:haiku"]

app = Flask(__name__, static_folder="static", static_url_path="")
meta = pd.read_csv(DATA / "metadata.csv").fillna("")
meta_by_id = meta.set_index("image_id")
ollama = None


def school():
    global ollama
    if ollama is None:
        ollama = school_models.client()
    return ollama


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/datasets")
def datasets():
    out = {}
    for ds, g in meta.groupby("dataset"):
        out[ds] = {"splits": sorted(g.split.unique()), "n": len(g),
                   "orientations": sorted(o for o in g.orientation.unique() if o),
                   "identities": sorted(i for i in g.identity.unique() if i)}
    return jsonify(out)


@app.get("/api/images")
def images():
    m = meta
    for col in ("dataset", "split", "identity", "orientation"):
        v = request.args.get(col)
        if v:
            m = m[m[col] == v]
    if request.args.get("shuffle"):
        m = m.sample(frac=1, random_state=int(request.args["shuffle"]))
    page, size = int(request.args.get("page", 0)), int(request.args.get("size", 60))
    rows = m.iloc[page * size:(page + 1) * size]
    return jsonify({"total": len(m), "rows": rows[["image_id", "identity", "orientation", "species", "split",
                                                  "dataset", "date"]].to_dict("records")})


@lru_cache(maxsize=1500)  # ~ tens of MB of JPEG bytes at most
def thumb(image_id, side):
    im = Image.open(DATA / meta_by_id.loc[image_id].path).convert("RGB")
    im = ImageOps.contain(im, (side, side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return buf.getvalue()


@lru_cache(maxsize=256)
def body_of(image_id):
    """Salamander body orientation, from the default spot detector (independent of the sliders, so the aligned
    image and the aligned overlays always agree). None for other species or when the body is not found."""
    if PROFILE.get(meta_by_id.loc[image_id].dataset) != "salamander":
        return None
    B = salamander_body.Body(Image.open(DATA / meta_by_id.loc[image_id].path).convert("RGB"))
    return B if B.ok else None


@lru_cache(maxsize=300)
def aligned_thumb(image_id, side):
    im = body_of(image_id).aligned_image(Image.open(DATA / meta_by_id.loc[image_id].path))
    im = ImageOps.contain(im, (side, side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def align_rows(image_id, rows):
    """Salamander: move spot rows [x, y, r, c, ...(, shape)] into the head-up aligned image (in place).
    Returns (width, height, body info) of the aligned image, or None when there is no body alignment."""
    B = body_of(image_id)
    if B is None:
        return None
    x0, y0, x1, y1 = B.aligned_box()
    if rows:
        xy = B.to_aligned(np.array([r[:2] for r in rows], float))
        for r, (x, y) in zip(rows, xy):
            r[0], r[1] = round(float(x), 1), round(float(y), 1)
            sh = r[6] if len(r) > 6 else None
            if sh:
                sh = dict(sh)
                sh["contour"] = np.round(B.to_aligned(np.array(sh["contour"], float)), 1).tolist()
                r[6] = sh
    head, tail = B.to_aligned(np.array([B.head, B.tail]))
    return x1 - x0, y1 - y0, {"head": np.round(head, 1).tolist(), "tail": np.round(tail, 1).tolist(),
                              "source": B.source, "confidence": round(B.vote, 2)}


@app.get("/img/<int:image_id>")
def img(image_id):
    if image_id not in meta_by_id.index:
        abort(404)
    side = int(request.args.get("s", 220))
    if request.args.get("align") == "1" and body_of(image_id) is not None:
        return send_file(io.BytesIO(aligned_thumb(image_id, min(side, 1600))), mimetype="image/jpeg")
    if side >= 2000:
        return send_file(DATA / meta_by_id.loc[image_id].path)
    return send_file(io.BytesIO(thumb(image_id, side)), mimetype="image/jpeg")


@app.get("/api/models")
def models():
    try:
        c = school()
        vision = [m.model for m in sorted(c.list().models, key=lambda m: m.model)
                  if "vision" in (c.show(m.model).capabilities or [])]
        err = None
    except Exception as e:
        vision, err = [], f"Školní server nedostupný: {e!r}"[:300]
    return jsonify({"models": vision + CLAUDE_MODELS, "error": err})


# which pattern detector is used for which dataset; "lynx" = dark spots by LoG (+ shapes on demand),
# the others segment their elements as regions (position and shape at once)
PROFILE = {"LynxID2025": "lynx", "SalamanderID2025": "salamander", "SeaTurtleID2022": "turtle",
           "TexasHornedLizards": "lynx"}
INT_PARAMS = {"max_side", "min_side"}


def profile_of(image_id):
    return PROFILE.get(meta_by_id.loc[image_id].dataset, "lynx")


def spot_params(args, profile):
    """Numeric detector parameters from the query string, only those the profile's detector accepts."""
    fn = spots.detect if profile == "lynx" else patterns.DETECTORS[profile]
    names = set(inspect.signature(fn).parameters) - {"im"}
    if profile == "lynx":
        names |= {"max_side", "smooth"}
    params = {}
    for k in names & set(args):
        try:
            params[k] = int(float(args[k])) if k in INT_PARAMS else float(args[k])
        except ValueError:
            pass
    return params


@lru_cache(maxsize=512)
def pose(image_id):
    """Keypoints are the slow part (pose model) and do not depend on any slider -> cached."""
    im = Image.open(DATA / meta_by_id.loc[image_id].path).convert("RGB")
    return keypoints.detect(im)


@lru_cache(maxsize=256)
def _elements(image_id, params_key, profile):
    im = Image.open(DATA / meta_by_id.loc[image_id].path).convert("RGB")
    if profile == "lynx":
        return np.array(spots.detect(im, **dict(params_key))).reshape(-1, 4), None
    found, shapes = patterns.DETECTORS[profile](im, **dict(params_key))
    return np.array(found, float).reshape(-1, 4), shapes


def spots_cached(image_id, params_key):
    return _elements(image_id, params_key, profile_of(image_id))[0]


@lru_cache(maxsize=256)
def shapes_cached(image_id, params_key):
    profile = profile_of(image_id)
    found, shapes = _elements(image_id, params_key, profile)
    if shapes is not None:
        return shapes
    im = Image.open(DATA / meta_by_id.loc[image_id].path).convert("RGB")
    return spots.spot_shapes(im, [tuple(s) for s in found], **dict(params_key))


@app.get("/api/spots/<int:image_id>")
def detect_spots(image_id):
    if image_id not in meta_by_id.index:
        abort(404)
    profile = profile_of(image_id)
    key = tuple(sorted(spot_params(request.args, profile).items()))
    im = Image.open(DATA / meta_by_id.loc[image_id].path)
    t0 = time.time()
    found = spots_cached(image_id, key)
    shapes = shapes_cached(image_id, key) if request.args.get("shapes") == "1" or profile != "lynx" else None
    rows = [[round(x, 1), round(y, 1), round(r, 1), round(c, 3), None, None, shapes[k] if shapes else None]
            for k, (x, y, r, c) in enumerate(found)]
    width, height, body = im.width, im.height, None
    if request.args.get("align") == "1":
        al = align_rows(image_id, rows)
        if al:
            width, height, body = al
    return jsonify({"width": width, "height": height, "seconds": round(time.time() - t0, 2),
                    "profile": profile, "aligned": body is not None, "body": body,
                    "spots": [r[:4] for r in rows], "shapes": [r[6] for r in rows] if shapes else None})


def side_payload(image_id, sp_params, min_score, with_shapes=False):
    """Keypoints, torso grid and spots (image + canonical coords, optionally shapes) of one image."""
    im = Image.open(DATA / meta_by_id.loc[image_id].path)
    kp, sc = pose(image_id)
    key = tuple(sorted(sp_params.items()))
    sp = spots_cached(image_id, key)
    shapes = shapes_cached(image_id, key) if with_shapes else None
    T = canonical.Torso(np.asarray(im.convert("L")), kp, sc, min_score=min_score)
    out = {"image_id": image_id, "width": im.width, "height": im.height, "torso_ok": bool(T.ok),
           "orientation": meta_by_id.loc[image_id].orientation, "identity": meta_by_id.loc[image_id].identity,
           "keypoints": [[round(float(x), 1), round(float(y), 1), round(float(s), 3)] for (x, y), s in zip(kp, sc)],
           "skeleton": [[keypoints.K[a], keypoints.K[b]] for a, b in keypoints.SKELETON],
           "names": keypoints.NAMES, "grid": [], "spots": []}
    canon = None
    if T.ok:
        lines = [np.c_[np.full(25, u), np.linspace(0, 1, 25)] for u in np.linspace(0, 1, 5)]
        lines += [np.c_[np.linspace(0, 1, 25), np.full(25, v)] for v in np.linspace(0, 1, 5)]
        out["grid"] = [np.round(T.from_uv(line), 1).tolist() for line in lines]
        uv, ok = T.to_uv(sp[:, :2]) if len(sp) else (np.zeros((0, 2)), np.zeros(0, bool))
        feats = canon_match.canonical_shape_features(T, shapes) if shapes is not None else None
        canon = np.c_[uv, sp[:, 3]] if feats is None else np.c_[uv, sp[:, 3], feats]
        canon = canon[ok]
        canon_idx = np.nonzero(ok)[0]
    for k, (x, y, r, c) in enumerate(sp):
        row = [round(x, 1), round(y, 1), round(r, 1), round(c, 3), None, None, None]
        if T.ok and ok[k]:
            row[4:6] = [round(float(uv[k, 0]), 4), round(float(uv[k, 1]), 4)]
        if shapes is not None and shapes[k]:
            sh = dict(shapes[k])
            if T.ok and not np.isnan(feats[k, 0]):
                sh["area_rel"] = round(float(feats[k, 0]), 6)  # area / torso area
                sh["orient_body"] = round(float(feats[k, 2]), 1)  # major axis vs shoulder->hip axis
            row[6] = sh
        out["spots"].append(row)
    return out, canon, (canon_idx if T.ok else None)


def plain_payload(image_id, sp_params, with_shapes, align=False):
    """Spots of one image for the invariant matching (salamanders, turtles, ...). With align, salamander
    overlays are given in the head-up aligned image (display only, matching uses the original coordinates)."""
    im = Image.open(DATA / meta_by_id.loc[image_id].path)
    key = tuple(sorted(sp_params.items()))
    sp = spots_cached(image_id, key)
    shapes = shapes_cached(image_id, key) if with_shapes else None
    out = {"image_id": image_id, "width": im.width, "height": im.height, "torso_ok": True,
           "orientation": meta_by_id.loc[image_id].orientation, "identity": meta_by_id.loc[image_id].identity,
           "keypoints": [], "skeleton": [], "names": [], "grid": [], "aligned": False, "body": None,
           "spots": [[round(x, 1), round(y, 1), round(r, 1), round(c, 3), None, None,
                      shapes[k] if shapes is not None else None] for k, (x, y, r, c) in enumerate(sp)]}
    if align:
        al = align_rows(image_id, out["spots"])
        if al:
            out["width"], out["height"], out["body"] = al
            out["aligned"] = True
    return out, sp, shapes


def compute_pair(a, b, args):
    """Pattern comparison of images a, b with the parameters in `args` (query-string like mapping).
    Lynx pairs: canonical torso coordinates; everything else: invariant triangle matching."""
    t0 = time.time()
    if not (meta_by_id.loc[a].dataset == meta_by_id.loc[b].dataset == "LynxID2025"):
        return invariant_pair(a, b, args, t0)
    sp = spot_params(args, "lynx")
    min_score = float(args.get("min_score", 0.3))
    with_shapes = args.get("shapes") == "1" or args.get("use_shape") == "1"
    pa, ca, ia = side_payload(a, sp, min_score, with_shapes)
    pb, cb, ib = side_payload(b, sp, min_score, with_shapes)
    shape = None
    if with_shapes and args.get("use_shape") == "1":
        shape = {k: float(args[k]) for k in ("area_tol", "elong_tol", "orient_tol") if k in args}
    n, pairs = canon_match.score(ca, cb, radius=float(args.get("radius", 0.12)), thr=float(args.get("thr", 0.03)),
                                 n_spots=int(float(args.get("n_spots", 80))), return_pairs=True, shape=shape)
    # matched pairs as indices into each side's full "spots" list
    matches = [[int(ia[i]), int(ib[j])] for i, j in pairs] if n else []
    return {"A": pa, "B": pb, "score": int(n), "matches": matches, "mode": "canonical",
            "n_torso": [0 if ca is None else len(ca), 0 if cb is None else len(cb)],
            "seconds": round(time.time() - t0, 2)}


def invariant_pair(a, b, args, t0):
    """Triangle matching + RANSAC in image coordinates (no alignment), optional shape filter."""
    with_shapes = args.get("shapes") == "1" or args.get("use_shape") == "1" or profile_of(a) != "lynx"
    align = args.get("align") == "1"
    if args.get("method") in ("shape", "top3"):
        with_shapes = True
    pa, sa, sha = plain_payload(a, spot_params(args, profile_of(a)), with_shapes, align)
    pb, sb, shb = plain_payload(b, spot_params(args, profile_of(b)), with_shapes, align)
    if args.get("method") == "top3":
        # only the k largest spots: shape (rotated) + one common rotation + layout of their centres
        k = int(float(args.get("n_top", 3)))
        min_area = float(args.get("min_area_px", 0))
        score, d = shape_match.top_k(
            sha, shb, k=k, step=float(args.get("step", 10)), use_angle=args.get("consistent", "1") == "1",
            angle_tol=float(args.get("angle_tol", 30)), use_geom=args.get("geom", "1") == "1",
            geom_tol=float(args.get("geom_tol", 0.15)), min_area=min_area, return_detail=True)
        info = []
        for i, j, iou, angle, ratio in d["matches"]:
            poly_a, poly_b = shape_match.overlay_polygons(sha[i], shb[j], angle)
            info.append({"iou": round(iou, 3), "angle": angle, "ratio": round(ratio, 2),
                         "poly_a": poly_a, "poly_b": poly_b})
        top = lambda shapes: [p[0] for p in sorted(shape_match.prepare(shapes, min_area), key=lambda p: -p[2])[:k]]
        rnd = lambda v: None if v is None else round(float(v), 3)
        return {"A": pa, "B": pb, "score": round(float(score), 4), "mode": "top3",
                "matches": [[int(i), int(j)] for i, j, *_ in d["matches"]], "match_info": info,
                "top": [top(sha), top(shb)], "n_torso": [len(sa), len(sb)],
                "breakdown": {"mean_iou": rnd(d.get("mean_iou")), "spread": rnd(d.get("spread")),
                              "resid": rnd(d.get("resid")), "geom_angle": rnd(d.get("geom_angle")),
                              "f_angle": rnd(d.get("f_angle")), "f_geom": rnd(d.get("f_geom"))},
                "seconds": round(time.time() - t0, 2)}
    if args.get("method") == "shape":
        # spot-by-spot by shape only, rotating each spot around its centre (+ common rotation / size check)
        n, detail = shape_match.match(
            sha, shb, min_area=float(args.get("min_area_px", 0)), iou_thr=float(args.get("iou_thr", 0.9)),
            step=float(args.get("step", 10)), consistent=args.get("consistent", "1") == "1",
            angle_tol=float(args.get("angle_tol", 25)), scale_tol=float(args.get("scale_tol", 1.6)),
            return_detail=True)
        info = []
        for i, j, iou, angle, ratio in detail:
            poly_a, poly_b = shape_match.overlay_polygons(sha[i], shb[j], angle)
            info.append({"iou": round(iou, 3), "angle": angle, "ratio": round(ratio, 2),
                         "poly_a": poly_a, "poly_b": poly_b})
        return {"A": pa, "B": pb, "score": int(n), "matches": [[int(i), int(j)] for i, j, *_ in detail],
                "match_info": info, "mode": "shape", "n_torso": [len(sa), len(sb)],
                "n_usable": [len(shape_match.prepare(sha)), len(shape_match.prepare(shb))],
                "seconds": round(time.time() - t0, 2)}
    kw = {"n_spots": int(float(args.get("n_spots", 60))), "eps": float(args.get("eps", 0.015)),
          "thr": float(args.get("thr", 0.03)), "model": args.get("model", "similarity"),
          "mirror": args.get("mirror") == "1"}
    if args.get("use_shape") == "1" and sha is not None and shb is not None:
        kw.update(fa=spot_match.shape_features(sha), fb=spot_match.shape_features(shb),
                  area_tol=float(args.get("area_tol", 2.0)), elong_tol=float(args.get("elong_tol", 1.6)))
    n, pairs = spot_match.match(sa, sb, **kw)
    return {"A": pa, "B": pb, "score": int(n), "matches": [[int(i), int(j)] for i, j in pairs],
            "mode": "invariant", "n_torso": [len(sa), len(sb)], "seconds": round(time.time() - t0, 2)}


@app.get("/api/canon_pair")
def canon_pair():
    a, b = int(request.args["a"]), int(request.args["b"])
    for i in (a, b):
        if i not in meta_by_id.index:
            abort(404)
    return jsonify(compute_pair(a, b, request.args))


# ---------- evaluation on labelled pairs (runs in a background thread, polled by the page) ----------
EVAL_DATASETS = ["LynxID2025", "SalamanderID2025", "SeaTurtleID2022"]  # TexasHornedLizards has no labels
jobs = {}


def sample_pairs(dataset, n, seed):
    """Half positives (same individual, same orientation), half negatives (other individual, same orientation)."""
    m = meta[(meta.dataset == dataset) & (meta.split == "train")].reset_index(drop=True)
    orient = m.orientation.replace("", "?")
    rng = np.random.default_rng(seed)
    groups = m.groupby([m.identity, orient]).indices
    multi = [k for k, v in groups.items() if len(v) > 1]
    pairs = []
    for _ in range(n // 2):
        i, j = rng.choice(groups[multi[rng.integers(len(multi))]], 2, replace=False)
        pairs.append((int(m.image_id[i]), int(m.image_id[j]), 1))
    for _ in range(n - n // 2):
        i = rng.integers(len(m))
        other = np.nonzero((m.identity != m.identity[i]).values & (orient == orient[i]).values)[0]
        pairs.append((int(m.image_id[i]), int(m.image_id[rng.choice(other)]), 0))
    return [pairs[k] for k in rng.permutation(len(pairs))]


def row_info(i):
    r = meta_by_id.loc[i]
    return {"image_id": int(i), "identity": r.identity, "orientation": r.orientation, "species": r.species,
            "split": r.split, "dataset": r.dataset, "date": r.date}


def run_eval(job, args):
    for k, (a, b, y) in enumerate(job["pairs_in"]):
        if job["cancel"]:
            job["status"] = "cancelled"
            return
        try:
            r = compute_pair(a, b, args)
            res = {"score": r["score"], "n": r["n_torso"], "mode": r["mode"]}
        except Exception as e:  # one broken image must not stop the whole evaluation
            res = {"score": 0, "n": [0, 0], "error": repr(e)[:200]}
        job["results"].append({"a": a, "b": b, "y": y, **res})
        job["done"] = k + 1
    job["status"] = "done"


@app.post("/api/eval")
def eval_start():
    req = request.get_json()
    dataset, n, seed = req["dataset"], max(2, min(int(req.get("n", 40)), 1000)), int(req.get("seed", 0))
    if dataset not in EVAL_DATASETS:
        abort(400)
    for j in jobs.values():  # one evaluation at a time (CPU / memory)
        j["cancel"] = True
    pairs = sample_pairs(dataset, n, seed)
    job_id = f"{len(jobs) + 1}"
    job = {"id": job_id, "dataset": dataset, "status": "running", "done": 0, "total": len(pairs), "cancel": False,
           "pairs_in": pairs, "results": [], "args": {k: str(v) for k, v in req.get("params", {}).items()},
           "images": {i: row_info(i) for a, b, _ in pairs for i in (a, b)}}
    jobs[job_id] = job
    threading.Thread(target=run_eval, args=(job, job["args"]), daemon=True).start()
    return jsonify({"id": job_id, "total": len(pairs)})


@app.get("/api/eval/<job_id>")
def eval_status(job_id):
    job = jobs.get(job_id) or abort(404)
    since = int(request.args.get("since", 0))
    return jsonify({"id": job_id, "status": job["status"], "done": job["done"], "total": job["total"],
                    "dataset": job["dataset"], "results": job["results"][since:],
                    "images": job["images"] if since == 0 else None})


@app.post("/api/eval/<job_id>/cancel")
def eval_cancel(job_id):
    job = jobs.get(job_id) or abort(404)
    job["cancel"] = True
    return jsonify({"ok": True})


@app.post("/api/run")
def run():
    req = request.get_json()
    model, prompt, ids = req["model"], req["prompt"], [int(i) for i in req["image_ids"]]
    schema = req.get("schema")
    paths = [DATA / meta_by_id.loc[i].path for i in ids]
    t0 = time.time()
    try:
        if model.startswith("claude:"):
            # Claude CLI reads the images itself, so it gets the file paths in the prompt
            listing = "\n".join(f"Image {chr(65 + k)}: {p}" for k, p in enumerate(paths))
            full = f"{prompt}\n\nRead these images (in this order):\n{listing}" if paths else prompt
            ans, cost = vlm.ask(full, schema, model.split(":", 1)[1], timeout=900)
            raw = ans if isinstance(ans, str) else json.dumps(ans, ensure_ascii=False)
            extra = {"cost_usd_equiv": cost}
        else:
            opts = {"temperature": float(req.get("temperature", 0))}
            r = school().chat(model=model, format=schema, options=opts,
                              messages=[{"role": "user", "content": prompt, "images": [str(p) for p in paths]}])
            raw = r.message.content
            extra = {"eval_tokens": r.eval_count, "prompt_tokens": r.prompt_eval_count}
    except Exception as e:
        return jsonify({"error": repr(e)[:2000], "seconds": round(time.time() - t0, 1)}), 500
    parsed = None
    if schema is not None:
        try:
            parsed = json.loads(raw)
        except ValueError:
            pass
    return jsonify({"raw": raw, "parsed": parsed, "seconds": round(time.time() - t0, 1), **extra})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, threaded=True)
