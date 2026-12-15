"""Copy the slide deck (outputs/deck) to presentation/ as a self-contained folder that opens from disk
(deck.json embedded in index.html, only the images the slides use), then export presentation/slides.pdf
with headless Chrome (one 1920x1080 screenshot per slide, all in-slide steps shown).

    .venv/Scripts/python exp/build_presentation.py [--no-pdf]
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC, DST = ROOT / "outputs" / "deck", ROOT / "presentation"
CHROME = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
          r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "google-chrome", "chromium"]


def build():
    html = (SRC / "index.html").read_text(encoding="utf-8")
    data = (SRC / "deck.json").read_text(encoding="utf-8")
    used = set(re.findall(r"img/[\w.-]+\.(?:jpg|png)", html + data))
    if DST.exists():
        shutil.rmtree(DST)
    (DST / "img").mkdir(parents=True)
    for f in sorted(used):
        shutil.copy2(SRC / f, DST / f)
    tag = '<script id="deck-data" type="application/json">' + data.replace("</", "<\\/") + "</script>\n"
    html = html.replace('<script type="importmap">', tag + '<script type="importmap">', 1)
    (DST / "index.html").write_text(html, encoding="utf-8")
    n = html.count('<section class="slide')
    print(f"presentation/index.html: {n} slides, {len(used)} images")
    return n


def pdf(n):
    chrome = next((c for c in CHROME if Path(c).exists() or shutil.which(c)), None)
    if not chrome:
        sys.exit("Chrome / Edge not found, skipping the PDF")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(DST)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    pages = []
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(1, n + 1):
            shot = Path(tmp) / f"{k:02d}.png"
            subprocess.run([chrome, "--headless=new", "--disable-gpu-sandbox", "--use-angle=swiftshader",
                            "--enable-unsafe-swiftshader", "--hide-scrollbars", "--window-size=1920,1080",
                            "--virtual-time-budget=15000", f"--user-data-dir={tmp}/profile",
                            f"--screenshot={shot}", f"http://127.0.0.1:{port}/index.html?print#slide-{k}"],
                           check=True, capture_output=True)
            pages.append(Image.open(shot).convert("RGB"))
            print("slide", k, flush=True)
        pages[0].save(DST / "slides.pdf", save_all=True, append_images=pages[1:], resolution=150)
    srv.shutdown()
    print("presentation/slides.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args()
    n = build()
    if not a.no_pdf:
        pdf(n)
