#!/usr/bin/env python3
"""Download the MediaPipe files the web app needs, so the demo runs without internet.

    python scripts/fetch_web_assets.py          # about 25 MB, once, with internet

By default web/app.js loads MediaPipe Tasks Vision (JavaScript bundle and WASM)
from jsDelivr and the HandLandmarker model from Google's storage. When
web/vendor/ holds local copies, the page uses those instead, and nothing but
the local server is contacted. The files are Apache-2.0 (MediaPipe); web/vendor/
is gitignored, so run this on the machine that gives the demo.
"""
import argparse
import os
import sys
import urllib.request

VERSION = "0.10.14"  # keep in step with CDN in web/app.js
CDN = f"https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@{VERSION}"
FILES = {
    "vision_bundle.mjs": f"{CDN}/vision_bundle.mjs",
    "wasm/vision_wasm_internal.js": f"{CDN}/wasm/vision_wasm_internal.js",
    "wasm/vision_wasm_internal.wasm": f"{CDN}/wasm/vision_wasm_internal.wasm",
    "wasm/vision_wasm_nosimd_internal.js": f"{CDN}/wasm/vision_wasm_nosimd_internal.js",
    "wasm/vision_wasm_nosimd_internal.wasm": f"{CDN}/wasm/vision_wasm_nosimd_internal.wasm",
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
                            "float16/1/hand_landmarker.task",
}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "web", "vendor"))
    ap.add_argument("--force", action="store_true", help="download again even if a file exists")
    args = ap.parse_args()
    for name, url in FILES.items():
        path = os.path.join(args.out, name)
        if os.path.exists(path) and not args.force:
            print(f"have {name}")
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        if not data:
            sys.exit(f"empty download: {url}")
        with open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
        print(f"got {name} ({len(data) / 1e6:.1f} MB)")
    print(f"done: {args.out}. Reload the page to use them.")


if __name__ == "__main__":
    main()
