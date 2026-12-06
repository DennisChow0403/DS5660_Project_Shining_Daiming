#!/usr/bin/env python3
"""Assemble the FingerCoach Hugging Face Space and, with --push, upload it.

    # assemble build/space/ and try it locally (python -m server.app inside it is what the Space runs)
    python scripts/deploy_space.py --run runs/kaggle/conformer-30ep --preview-run runs/kaggle/bigru-stream-30ep-lr1e-3
    # publish (needs a Hugging Face write token: `hf auth login` or HF_TOKEN)
    python scripts/deploy_space.py --run runs/kaggle/conformer-30ep --space <user>/fingercoach --push

The Space is a Docker Space on free CPU hardware (deploy/huggingface/): the same
FastAPI server and web front end as the local demo, with the checkpoint and its
calibration in model/. Hugging Face serves it over HTTPS, which browsers require
for camera access.

--samples also ships the 24 recorded validation clips of the "Recorded samples"
tab (hand landmarks only, about 0.1 MB) so visitors can try the scorer without
fingerspelling. They derive from OpenFS (non-commercial research use) and
FSboard: decide as a team before publishing them. Without --samples the tab is empty.
"""
import argparse
import glob
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def assemble(args):
    out = args.out
    if os.path.exists(out):
        shutil.rmtree(out)
    for pattern in ("fingercoach/**/*.py", "server/*.py", "web/*"):
        for path in glob.glob(os.path.join(ROOT, pattern), recursive=True):
            if not os.path.isfile(path):  # e.g. web/vendor/: the Space loads MediaPipe from the CDNs
                continue
            dest = os.path.join(out, os.path.relpath(path, ROOT))
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.copy2(path, dest)
    for name in ("Dockerfile", "README.md", "requirements.txt"):
        shutil.copy2(os.path.join(ROOT, "deploy", "huggingface", name), os.path.join(out, name))
    checkpoint = os.path.join(args.run, "run", "best.pt")
    calibration = os.path.join(args.run, "scoring", "calibration.json")
    for path in (checkpoint, calibration):
        if not os.path.exists(path):
            sys.exit(f"missing {path}: --run needs run/best.pt and scoring/calibration.json")
    os.makedirs(os.path.join(out, "model"))
    shutil.copy2(checkpoint, os.path.join(out, "model", "best.pt"))
    shutil.copy2(calibration, os.path.join(out, "model", "calibration.json"))
    if args.preview_run:
        shutil.copy2(os.path.join(args.preview_run, "run", "best.pt"), os.path.join(out, "model", "preview.pt"))
    if args.samples:
        from fingercoach.scoring import Scorer
        from server.app import load_samples, save_samples
        samples = load_samples(Scorer.from_checkpoint(checkpoint), args.data)
        if not samples:
            sys.exit(f"--samples needs {args.data}/validation.npz")
        save_samples(samples, os.path.join(out, "model", "samples.npz"))
        print(f"included {len(samples)} recorded samples")
    size = sum(os.path.getsize(p) for p in glob.glob(os.path.join(out, "**"), recursive=True) if os.path.isfile(p))
    print(f"assembled {out} ({size / 1e6:.1f} MB). Try it: cd {out} && python -m server.app "
          f"--checkpoint model/best.pt --calibration model/calibration.json --samples model/samples.npz")


def push(args):
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(args.space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)
    api.upload_folder(folder_path=args.out, repo_id=args.space, repo_type="space",
                      commit_message=args.message or "Deploy FingerCoach", delete_patterns=["*"])
    owner, name = args.space.split("/")
    print(f"pushed: https://huggingface.co/spaces/{args.space}\n"
          f"app (camera works here): https://{owner}-{name.replace('_', '-').lower()}.hf.space\n"
          "The first build takes a few minutes; follow it on the Space's Logs tab.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "kaggle", "conformer-30ep"),
                    help="run folder with run/best.pt and scoring/calibration.json")
    ap.add_argument("--preview-run", help="run folder of the live-preview model (model B's streaming variant)")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "processed"), help="for --samples")
    ap.add_argument("--samples", action="store_true", help="ship the recorded validation samples (see above)")
    ap.add_argument("--out", default=os.path.join(ROOT, "build", "space"))
    ap.add_argument("--space", help="<user or org>/<space name>")
    ap.add_argument("--push", action="store_true", help="upload to --space (replaces its files)")
    ap.add_argument("--private", action="store_true", help="create the Space as private")
    ap.add_argument("--message")
    args = ap.parse_args()
    if args.push and not args.space:
        ap.error("--push needs --space")
    assemble(args)
    if args.push:
        push(args)


if __name__ == "__main__":
    main()
