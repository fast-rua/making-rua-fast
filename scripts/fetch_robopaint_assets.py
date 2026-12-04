#!/usr/bin/env python3
"""Fetch RoboPaint task assets (instance.json, truth_alpha.npz, target.png) into tasks/robopaint_data/.

Usage:
    python scripts/fetch_robopaint_assets.py --list
    python scripts/fetch_robopaint_assets.py kaishu-yongzibafa-i00 acrylic-sunflowers-i00
    python scripts/fetch_robopaint_assets.py --all [--efe-repo /path/to/embodied-first-exam]

If --efe-repo is omitted, fetches instance files directly from GitHub raw (mll-lab-nu/embodied-first-exam @ 3407d5f7)
and target.png images from Hugging Face (MLL-Lab/embodied-first-exam-public @ 5618643e).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

EFE_COMMIT = "3407d5f731a3a2ba8d5db337af41fb8456ae6dec"
HF_REVISION = "5618643e18fdb74af477382e44197aa9a9c9e041"
GH_RAW = f"https://raw.githubusercontent.com/mll-lab-nu/embodied-first-exam/{EFE_COMMIT}"
HF_RAW = f"https://huggingface.co/datasets/MLL-Lab/embodied-first-exam-public/resolve/{HF_REVISION}/robopaint"

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "tasks" / "robopaint_data"


def _download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as r:
        data = r.read()
    tmp = dst.with_suffix(dst.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dst)


def _load_manifest(efe_repo: Path | None) -> dict[str, str]:
    if efe_repo is not None:
        p = efe_repo / "images" / "robopaint-pictures-files" / "FILES.json"
        return json.loads(p.read_text(encoding="utf-8"))["files"]
    with urllib.request.urlopen(f"{GH_RAW}/images/robopaint-pictures-files/FILES.json", timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))["files"]


def fetch_one(slug: str, out_root: Path, manifest: dict[str, str], efe_repo: Path | None) -> None:
    key = f"{slug}/target.png"
    if key not in manifest:
        raise SystemExit(f"unknown RoboPaint slug {slug!r}; run --list to see all {len(manifest)} slugs")
    dst = out_root / slug
    dst.mkdir(parents=True, exist_ok=True)
    task_dir_rel = f"tasks/robopaint/robopaint-{slug}-standard"

    if efe_repo is not None:
        src = efe_repo / task_dir_rel / "environment"
        shutil.copy2(src / "sim" / "instance.json", dst / "instance.json")
        if (src / "sim" / "truth_alpha.npz").is_file():
            shutil.copy2(src / "sim" / "truth_alpha.npz", dst / "truth_alpha.npz")
        for extra in ("NOTICE-exemplar.md", "ARPHICPL.TXT"):
            if (src / extra).is_file():
                shutil.copy2(src / extra, dst / extra)
    else:
        _download(f"{GH_RAW}/{task_dir_rel}/environment/sim/instance.json", dst / "instance.json")
        inst = json.loads((dst / "instance.json").read_text(encoding="utf-8"))
        if inst["target"]["kind"] == "painting":
            _download(f"{GH_RAW}/{task_dir_rel}/environment/sim/truth_alpha.npz", dst / "truth_alpha.npz")
        for extra in ("NOTICE-exemplar.md", "ARPHICPL.TXT"):
            try:
                _download(f"{GH_RAW}/{task_dir_rel}/environment/{extra}", dst / extra)
            except urllib.error.HTTPError:
                pass

    tgt = dst / "target.png"
    exp_sha = manifest[key]
    if not (tgt.is_file() and hashlib.sha256(tgt.read_bytes()).hexdigest() == exp_sha):
        _download(f"{HF_RAW}/{slug}/target.png", tgt)
        got = hashlib.sha256(tgt.read_bytes()).hexdigest()
        if got != exp_sha:
            raise SystemExit(f"{slug}/target.png sha256 mismatch: {got} != {exp_sha}")
    print(f"ok: {slug} -> {dst}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slugs", nargs="*", help="RoboPaint task slugs (e.g. kaishu-yongzibafa-i00)")
    ap.add_argument("--all", action="store_true", help="fetch all 43 RoboPaint tasks")
    ap.add_argument("--list", action="store_true", help="list all 43 RoboPaint task slugs")
    ap.add_argument("--efe-repo", type=Path, default=None, help="local checkout of mll-lab-nu/embodied-first-exam")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"output directory (default: {DEFAULT_OUT})")
    args = ap.parse_args()

    manifest = _load_manifest(args.efe_repo)
    all_slugs = sorted(k.removesuffix("/target.png") for k in manifest)
    if args.list:
        for s in all_slugs:
            print(s)
        return
    slugs = all_slugs if args.all else args.slugs
    if not slugs:
        ap.error("pass one or more slugs, --all, or --list")
    for s in slugs:
        fetch_one(s, args.out, manifest, args.efe_repo)


if __name__ == "__main__":
    main()
