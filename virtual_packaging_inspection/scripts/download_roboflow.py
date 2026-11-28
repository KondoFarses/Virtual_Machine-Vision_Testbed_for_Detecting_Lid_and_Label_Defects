#!/usr/bin/env python3
"""Download the Roboflow Universe datasets listed in real_datasets.yaml into ./datasets_raw (YOLOv8 export).

Usage:
    pip install roboflow
    set ROBOFLOW_API_KEY=your_key          (Windows cmd)     |   export ROBOFLOW_API_KEY=your_key   (Linux/macOS)
    python scripts/download_roboflow.py [destination_folder]

A free Roboflow account gives you an API key (Roboflow -> Settings -> API Keys).
NOTE: not executed in the environment where this project was prepared (no internet there). If it fails, download the
datasets by hand: open the dataset URL from real_datasets.yaml -> "Download Dataset" -> format "YOLOv8" -> unzip into
datasets_raw/<key>/ (or drop the .zip there). Read each dataset's licence before using it: the licence
is shown on its page; two of the datasets state CC BY 4.0, for the others check.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        print("Set the ROBOFLOW_API_KEY environment variable first (see the header of this script).", file=sys.stderr)
        return 2
    try:
        from roboflow import Roboflow
    except ImportError:
        print("Install the client first:  pip install roboflow", file=sys.stderr)
        return 2
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "datasets_raw"
    with open(ROOT / "real_datasets.yaml", encoding="utf-8") as f:
        catalog = yaml.safe_load(f)
    rf = Roboflow(api_key=api_key)
    failed = []
    for key, meta in catalog["datasets"].items():
        rb = meta.get("roboflow")
        if not rb:
            print(f"[{key}] no Roboflow source (download manually: {meta.get('url')})")
            continue
        target = dest / key
        if target.is_dir() and any(target.iterdir()):
            print(f"[{key}] already present, skipped")
            continue
        project = rf.workspace(rb["workspace"]).project(rb["project"])
        versions = [meta["version"]] if meta.get("version") else list(range(1, 8))
        done = False
        for v in versions:
            try:
                project.version(v).download("yolov8", location=str(target))
                print(f"[{key}] downloaded version {v} -> {target}")
                done = True
                break
            except Exception as exc:  # the client raises different errors for a missing version
                last = exc
        if not done:
            failed.append(key)
            print(f"[{key}] FAILED ({last}). Download it manually: {meta.get('url')}", file=sys.stderr)
    print("\nNext:  python main.py real-prepare")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
