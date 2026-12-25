#!/usr/bin/env python3
"""Verify the pinned Granite Speech 5.0 470M TurboCTC checkpoint snapshot.

Usage:
    python3 tools/verify_checkpoint.py [--checkpoint DIR] [--skip-hashes]

Defaults point at the workspace local verified NVMe copy. Exits nonzero on
any size/hash mismatch.
"""

import argparse
import hashlib
import pathlib
import sys

REVISION = "b8e0718e5b6d70b2e079add8a07c7689c95b89f1"
FILES = {
    ".gitattributes": 1936,
    "README.md": 12783,
    "assets/conformer_blocks.png": 153970,
    "assets/granite-speech-5.0-470m-turboctc-cer-ja.png": 107527,
    "assets/granite-speech-5.0-470m-turboctc-pareto-rtfx.png": 362561,
    "assets/granite-speech-5.0-470m-turboctc-wer-en.png": 162615,
    "assets/granite-speech-5.0-470m-turboctc-wer-ml.png": 521698,
    "config.json": 921,
    "generation_config.json": 153,
    "model.safetensors": 946311576,
    "model.sig": 8365,
    "processor_config.json": 430,
    "tokenizer.json": 1699784,
    "tokenizer_config.json": 223,
}
WEIGHT_SHA256 = "5b569c3744c42a9172ac976881539926b66176d03fbaaa3c51b5d2960067f6fc"
TOKENIZER_SHA256 = "a1c3ca763ce0690faf0df3456365358547acfdf766122c9e4a69be8e8708042e"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    root_default = (
        pathlib.Path(__file__).resolve().parents[3]
        / "checkpoints/huggingface/ibm-granite/granite-speech-5.0-470m-turboctc"
        / REVISION
    )
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(root_default))
    ap.add_argument("--skip-hashes", action="store_true")
    args = ap.parse_args()
    root = pathlib.Path(args.checkpoint)
    ok = True
    for name, size in FILES.items():
        path = root / name
        if not path.exists():
            print("missing", name)
            ok = False
            continue
        actual = path.stat().st_size
        if actual != size:
            print(f"size mismatch {name}: {actual} != {size}")
            ok = False
    if not args.skip_hashes:
        checks = [
            ("model.safetensors", WEIGHT_SHA256),
            ("tokenizer.json", TOKENIZER_SHA256),
        ]
        for name, digest in checks:
            path = root / name
            if path.exists() and sha256(path) != digest:
                print("sha256 mismatch", name)
                ok = False
    if ok:
        print(
            f"verified ibm-granite/granite-speech-5.0-470m-turboctc@{REVISION} "
            f"({len(FILES)} files, {sum(FILES.values())} bytes)"
        )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
