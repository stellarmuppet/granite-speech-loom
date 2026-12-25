#!/usr/bin/env python3
"""Run the isolated production-shape kernel benchmarks.

Imports test/loom/bench_kernels.cxx (which includes the production kernels),
merges test/loom/bench_kernels.loom, and invokes loom-benchmark with
dispatch_complete.
"""

import argparse
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def tool(bin_dir, name):
    if bin_dir:
        candidate = pathlib.Path(bin_dir) / name
        if candidate.exists():
            return str(candidate)
    import shutil
    resolved = shutil.which(name)
    if resolved:
        return resolved
    raise SystemExit(f"missing tool {name}; pass --loom-bin-dir")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loom-bin-dir", default="")
    parser.add_argument("--device", default="amdgpu://1")
    parser.add_argument("--target", default="amdgpu:gfx11-generic")
    parser.add_argument("--benchmark", action="append", default=[])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-batches", type=int, default=50)
    parser.add_argument("--measure", default="dispatch_complete")
    parser.add_argument("--output",
                        default=str(ROOT / "scratch/bench_kernels.json"))
    args = parser.parse_args()

    out_dir = ROOT / "scratch/bench-kernels"
    out_dir.mkdir(parents=True, exist_ok=True)
    imported = out_dir / "kernels.loom"
    subprocess.run([
        tool(args.loom_bin_dir, "loom-import-cxx"),
        str(ROOT / "test/loom/bench_kernels.cxx"),
        f"--I={ROOT / 'program/model'}",
        f"--output={imported}",
    ], check=True, cwd=ROOT)

    bench_lines = (ROOT / "test/loom/bench_kernels.loom").read_text().splitlines()
    body = "\n".join(
        line for line in bench_lines
        if not line.startswith("kernel.decl ") and
        not line.startswith("// "))
    merged = out_dir / "bench_merged.loom"
    merged.write_text(imported.read_text() + "\n" + body + "\n")

    command = [
        tool(args.loom_bin_dir, "loom-benchmark"),
        str(merged),
        f"--device={args.device}",
        f"--target={args.target}",
        f"--measure={args.measure}",
        f"--batch-size={args.batch_size}",
        f"--max-batches={args.max_batches}",
        f"--output={args.output}",
    ]
    for benchmark in args.benchmark:
        command.append(f"--benchmark={benchmark}")
    print(" ".join(command), file=sys.stderr)
    subprocess.run(command, check=True, cwd=ROOT)
    print(pathlib.Path(args.output).read_text())


if __name__ == "__main__":
    main()
