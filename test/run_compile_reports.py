#!/usr/bin/env python3
"""Compile verification report across all production targets, control roots, and links.

Checks:
  - loom-lint and loom-format --check on program/model/weights.loom
  - loom-import-cxx + loom-link for weights.loom + commands.cxx
    (verifies 9 commands and 65 distinct kernel.def symbols: 51 launched + 14 oracle)
  - loom-import-cxx + loom-compile for control.cxx and prepare.cxx on vm:core
  - loom-compile for commands.loom across all 5 targets:
      amdgpu:gfx11-generic, amdgpu:gfx12-generic, amdgpu:gfx942, amdgpu:gfx90a, x86:avx2
"""

import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent

PROD_TARGETS = [
    "amdgpu:gfx11-generic",
    "amdgpu:gfx12-generic",
    "amdgpu:gfx942",
    "amdgpu:gfx90a",
    "x86:avx2",
]

EXPECTED_COMMANDS = 9
EXPECTED_SERVING_COMMANDS = 2
EXPECTED_PACK_COMMANDS = 7
EXPECTED_KERNEL_DEFS = 65
EXPECTED_LAUNCHED_KERNELS = 51
EXPECTED_ORACLE_KERNELS = 14
EXPECTED_CONTROL_ROOTS = [
    "recognition_prepare_request_v1",
    "recognition_prepare_work_v1",
    "recognition_prepare_batch_v1",
    "recognition_generate_v1",
    "recognition_complete_v1",
]
EXPECTED_PREPARE_ROOTS = ["recognition_prepare_v1"]


def resolve_tool(bin_dir, name):
    candidates = []
    if bin_dir:
        candidates.append(pathlib.Path(bin_dir) / name)
    found = shutil.which(name)
    if found:
        candidates.append(pathlib.Path(found))
    candidates.append(ROOT.parent.parent / ".venv" / "bin" / name)
    for cand in candidates:
        if cand.exists():
            return str(cand)
    raise SystemExit(f"missing tool: {name}; pass --loom-bin-dir or set LOOM_BIN_DIR")


def run_step(cmd, cwd=ROOT, timeout=600):
    t0 = time.monotonic()
    res = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, timeout=timeout)
    dt = time.monotonic() - t0
    return res, dt


def count_module_symbols(loom_text):
    cmds = re.findall(
        r"(command\.def public @([^\s(]+).*?)(?=^command\.def|\Z)",
        loom_text,
        re.S | re.M,
    )
    kdefs = set(re.findall(r"^kernel\.def @([^\s(]+)", loom_text, re.M))
    serving_launched = set()
    pack_launched = set()
    cmd_names = []
    for body, name in cmds:
        cmd_names.append(name)
        used = set(re.findall(r"@(granite_[a-zA-Z0-9_]+)", body)) & kdefs
        if name.startswith("granite_pack_"):
            pack_launched |= used
        else:
            serving_launched |= used
    all_launched = serving_launched | pack_launched
    return {
        "commands": cmd_names,
        "serving_commands": [c for c in cmd_names if not c.startswith("granite_pack_")],
        "pack_commands": [c for c in cmd_names if c.startswith("granite_pack_")],
        "kernel_defs": len(kdefs),
        "serving_launched": len(serving_launched),
        "pack_launched": len(pack_launched),
        "total_launched": len(all_launched),
        "oracle_unlaunched": sorted(kdefs - all_launched),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loom-bin-dir", default=os.environ.get("LOOM_BIN_DIR", ""))
    ap.add_argument("--out", default="scratch/compile-reports")
    ap.add_argument("--json", dest="json_out", default="")
    ap.add_argument(
        "--with-tests",
        action="store_true",
        help="also compile test/loom/test_kernels.cxx across targets",
    )
    args = ap.parse_args()

    out_dir = (ROOT / args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    loom_import = resolve_tool(args.loom_bin_dir, "loom-import-cxx")
    loom_link = resolve_tool(args.loom_bin_dir, "loom-link")
    loom_compile = resolve_tool(args.loom_bin_dir, "loom-compile")
    loom_lint = resolve_tool(args.loom_bin_dir, "loom-lint")
    loom_format = resolve_tool(args.loom_bin_dir, "loom-format")

    report = {"steps": [], "targets": {}, "control": {}, "symbols": {}}
    failed = 0

    def record(name, res, dt, extra=None):
        nonlocal failed
        ok = res.returncode == 0
        warn_count = len(re.findall(r"(?i)\bwarning:", res.stderr + res.stdout))
        entry = {
            "name": name,
            "ok": ok,
            "seconds": round(dt, 3),
            "warnings": warn_count,
        }
        if extra:
            entry.update(extra)
        report["steps"].append(entry)
        status = "PASS" if ok else "FAIL"
        size_s = f" size={extra['bytes']}B" if extra and "bytes" in extra else ""
        print(f"{status} {name:42s} {dt:6.2f}s warn={warn_count}{size_s}")
        if not ok:
            failed += 1
            if res.stdout.strip():
                sys.stderr.write(res.stdout)
            if res.stderr.strip():
                sys.stderr.write(res.stderr)
        return ok

    # 1. Lint & format weights.loom
    weights_path = ROOT / "program" / "model" / "weights.loom"
    r, dt = run_step([loom_lint, str(weights_path)])
    record("loom-lint weights.loom", r, dt)
    r, dt = run_step([loom_format, "--check", str(weights_path)])
    record("loom-format --check weights.loom", r, dt)

    # 2. Import commands.cxx and link with weights.loom
    cmd_loom = out_dir / "commands.loom"
    r, dt = run_step(
        [
            loom_import,
            str(ROOT / "program" / "model" / "commands.cxx"),
            f"--I={ROOT / 'program' / 'model'}",
            f"--I={ROOT}",
            f"--output={cmd_loom}",
        ]
    )
    if not record(
        "import commands.cxx",
        r,
        dt,
        {"bytes": cmd_loom.stat().st_size if cmd_loom.exists() else 0},
    ):
        raise SystemExit(1)

    linked_loom = out_dir / "linked.loom"
    r, dt = run_step([loom_link, str(weights_path), str(cmd_loom), f"--output={linked_loom}"])
    if not record(
        "link weights.loom + commands.loom",
        r,
        dt,
        {"bytes": linked_loom.stat().st_size if linked_loom.exists() else 0},
    ):
        raise SystemExit(1)

    syms = count_module_symbols(cmd_loom.read_text(encoding="utf-8"))
    report["symbols"] = syms
    sym_ok = (
        len(syms["commands"]) == EXPECTED_COMMANDS
        and len(syms["serving_commands"]) == EXPECTED_SERVING_COMMANDS
        and len(syms["pack_commands"]) == EXPECTED_PACK_COMMANDS
        and syms["kernel_defs"] == EXPECTED_KERNEL_DEFS
        and syms["total_launched"] == EXPECTED_LAUNCHED_KERNELS
        and len(syms["oracle_unlaunched"]) == EXPECTED_ORACLE_KERNELS
    )
    if sym_ok:
        print(
            f"PASS symbol-counts                              "
            f"cmds={len(syms['commands'])} ({len(syms['serving_commands'])}+{len(syms['pack_commands'])}) "
            f"kernels={syms['kernel_defs']} ({syms['total_launched']} launched + {len(syms['oracle_unlaunched'])} oracle)"
        )
    else:
        print(f"FAIL symbol-counts: {json.dumps(syms)}", file=sys.stderr)
        failed += 1

    # 3. Import & compile control roots (vm:core)
    for stem, src_rel, roots in [
        ("control", "program/service/recognition/control.cxx", EXPECTED_CONTROL_ROOTS),
        ("prepare", "program/service/recognition/prepare.cxx", EXPECTED_PREPARE_ROOTS),
    ]:
        imp_path = out_dir / f"{stem}.loom"
        art_path = out_dir / f"{stem}.vmfb"
        r, dt = run_step(
            [
                loom_import,
                str(ROOT / src_rel),
                f"--I={ROOT / 'program' / 'service' / 'recognition'}",
                f"--I={ROOT / 'program' / 'model'}",
                f"--I={ROOT}",
                f"--output={imp_path}",
            ]
        )
        if record(f"import {stem}.cxx", r, dt):
            src_txt = imp_path.read_text(encoding="utf-8")
            missing = [rt for rt in roots if f"@{rt}(" not in src_txt]
            if missing:
                print(f"FAIL {stem} missing roots: {missing}", file=sys.stderr)
                failed += 1
            rc, dtc = run_step([loom_compile, str(imp_path), "--target=vm:core", f"--output={art_path}"])
            b = art_path.stat().st_size if art_path.exists() else 0
            ok = record(f"compile {stem}.loom [vm:core]", rc, dtc, {"bytes": b})
            report["control"][stem] = {"ok": ok, "bytes": b, "seconds": round(dtc, 3), "roots": roots}

    # 4. Compile all 65 production kernel roots across all 5 targets
    kdefs = sorted(re.findall(r"^kernel\.def @([^\s(]+)", cmd_loom.read_text(encoding="utf-8"), re.M))
    root_args = [f"--root={k}" for k in kdefs]
    for target in PROD_TARGETS:
        slug = target.replace(":", "_")
        art_path = out_dir / f"commands_{slug}.bin"
        r, dt = run_step(
            [loom_compile, str(cmd_loom), f"--target={target}", *root_args, f"--output={art_path}"]
        )
        b = art_path.stat().st_size if art_path.exists() else 0
        ok = record(f"compile {len(kdefs)} kernels [{target}]", r, dt, {"bytes": b})
        report["targets"][target] = {"ok": ok, "bytes": b, "seconds": round(dt, 3), "kernels": len(kdefs)}

    # 5. Optional: compile all test_kernels.cxx kernel roots across targets
    if args.with_tests:
        tk_loom = out_dir / "test_kernels.loom"
        r, dt = run_step(
            [
                loom_import,
                str(ROOT / "test" / "loom" / "test_kernels.cxx"),
                f"--I={ROOT / 'program' / 'model'}",
                f"--I={ROOT}",
                f"--output={tk_loom}",
            ]
        )
        if record("import test_kernels.cxx", r, dt):
            tk_defs = sorted(re.findall(r"^kernel\.def @([^\s(]+)", tk_loom.read_text(encoding="utf-8"), re.M))
            tk_root_args = [f"--root={k}" for k in tk_defs]
            for target in PROD_TARGETS:
                slug = target.replace(":", "_")
                art_path = out_dir / f"test_kernels_{slug}.bin"
                rc, dtc = run_step(
                    [loom_compile, str(tk_loom), f"--target={target}", *tk_root_args, f"--output={art_path}"]
                )
                b = art_path.stat().st_size if art_path.exists() else 0
                record(f"compile {len(tk_defs)} test kernels [{target}]", rc, dtc, {"bytes": b})

    if args.json_out:
        pathlib.Path(args.json_out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if failed:
        raise SystemExit(f"{failed} compile report step(s) failed")
    print(f"all compile reports passed ({len(report['steps'])} steps, {len(PROD_TARGETS)} targets)")


if __name__ == "__main__":
    main()
