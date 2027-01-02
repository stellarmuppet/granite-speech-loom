#!/usr/bin/env python3
"""Unit tests for the load-time BF16 weight-packing policy and model card."""

import json
import pathlib
import re
import struct
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
WEIGHTS_LOOM = ROOT / "program" / "model" / "weights.loom"
COMMANDS_CXX = ROOT / "program" / "model" / "commands.cxx"
GRANITE_CXX = ROOT / "program" / "model" / "granite.cxx"
MODEL_JSON = ROOT / "model.json"
MODEL_LOCK = ROOT / "model.json.lock"
SAFETENSORS = ROOT / "model.safetensors"

EXPECTED_PACK_SPECS = {
    "granite_pack_1024x320": ("granite_pack_kernel_1024x320", 1024, 320, 655360),
    "granite_pack_4096x1024": ("granite_pack_kernel_4096x1024", 4096, 1024, 8388608),
    "granite_pack_1024x4096": ("granite_pack_kernel_1024x4096", 1024, 4096, 8388608),
    "granite_pack_1024x1024": ("granite_pack_kernel_1024x1024", 1024, 1024, 2097152),
    "granite_pack_1024x2048": ("granite_pack_kernel_1024x2048", 1024, 2048, 4194304),
    "granite_pack_16384x1024": ("granite_pack_kernel_16384x1024", 16384, 1024, 33554432),
    "granite_pack_1024x16384": ("granite_pack_kernel_1024x16384", 1024, 16384, 33554432),
}

EXPECTED_SHAPE_COUNTS = {
    (1024, 320): 1,
    (4096, 1024): 48,
    (1024, 4096): 32,
    (1024, 1024): 64,
    (1024, 2048): 16,
    (16384, 1024): 1,
    (1024, 16384): 1,
}

EXPECTED_TOTAL_MATCHED_KEYS = 163
EXPECTED_UNIQUE_PARAM_KEYS = 534
EXPECTED_MATCHED_BYTES = 940_179_456
EXPECTED_GEMM_1X_READ_BYTES = 973_733_888  # includes tied encoder.out.weight read twice


def parse_weights_policy():
    src = WEIGHTS_LOOM.read_text(encoding="utf-8")
    branches = []
    # Each branch emits one or more utf8("*.weight") suffixes, then root + expected bytes.
    pattern = re.compile(
        r'(?P<sufs>(?:\s*%s_[a-z0-9]+ = buffer\.constant utf8\("[^"]+"\) : buffer\s*)+)'
        r'.*?%root = buffer\.constant utf8\("(?P<root>granite_pack_[0-9x]+)"\) : buffer\s*'
        r"%bytes = scalar\.constant (?P<bytes>\d+) : i64\s*"
        r"%out = func\.call @stage_pack",
        re.S,
    )
    for m in pattern.finditer(src):
        sufs = re.findall(r'utf8\("([^"]+)"\)', m.group("sufs"))
        branches.append((sufs, m.group("root"), int(m.group("bytes"))))
    return src, branches


def expand_commands_parameter_keys():
    src = COMMANDS_CXX.read_text(encoding="utf-8")
    param_pattern = re.compile(
        r'loom::command::parameter<loom::type::shape<([^>]+)>,\s*const\s+(\w+)>\(\s*parameters,\s*"([^"]+)"',
        re.S,
    )
    keys = {}
    for shape_str, ctype, key_tmpl in param_pattern.findall(src):
        shape = tuple(int(x.strip()) for x in shape_str.split(","))
        dtype = "BF16" if ctype == "BFloat" else ("F32" if ctype == "float" else ctype)
        if "{}" in key_tmpl:
            for layer in range(1, 16):
                keys[key_tmpl.format(layer)] = (shape, dtype)
        else:
            keys[key_tmpl] = (shape, dtype)
    return keys


def read_safetensors_header(path):
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        raw = f.read(header_len)
    hdr = json.loads(raw.decode("utf-8"))
    return {k: v for k, v in hdr.items() if k != "__metadata__"}


class TestWeightsPolicy(unittest.TestCase):
    def test_pack_roots_and_kernels_match_across_sources(self):
        wsrc, branches = parse_weights_policy()
        self.assertEqual(len(branches), len(EXPECTED_PACK_SPECS))

        cmd_src = COMMANDS_CXX.read_text(encoding="utf-8")
        granite_src = GRANITE_CXX.read_text(encoding="utf-8")

        cmd_macros = dict(
            re.findall(
                r"GRANITE_DEFINE_PACK_CMD\((granite_pack_\w+),\s*(granite_pack_kernel_\w+)\)",
                cmd_src,
            )
        )
        kern_macros = {
            name: (int(rows), int(cols), sym)
            for name, sym, rows, cols in re.findall(
                r'GRANITE_DEFINE_PACK_KERNEL\((granite_pack_kernel_\w+),\s*"([^"]+)",\s*(\d+),\s*(\d+)\)',
                granite_src,
            )
        }

        self.assertEqual(set(cmd_macros.keys()), set(EXPECTED_PACK_SPECS.keys()))
        self.assertEqual(set(kern_macros.keys()), {v[0] for v in EXPECTED_PACK_SPECS.values()})

        seen_roots = set()
        for sufs, root, expected_bytes in branches:
            self.assertIn(root, EXPECTED_PACK_SPECS)
            self.assertNotIn(root, seen_roots)
            seen_roots.add(root)
            kname, rows, cols, spec_bytes = EXPECTED_PACK_SPECS[root]
            self.assertEqual(expected_bytes, spec_bytes)
            self.assertEqual(expected_bytes, rows * cols * 2)
            self.assertEqual(cmd_macros[root], kname)
            self.assertEqual(kern_macros[kname], (rows, cols, kname))
            self.assertTrue(all(s.endswith(".weight") for s in sufs))
        self.assertEqual(seen_roots, set(EXPECTED_PACK_SPECS.keys()))
        self.assertIn("func.def @ends_with(", wsrc)

    def test_require_byte_length_and_alignment_guards(self):
        wsrc = WEIGHTS_LOOM.read_text(encoding="utf-8")
        self.assertIn(
            'func.decl import("input") @require(%condition: i32, %diagnostic: buffer)',
            wsrc,
        )
        m = re.search(r"func\.def @stage_pack\(.*?^}", wsrc, re.S | re.M)
        self.assertIsNotNone(m, "@stage_pack definition missing")
        body = m.group(0)
        self.assertIn("scalar.constant 64 : i64", body)
        self.assertIn("scalar.cmpi eq, %actual_bytes, %expected_bytes : i64", body)
        self.assertIn("func.call @require(", body)
        self.assertIn("func.call @input(", body)
        self.assertIn("func.call @stage(", body)
        # Ensure @require happens strictly before @input and @stage.
        self.assertLess(body.index("@require("), body.index("@input("))
        self.assertLess(body.index("@input("), body.index("@stage("))

    def test_ends_with_matches_exactly_163_of_534_command_keys(self):
        _, branches = parse_weights_policy()
        suffix_rules = []
        for sufs, root, expected_bytes in branches:
            for suf in sufs:
                suffix_rules.append((suf, root, expected_bytes))

        # No suffix may shadow another suffix.
        all_sufs = [s for s, _, _ in suffix_rules]
        self.assertEqual(len(all_sufs), len(set(all_sufs)))
        for a in all_sufs:
            for b in all_sufs:
                if a != b:
                    self.assertFalse(a.endswith(b), f"suffix collision: {a!r} ends with {b!r}")

        param_keys = expand_commands_parameter_keys()
        self.assertEqual(len(param_keys), EXPECTED_UNIQUE_PARAM_KEYS)

        matched = {}
        shape_counts = {}
        for key, (shape, dtype) in sorted(param_keys.items()):
            hits = [(s, r, b) for s, r, b in suffix_rules if key.endswith(s)]
            self.assertLessEqual(len(hits), 1, f"key {key!r} matched multiple rules: {hits}")
            if hits:
                _, root, expected_bytes = hits[0]
                _, rows, cols, _ = EXPECTED_PACK_SPECS[root]
                self.assertEqual(dtype, "BF16", f"non-BF16 matched key: {key}")
                self.assertEqual(shape, (rows, cols), f"shape mismatch for {key}: {shape}")
                self.assertEqual(rows % 16, 0)
                self.assertEqual(cols % 16, 0)
                self.assertEqual(expected_bytes, rows * cols * 2)
                matched[key] = expected_bytes
                shape_counts[shape] = shape_counts.get(shape, 0) + 1
            else:
                self.assertFalse(
                    any(
                        tok in key
                        for tok in (
                            "input_linear.weight",
                            "linear1.weight",
                            "linear2.weight",
                            "pointwise_lin1.weight",
                            "pointwise_lin2.weight",
                            "q_proj.weight",
                            "k_proj.weight",
                            "v_proj.weight",
                            "o_proj.weight",
                            "encoder.out.weight",
                            "encoder.out_mid.weight",
                        )
                    ),
                    f"linear weight unexpectedly excluded: {key}",
                )

        # Ensure norms, rel_pos_emb, depthwise_conv, biases, and BN stats are untouched.
        for key in matched:
            for forbidden in (
                ".bias",
                ".norm",
                "norm_",
                "rel_pos_emb",
                "depthwise_conv",
                "running_mean",
                "running_var",
                "num_batches_tracked",
            ):
                self.assertNotIn(forbidden, key, f"unexpected match on {forbidden!r}: {key}")

        self.assertEqual(len(matched), EXPECTED_TOTAL_MATCHED_KEYS)
        self.assertEqual(shape_counts, EXPECTED_SHAPE_COUNTS)
        self.assertEqual(sum(matched.values()), EXPECTED_MATCHED_BYTES)
        # Tied encoder.out.weight is read twice (mid_out + ctc_out).
        self.assertEqual(
            sum(matched.values()) + matched["encoder.out.weight"],
            EXPECTED_GEMM_1X_READ_BYTES,
        )

    def test_live_safetensors_matches_policy(self):
        if not SAFETENSORS.exists():
            self.skipTest("model.safetensors not present locally")

        _, branches = parse_weights_policy()
        suffix_map = {
            suf: (root, expected_bytes)
            for sufs, root, expected_bytes in branches
            for suf in sufs
        }
        param_keys = expand_commands_parameter_keys()
        tensors = read_safetensors_header(SAFETENSORS)

        non_counter_keys = {k for k in tensors if not k.endswith("num_batches_tracked")}
        self.assertEqual(non_counter_keys, set(param_keys.keys()))
        self.assertEqual(len(tensors) - len(non_counter_keys), 16)

        matched_count = 0
        total_bytes_excl_counters = 0
        for key, info in sorted(tensors.items()):
            nbytes = info["data_offsets"][1] - info["data_offsets"][0]
            if not key.endswith("num_batches_tracked"):
                total_bytes_excl_counters += nbytes
            hits = [suffix_map[s] for s in suffix_map if key.endswith(s)]
            self.assertLessEqual(len(hits), 1, f"multi-hit on {key}")
            if hits:
                root, expected_bytes = hits[0]
                _, rows, cols, _ = EXPECTED_PACK_SPECS[root]
                self.assertEqual(info["dtype"], "BF16", key)
                self.assertEqual(tuple(info["shape"]), (rows, cols), key)
                self.assertEqual(nbytes, expected_bytes, key)
                matched_count += 1
        self.assertEqual(matched_count, EXPECTED_TOTAL_MATCHED_KEYS)
        self.assertEqual(total_bytes_excl_counters, 946_249_728)

    def test_model_json_completeness(self):
        card = json.loads(MODEL_JSON.read_text(encoding="utf-8"))
        lock = json.loads(MODEL_LOCK.read_text(encoding="utf-8"))

        referenced_paths = []

        def walk(obj):
            if isinstance(obj, dict):
                if "path" in obj and isinstance(obj["path"], str):
                    referenced_paths.append((obj["path"], obj.get("origin")))
                for v in obj.values():
                    walk(v)
            elif isinstance(obj, list):
                for item in obj:
                    walk(item)

        walk(card)
        self.assertGreater(len(referenced_paths), 0)
        locked_origins = {entry["origin"] for entry in lock.get("files", [])}

        for rel_path, origin in referenced_paths:
            if origin and origin.startswith("@checkpoint/"):
                self.assertIn(origin, locked_origins, f"origin missing from model.json.lock: {origin}")
            else:
                self.assertTrue((ROOT / rel_path).is_file(), f"missing file referenced by model.json: {rel_path}")


if __name__ == "__main__":
    unittest.main()
