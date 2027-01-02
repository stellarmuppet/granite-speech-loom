#!/usr/bin/env python3
"""Compute the Granite Speech 5.0 470M TurboCTC roofline for AMD Strix Halo (gfx1151).

Emits bench/roofline.json matching the loom-skills roofline.json schema consumed
by loom-roofline/progress.py and loom-benchmark/scripts/audit.py.

Throughput metric unit is utterances per second (req_s = 1000 / latency_ms) so
progress.py's 1000.0 / value directly equals latency in ms per utterance.
"""

import argparse
import json
import pathlib

# Hardware constants — canonical loom-skills strix-halo (gfx1151) device.json.
DEVICE_NAME = 'AMD Ryzen AI Max+ 395 "Strix Halo" (gfx1151)'
BW_STREAMING = 228e9          # canonical loom-roofline measured streaming read
BW_BUS_PEAK = 256e9           # LPDDR5X-8000 256-bit theoretical bus peak
BW_LOCAL_COLD_DRAM = 223.2e9  # local host cold-DRAM streaming read measurement
FLOPS_85W = 43.8e12           # dense f16/bf16 WMMA sustained @ 85 W (default)
FLOPS_123W = 48.4e12          # dense f16/bf16 WMMA sustained @ 123 W
FLOPS_SPEC = 59e12            # 40 CU x 512 x 2.9 GHz spec-sheet peak
MALL_MB = 32

# Exact Granite Speech 5.0 470M TurboCTC parameter byte counts (excl. 16 unused counters).
TOTAL_WEIGHT_BYTES = 946_249_728
MATCHED_LINEAR_BYTES = 940_179_456
TIED_CTC_BYTES = 33_554_432
GEMM_1X_READ_BYTES = MATCHED_LINEAR_BYTES + TIED_CTC_BYTES  # 973,733,888 B (164 GEMM reads)
NON_LINEAR_BYTES = TOTAL_WEIGHT_BYTES - MATCHED_LINEAR_BYTES  # 6,070,272 B

# Per-layer linear weight byte counts (BF16 = 2 bytes/element):
BYTES_INPUT_LINEAR = 1024 * 320 * 2       # 655,360
BYTES_FF1_LINEAR = (4096 * 1024 + 1024 * 4096) * 2
BYTES_FF2_LINEAR = BYTES_FF1_LINEAR
BYTES_QKV = 3 * (1024 * 1024) * 2
BYTES_OPROJ = (1024 * 1024) * 2
BYTES_CONV_LIN1 = (4096 * 1024) * 2
BYTES_CONV_LIN2 = (1024 * 2048) * 2
BYTES_MID_OUT = TIED_CTC_BYTES
BYTES_MID_IN = TIED_CTC_BYTES
BYTES_CTC_OUT = TIED_CTC_BYTES

# Measured single-server interleaved ABBA p50 latencies on Strix Halo (8 cycles = 16 reqs).
# Source: docs/roofline-optimization.md section 6 (51f683a baseline vs 48df51f optimized).
CLIPS = [
    ("utterance_1s", 1.0, 12, 16.57, 8.08),
    ("utterance_2s", 2.0, 25, 20.31, 8.74),
    ("utterance_3s15", 3.15, 39, 20.30, 8.85),
    ("utterance_5s", 5.0, 62, 22.50, 9.89),
    ("utterance_8s", 8.0, 100, 36.26, 12.96),
    ("utterance_20s", 20.0, 250, 78.28, 23.04),
]

EFF_TARGET = 0.65   # realistic target fraction of hardware ceiling (ms floor / 0.65)
EFF_STRETCH = 0.85  # stretch fraction of hardware ceiling


def linear_flops(weight_bytes, tokens):
    # Each BF16 weight is 2 bytes; GEMM FLOPs = 2 * M * N * K = tokens * weight_bytes.
    return float(tokens) * float(weight_bytes)


def make_bucket(byte_count, flop_count, bw, flops_rate, basis):
    bw_ms = (byte_count / bw) * 1000.0
    cmp_ms = (flop_count / flops_rate) * 1000.0
    floor_ms = max(bw_ms, cmp_ms)
    return {
        "bytes": int(byte_count),
        "flops": round(flop_count),
        "bw_ms": round(bw_ms, 5),
        "compute_ms": round(cmp_ms, 5),
        "floor_ms": round(floor_ms, 5),
        "bound": "compute" if cmp_ms > bw_ms else "bw",
        "basis": basis,
    }


def compute_metric(name, audio_s, t1, baseline_ms, optimized_ms):
    # Token schedule matching program/model/commands.cxx:
    # input_linear + layer 0 pre-subsample run at T = 4*T1;
    # layer 0 post-subsample + layer 1 pre-subsample run at T0 = 2*T1;
    # layer 1 post-subsample + layers 2..15 + mid/CTC heads run at T1.
    t0 = 2 * t1
    t = 4 * t1

    l0_bytes = (
        BYTES_FF1_LINEAR
        + BYTES_QKV
        + BYTES_OPROJ
        + BYTES_CONV_LIN1
        + BYTES_CONV_LIN2
        + BYTES_FF2_LINEAR
    )
    l0_flops = (
        linear_flops(BYTES_FF1_LINEAR + BYTES_QKV + BYTES_OPROJ + BYTES_CONV_LIN1, t)
        + linear_flops(BYTES_CONV_LIN2 + BYTES_FF2_LINEAR, t0)
    )
    l1_bytes = l0_bytes
    l1_flops = (
        linear_flops(BYTES_FF1_LINEAR + BYTES_QKV + BYTES_OPROJ + BYTES_CONV_LIN1, t0)
        + linear_flops(BYTES_CONV_LIN2 + BYTES_FF2_LINEAR, t1)
    )
    l2_15_bytes = 14 * l0_bytes
    l2_15_flops = linear_flops(l2_15_bytes, t1)
    ctc_mid_bytes = BYTES_MID_OUT + BYTES_MID_IN + BYTES_CTC_OUT
    ctc_mid_flops = linear_flops(ctc_mid_bytes, t1)
    in_bytes = BYTES_INPUT_LINEAR
    in_flops = linear_flops(in_bytes, t)

    buckets = {
        "input_linear": make_bucket(
            in_bytes,
            in_flops,
            BW_STREAMING,
            FLOPS_85W,
            f"1024x320 BF16 at T={t} tokens",
        ),
        "layer0": make_bucket(
            l0_bytes,
            l0_flops,
            BW_STREAMING,
            FLOPS_85W,
            f"conformer layer 0 (T={t} pre-subsample, T0={t0} post-subsample)",
        ),
        "layer1": make_bucket(
            l1_bytes,
            l1_flops,
            BW_STREAMING,
            FLOPS_85W,
            f"conformer layer 1 (T0={t0} pre-subsample, T1={t1} post-subsample)",
        ),
        "layers_2_15": make_bucket(
            l2_15_bytes,
            l2_15_flops,
            BW_STREAMING,
            FLOPS_85W,
            f"14 conformer layers at T1={t1} tokens",
        ),
        "ctc_and_mid": make_bucket(
            ctc_mid_bytes,
            ctc_mid_flops,
            BW_STREAMING,
            FLOPS_85W,
            f"mid_out + mid_in + tied ctc_out at T1={t1} tokens",
        ),
    }

    total_gemm_bytes = sum(b["bytes"] for b in buckets.values())
    assert total_gemm_bytes == GEMM_1X_READ_BYTES, (total_gemm_bytes, GEMM_1X_READ_BYTES)
    total_gemm_flops = sum(b["flops"] for b in buckets.values())
    roof_ms = sum(b["floor_ms"] for b in buckets.values())
    ceiling_req_s = 1000.0 / roof_ms
    baseline_req_s = 1000.0 / baseline_ms
    optimized_req_s = 1000.0 / optimized_ms

    return {
        "metric": name,
        "unit": "req_s",
        "audio_seconds": audio_s,
        "tokens_t1": t1,
        "bytes": total_gemm_bytes,
        "non_linear_bytes": NON_LINEAR_BYTES,
        "flops": total_gemm_flops,
        "roof_ms": round(roof_ms, 5),
        "ceiling": round(ceiling_req_s, 3),
        "target": round(max(ceiling_req_s * EFF_TARGET, baseline_req_s), 3),
        "stretch": round(ceiling_req_s * EFF_STRETCH, 3),
        "baseline": round(baseline_req_s, 3),
        "baseline_ms": baseline_ms,
        "baseline_eff": round(baseline_req_s / ceiling_req_s, 4),
        "optimized": round(optimized_req_s, 3),
        "optimized_ms": optimized_ms,
        "optimized_eff": round(optimized_req_s / ceiling_req_s, 4),
        "tokens_per_step": 1.0,
        "bucket_source": "analytical_gemm_1x",
        "roof": round(ceiling_req_s, 3),
        "buckets": buckets,
    }


def build_roofline():
    metrics = [compute_metric(*clip) for clip in CLIPS]
    return {
        "model": "ibm-granite/granite-speech-5.0-470m-turboctc",
        "device": DEVICE_NAME,
        "arch": "gfx1151",
        "bw": BW_STREAMING,
        "bw_peak": BW_BUS_PEAK,
        "bw_local_cold_dram": BW_LOCAL_COLD_DRAM,
        "flops": FLOPS_85W,
        "flops_123w": FLOPS_123W,
        "flops_spec": FLOPS_SPEC,
        "power_mode": "85 W",
        "mall_mb": MALL_MB,
        "total_weight_bytes": TOTAL_WEIGHT_BYTES,
        "matched_linear_bytes": MATCHED_LINEAR_BYTES,
        "gemm_1x_read_bytes": GEMM_1X_READ_BYTES,
        "non_linear_bytes": NON_LINEAR_BYTES,
        "weight_stream_floor_ms": {
            "resident_228gbps": round((TOTAL_WEIGHT_BYTES / BW_STREAMING) * 1000.0, 4),
            "gemm_1x_228gbps": round((GEMM_1X_READ_BYTES / BW_STREAMING) * 1000.0, 4),
            "resident_223_2gbps": round((TOTAL_WEIGHT_BYTES / BW_LOCAL_COLD_DRAM) * 1000.0, 4),
            "gemm_1x_223_2gbps": round((GEMM_1X_READ_BYTES / BW_LOCAL_COLD_DRAM) * 1000.0, 4),
            "resident_256gbps_bus_peak": round((TOTAL_WEIGHT_BYTES / BW_BUS_PEAK) * 1000.0, 4),
            "gemm_1x_256gbps_bus_peak": round((GEMM_1X_READ_BYTES / BW_BUS_PEAK) * 1000.0, 4),
        },
        "measured_gemm_3s15_hal": {
            "total_hal_busy_ms": 7.33,
            "gemm_only_ms_approx": 6.20,
            "sustained_gbps_gemm_only": round(GEMM_1X_READ_BYTES / 6.20e-3 / 1e9, 2),
            "pct_of_228gbps": round((GEMM_1X_READ_BYTES / 6.20e-3) / BW_STREAMING * 100.0, 1),
            "pct_of_256gbps": round((GEMM_1X_READ_BYTES / 6.20e-3) / BW_BUS_PEAK * 100.0, 1),
            "pct_of_223_2gbps": round((GEMM_1X_READ_BYTES / 6.20e-3) / BW_LOCAL_COLD_DRAM * 100.0, 1),
        },
        "efficiency_assumed": EFF_TARGET,
        "stretch_assumed": EFF_STRETCH,
        "campaign": {
            "budget_h": 2.0,
            "reserve_min": 10,
            "goals": {},
        },
        "metrics": metrics,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench/roofline.json")
    args = ap.parse_args()
    data = build_roofline()
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(
        f"wrote {out_path} ({len(data['metrics'])} metrics, "
        f"bw={data['bw']/1e9:.0f} GB/s, mall={data['mall_mb']} MB)"
    )
    for m in data["metrics"]:
        print(
            f"  {m['metric']:16s} T1={m['tokens_t1']:3d} "
            f"roof={m['roof_ms']:.2f} ms ({m['ceiling']:6.1f} req/s) "
            f"base={m['baseline_ms']:5.2f} ms  opt={m['optimized_ms']:5.2f} ms "
            f"({m['optimized_eff']*100:4.1f}% ceil)"
        )


if __name__ == "__main__":
    main()
