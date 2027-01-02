# Granite Speech 5.0 470M TurboCTC — roofline estimate and optimization opportunities

Status: analysis (2026-12-25), with implemented results tracked below. Baseline
calculated from the validated Loom package (`bbce007`/`6b99a39`), its isolated
kernel benchmarks and the pinned granite-speech-5.0-470m-turboctc checkpoint,
plus public hardware/RDNA3 evidence. Optimization beads are tracked in
`sw-gra.12` and children `sw-gra.12.1`..`sw-gra.12.8`.

Implemented so far:
- **#2 small-M gfx11 path (done, `sw-gra.12.2`)**: tokens `<16` now run one
  padded 16-row WMMA tile (`wmma_linear_dynamic<1>`) and publish only
  `token < tokens` instead of `linear_scalar_dynamic` rereading weights per
  token. Isolated 12-token p50: FF1 277.3→14.7 us (18.9×), Q 50.6→9.3 us
  (5.4×), CTC head 1177.2→142.3 us (8.3×). GPU warm TTFS p50/p95: `short_1s`
  31.67/31.78→8.03/8.56 ms (3.94×), `med_8s` 15.67→14.86 ms, `asr_en`
  35.86→33.94 ms; weighted WER 0.0430 and transcripts unchanged; 375-token
  kernels/75% occupancy unchanged. Validated x86:avx2 + gfx11 compile reports
  (118/118 OK, 0 warnings/errors), unit fixtures including new 12-token
  small-M case (x86 + gfx11 + GPU access sanitizer), smoke/boundary/bench.
- **#1 GEMM tile reuse/occupancy (done, `sw-gra.12.1`)**: probes under
  `tools/gpu-lock`:
  - Grid 1024→2048/3072/4096 (warmed): slower (`FF1` 375 148→184 us,
    `CTC` 375 518→675–868 us) because 1024-workgroup grid-stride assignment
    lets each workgroup reuse its weight N tile across M groups in L1; more
    resident workgroups increase weight working set and lose that reuse.
    Grid 1024 kept.
  - NTiles=2/MTiles=4: `Q` 375 40.7→38.3 us (-6%) but `FF1`
    149→165 us (+11%), `CTC` 521→708 us (+36%) with VGPR 72→112 and
    occupancy 75→56%; rejected (64 KiB weight pair exceeds L1 reuse window).
  - In-loop tail-accumulator skip: no 375-token win, and full serving A/B
    regressed (`med_8s` 16.5→19.8 ms, `asr_en` 35.4→37.8 ms, `long_20s`
    30.3→33.1 ms) from branch/scheduling cost at low-wave counts; rejected.
  - Implemented **NTiles=2/MTiles=2 (32 tokens × 32 columns) for rows=1024
    shapes only** (compile-time provider selection keeps baseline MTiles=4
    register allocation for rows 4096/16384). Same 4 accumulators / 72 VGPR /
    75% occupancy and same task count; logical A+B traffic falls ~20% (A
    halves, B doubles). Isolated p50 at 375 tokens: `Q` 40.7→26.7 us (-34%),
    `mid_in` 625.8→463.9 us (-26%); `FF1`/`CTC` unchanged (baseline MTiles=4
    selected). Full serving final run: `short_1s` 7.97/8.07 ms,
    `med_8s` 15.01/15.46 ms, `asr_en` 33.38/34.13 ms, `long_20s`
    27.95/29.02 ms (p50/p95); alternating A/B runs showed `long_20s`
    ~30.3→28.6 ms (~5%) with med/asr neutral within run variance; weighted
    WER 0.0430 and transcripts unchanged. Added small 32×64 NT2 fixture
    (plain + in-place scaled, 70-token tail overlap): unit 13 cases pass
    x86:avx2 + gfx11 + GPU access sanitizer; compile reports 118/118 OK,
    0 warnings/errors.
- **#3 fused block relative-position attention (done, `sw-gra.12.3`)**: one
  gfx11 kernel per attention stage (`granite_attn_fused` / command attention
  kernels) replaces the separate weights + values kernels. Workgroup handles a
  4-query-token tile of one head in a 128-token block: Q and probability
  scratch live in registers / a 2 KiB LDS bank, K/R/V use 64-bit BF16x4 loads,
  scores combine `q*(k+r)` with one reduction per query/key, softmax rounds
  probabilities to BF16 in LDS, values accumulate F32 with a shared V load.
  Portable `x86:avx2` fallback is a single-lane-per-task fused body matching
  the same contract without workgroup memory/barriers; existing
  `granite_attn_weights`/`values` remain as oracle/bench. Isolated 375-token
  p50: fused **71.9 µs** vs 258.2 + 192.0 = 450.2 µs (6.3×). Full serving
  final (`warm-repeats 5`, `.tmp/bench_gpu_opt3.json`): short_1s 7.74/8.06 ms,
  med_8s 15.00/15.24 ms, asr_en 31.97/32.83 ms, long_20s 24.08/24.54 ms
  (p50/p95); weighted WER 0.0430 unchanged. Alternating A/B (3×2 cycles,
  warm 10) vs `sw-gra.12.1`: short 7.94→7.81 ms, med 16.36→14.50 ms,
  asr 34.99→31.64 ms, long 29.85→24.29 ms (-18.6%). CPU (`--warm-repeats 1`)
  WER 0.0430, RTF 0.178–0.182 (portable fused fallback); 57 kernel roots ×
  gfx11+x86:avx2 = 114 compile reports OK, 0 warnings/errors; registration 1
  command / 43 kernels; unit 14 cases pass both targets + GPU access
  sanitizer; GPU+CPU smoke/boundary pass.
- **#4 FFT-based log-mel front end (done, `sw-gra.12.4`)**: adapted the
  allocation-free workgroup real FFT helpers from the upstream experimental
  `upstream/users/benvanik/loom/fft-hardening` branch
  (`experimental/fft/`, IREE Authors Apache-2.0 LLVM exception) into a
  single self-contained `program/model/granite_fft.h` (used only by the gfx11
  provider; PocketFFT `real_radix.h`/packet paths not needed). The gfx11
  `granite_fbank_power` target provider builds the 512-sample windowed
  reflect-padded frame in LDS, calls the 512-point real workgroup FFT with
  64-thread workgroups and a 576-float padded LDS bank, and copies the 257
  power bins to global; the portable x86 fallback keeps the direct DFT.
  Isolated 30 s `fbank_power_30s` p50: **2,928.9→28.8 µs (~101×)**;
  frontend unit fixtures (`fbank_1s`, `fbank_odd_length`) pass both targets +
  GPU access sanitizer. Full serving final warm-10
  `.tmp/bench_gpu_opt4_warm10.json`: short_1s 7.94/8.16 ms, med_8s
  14.3/14.7 ms, asr_en 30.2/32.4 ms, long_20s 21.9/23.1 ms (p50/p95);
  weighted WER 0.0430 unchanged; CPU direct-DFT fallback unchanged
  (RTF ~0.178-0.182, WER 0.0430).

## 1. Hardware ceilings (W7900 / gfx1100 / RDNA3)

| Item | Value | Source |
| --- | ---: | --- |
| GPU | Radeon PRO W7900, Navi 31, RDNA3 (`gfx1100` / `gfx11-generic`) | AMD spec / device query |
| Compute units / FP32 SIMD32 | 96 CUs, 2 SIMD32/CU (192 SIMD32), wave32 | AMD / rocminfo via hipEngine ROOFLINE |
| Boost clock | 2499 MHz (spec; 204 W cap active in our runs vs 295 W board TDP) | AMD spec / host policy |
| Memory | 48 GB GDDR6, 384-bit, **864 GB/s** theoretical; 96 MB Infinity Cache (L3), 6 MB L2, 64 KiB LDS/CU | AMD spec / hipEngine ROOFLINE |
| FP32 vector peak | 61.3 TFLOP/s | AMD spec |
| FP16/BF16 matrix (WMMA) peak | **123 TFLOP/s** (512 BF16 FLOPs/clock/CU × 96 CU × 2.499 GHz ≈ 122.9) | AMD GPUOpen RDNA3 WMMA guide; AMD spec |
| BF16 WMMA measured reference | **84.8 TFLOP/s** (`torch.matmul` 4096³, 69% of spec) | hipEngine ROOFLINE |
| Roofline ridge point | 142 FLOP/B (123 T / 864 GB/s); 98 FLOP/B using measured 84.8 T | calculated; hipEngine ROOFLINE |
| WMMA tile | fixed 16×16×16 per wave32/64; A/B fragments 8 VGPR each, C/D 8 VGPR in wave32; A/B replicated across half-waves; only 16×16 M/N tiles on RDNA3 | AMD GPUOpen WMMA guide |
| Per-dispatch cost (HIP reference) | ~1–3 µs typical (PM4 build, doorbell, MEC/SPI); graph replay gave only 2.6–3.9% end-to-end on decode | hipEngine ROOFLINE / tuning guide |

204 W cap caveat: the 295 W TDP spec peaks are an upper bound; sustained
`sclk` may be lower under our 204 W cap (hipEngine notes real sustained
bandwidth ~750–820 GB/s and clock throttling under load). Even after scaling
for the cap, our measured kernels reach only ~17–20% of the 123 TFLOP/s
WMMA peak, so the gap is kernel/traffic efficiency, not just power.

## 2. Workload model and raw FLOP/memory roofs

Exact linear/convolution/attention MAC counts for our token geometry
(`T = ceil(mel_frames/2)`, `T0=T/2`, `T1=T0/2`; attention counts QK,
relative-position bias dot, and AV; elementwise/softmax/SFU excluded from
GEMM FLOPs):

| Case | `T / T0 / T1` | GEMM+conv GFLOP | Unique weights | Raw compute roof @123 T | Ideal weight-stream roof @864 GB/s / 80% | Measured GPU warm TTFS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `short_1s` (1.0 s) | 50 / 25 / 12 | 13.73 | 946 MB | 0.11 ms | 1.10 / 1.37 ms | 31.67 ms |
| `med_8s` (8.0 s) | 400 / 200 / 100 | 114.43 | 946 MB | 0.93 ms | 1.10 / 1.37 ms | 15.67 ms |
| `asr_en` (15.05 s) | 753 / 376 / 188 | 215.32 | 946 MB | 1.75 ms | 1.10 / 1.37 ms | 35.86 ms |
| `long_20s` (20.0 s) | 1000 / 500 / 250 | 286.69 | 946 MB | 2.33 ms | 1.10 / 1.37 ms | 29.99 ms |
| max 30 s | 1500 / 750 / 375 | 430.04 | 946 MB | 3.50 ms | 1.10 / 1.37 ms | not measured |

FLOP distribution at 30 s: layers 391.3 GFLOP (layer0 67.2, layer1 33.6,
regular 14 layers 290.4; attention only ~5.8 GFLOP = 1.3%) + vocab
projections/self-conditioning 37.7 GFLOP (8.8%) + input linear ~1 GFLOP.
So raw FLOPs say "compute-bound and ~3.5 ms", but measured 8–20 s TTFS is
13–20× slower than even the ideal roofs, and attention—only ~1.3% of
FLOPs—takes a very large share of kernel time because its achieved throughput
is low. **The raw FLOP roof is the wrong optimization guide here**, exactly as
noted: these workloads are dominated by weight/activation traffic and
per-kernel efficiency, not FLOPs.

## 3. Why memory traffic, not FLOPs, sets the current ceiling

### 3.1 Weight traffic amplification from current M tiling

Our gfx11 WMMA path computes `MTiles=4` × 16 rows = 64 tokens per workgroup
task (MTiles1 for 16–32 tokens; scalar fallback for <16 tokens), so each
weight matrix is re-read `m_groups = ceil(tokens/64)` times (MTiles1:
`ceil(tokens/16)`; scalar <16 tokens: re-read once per token!). Whole-model
logical weight traffic (every GEMM invocation, including tied `encoder.out`
read by mid-layer and CTC head) under the current kernels:

| Case | `m_groups` T/T0/T1 | Weight traffic | Amplification vs 946 MB | Roof @864 / 80% | Measured GPU | Effective weight BW |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `short_1s` | 1 / 2 / 12 (scalar) | **12.20 GB** | 12.9× | 14.1 / 17.6 ms | 31.67 ms | 385 GB/s |
| `med_8s` | 7 / 4 / 2 | 2.56 GB | 2.7× | 3.0 / 3.7 ms | 15.67 ms | 163 GB/s |
| `asr_en` | 12 / 6 / 3 | 3.90 GB | 4.1× | 4.5 / 5.6 ms | 35.86 ms | 109 GB/s |
| `long_20s` | 16 / 8 / 4 | 5.20 GB | 5.5× | 6.0 / 7.5 ms | 29.99 ms | 173 GB/s |
| max 30 s | 24 / 12 / 6 | 7.79 GB | 8.2× | 9.0 / 11.3 ms | not measured | — |

Consequences:

- `short_1s` is dominated by the `<16`-token scalar fallback: weights are
  re-read ~12× for layers 2–15 and the vocab projections, and the measured
  31.7 ms is only ~1.8× above the amplified 80%-bandwidth roof. This is a
  concrete memory-bound failure mode; routing small M to the existing vector
  row-amortized path should collapse most of it.
- For longer clips, amplified weight traffic explains a large part of the
  gap, but effective weight HBM bandwidth is still only ~110–175 GB/s
  (13–20% of 864 GB/s): the GPU is not saturating DRAM either because much of
  the repeated data hits L2/L3/Infinity Cache, because each workgroup reloads
  activations too (below), and because non-GEMM kernels (attention, fbank,
  softmax, argmax) and launch boundaries serialize the request.

### 3.2 Logical A+B traffic and per-kernel arithmetic intensity

Each WMMA workgroup computes one 16-column N tile and reloads the A/input
fragment for every N tile; B/weights are reloaded for every M group. For a
BF16 linear `M×K×N` with `MTiles` M-tiles of 16 rows and `NTiles` N-tiles of
16 columns (current kernel `NTiles=1`):

```
FLOPs = 2*M*N*K
logical global bytes (A+B) = (MTiles + NTiles) * 16*K*2
                              * (M/(MTiles*16)) * (N/(NTiles*16))
AI = 16 * MTiles * NTiles / (MTiles + NTiles)  FLOP/B
```

With the current `MTiles=4, NTiles=1`, **AI ≈ 12.8 FLOP/B independent of M**
(12.1–12.7 measured for our production shapes; scalar path is much worse).
That is far below the BF16 ridge point (142 spec / 98 measured), i.e. deep in
the memory-hierarchy-bound regime. Using measured isolated kernel times:

| Kernel (375 tokens) | GFLOP | A traffic | B traffic | Total logical | AI FLOP/B | Achieved | Logical load rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bench_linear_ff1` 4096×1024 | 3.15 | 196.6 MB | 50.3 MB | 246.9 MB | 12.7 | 21.4 TFLOP/s | 1.68 TB/s |
| `bench_linear_q` 1024×1024 | 0.79 | 49.2 MB | 12.6 MB | 61.7 MB | 12.7 | 18.8 TFLOP/s | 1.48 TB/s |
| `bench_linear_ctc` 16384×1024 | 12.58 | 786.4 MB | 201.3 MB | 987.8 MB | 12.7 | 24.5 TFLOP/s | 1.93 TB/s |

The logical load rates are 1.5–1.9 TB/s—already approaching the measured L2
bandwidth (~2.88 TB/s) and above L3 (~2.30 TB/s) and VRAM (864 GB/s) in
hipEngine's RDNA3 reference—so the kernels are limited by repeated L2/L1
loads and instruction/latency stalls, not by FMA count. (These are analytical
logical bytes, not hardware counters; isolated repeated-dispatch weights of
8–34 MB also fit the 96 MB Infinity Cache, so isolated kernels are cache-hot
and not a DRAM-bandwidth measurement. hipEngine explicitly warns against
treating cache-hot microbenchmarks as DRAM roofs.)

Whole-utterance logical GEMM A+B traffic (including A re-reads) is ~12.6 GB
(8 s), ~25.5 GB (20 s), ~38.2 GB (30 s); averaged over the measured TTFS
that is 0.53–0.85 TB/s, while individual GEMMs reach 1.5–1.9 TB/s when
back-to-back—showing both tile-traffic amplification and non-GEMM/serialized
time in the request.

### 3.3 Non-GEMM kernel costs (isolated p50, 375-token/30-s shapes)

| Kernel/work | p50 | Share/observation |
| --- | ---: | --- |
| `granite_fbank_power` 30 s | 2.93 ms | direct DFT: ~3000×257×400 windowed terms at ~0.53 TFLOP/s; instruction/SFU-bound; ~7% of 20 s TTFS |
| attention weights + values 375 tokens | 258 + 190 = 448 µs/layer | combined ~0.67 TFLOP/s (QK+relbias+AV ≈0.30 GFLOP), ~1/3 of an isolated regular-layer linear time at T1=375 despite ~1.5% of FLOPs |
| softmax 375×16384 | 257 µs | two exp passes (~12 M exp); MFU/SFU and memory bound |
| argmax 375×16384 | 144 µs | two passes over 12 MB logits; ~171 GB/s; reduction/latency bound |
| GLU 375×4096→2048 | 8.7 µs | small; launch/memory; fusible into conv lin1 epilogue |
| LayerNorm 375×1024 | 4.4 µs | ~340 GB/s; launch/memory bound |
| launch count | ~302 dispatches/utterance | at 1–3 µs each ≈0.3–0.9 ms (~1–3% of 20–30 ms); not the primary bottleneck before fusion/tiling |

Approximate 20 s budget (derived from isolated p50s and block/token counts,
not a full kernel trace): layer GEMMs ~20 ms, attention ~5–6 ms (~20%),
fbank ~2 ms (~7%), vocab projections + softmax + argmax ~1.3 ms (~4%),
remaining elementwise/norm/launch ~2–3 ms. Attention's time share is much
larger than its FLOP share because of its low achieved throughput.

## 4. Internet evidence informing the estimates

All URLs are public references checked 2026-12-25:

1. **AMD Radeon PRO W7900 specs / datasheet** — 96 CUs, 48 GB GDDR6,
   384-bit, 864 GB/s, 61.32 TFLOP/s FP32, 295 W board power; AMD product
   page also lists FP16 matrix peak 123 TFLOP/s:
   <https://www.amd.com/en/products/graphics/workstations/radeon-pro/w7900.html>,
   <https://www.amd.com/content/dam/amd/en/documents/products/graphics/workstation/radeon-pro-w7900-datasheet.pdf>.
2. **AMD GPUOpen, "How to accelerate AI applications on RDNA 3 using WMMA"**
   — BF16 512 FLOPS/clock/CU (vs 256 FP16 on RDNA2); WMMA is a wave-wide
   16×16×16 tile instruction; 16×16 is the only RDNA3 WMMA shape; fragments
   consume VGPRs; wave32 A/B data replicated across half-waves; source
   layout/reuse matters:
   <https://gpuopen.com/learn/wmma_on_rdna3/>.
3. **hipEngine `ROOFLINE.md` (W7900/RDNA3 performance model)** — 96 CUs,
   2 SIMD32/CU, max 16 waves/SIMD, 864 GB/s VRAM, L1 6.14 TB/s / L2
   2.88 TB/s / L3 2.30 TB/s; BF16 WMMA measured 84.8 TFLOP/s (69% of 123
   spec); ridge point formula; VGPR occupancy cliffs; cache-hot warning;
   per-dispatch cost 1–3 µs and graph replay 2.6–3.9%:
   <https://raw.githubusercontent.com/shisa-ai/hipEngine/main/docs/ROOFLINE.md>.
4. **hipEngine `RDNA3-TUNING-GUIDE.md`** — "start from bytes and occupancy,
   not peak arithmetic"; WMMA only useful when enough real rows fill the
   16-row tile; M=1 wastes tile rows; byte/layout/reuse before intrinsics;
   LDS only to create reuse or repair a layout; clamps/barriers/VGPRs;
   validate leaf wins on the full product owner; rejected shortcuts
   ("WMMA for every linear", "more workgroups means higher occupancy",
   "stage everything in LDS", cache-hot bandwidth claims):
   <https://raw.githubusercontent.com/shisa-ai/hipEngine/main/docs/RDNA3-TUNING-GUIDE.md>.
5. **Kingsbury et al., "Design of the IBM Granite 5.0 TurboCTC ASR Model",
   arXiv:2609.20104v1 (2026)** — 16 Conformer blocks hidden 1024, output
   16384; block-diagonal attention and self-conditioning; inference speedups
   from replacing 1×1 convs with linear layers and optimized attention
   (RTFx 9229 → 13715, +49% on H100, batch 128); notes Shaw relative
   positional encoding precludes FlashAttention (relevant to fusing our
   relative-bias attention):
   <https://arxiv.org/html/2609.20104v1>.
6. **Roofline model methodology** (AI = FLOPs/bytes, ridge point = peak
   compute / peak bandwidth; memory vs compute bound):
   <https://docs.nersc.gov/tools/performance/roofline>,
   <https://en.wikipedia.org/wiki/Roofline_model>.

Evidence caveats: hipEngine's ROOFLINE/tuning numbers include RX 7900
XTX / gfx1100 measurements on the same Navi 31 GCD and are directional
references for W7900, not same-host guarantees; our W7900 is 204 W-capped;
we do not have hardware profiler counters in this Loom package, so the byte
counts above are analytical logical-traffic estimates, and isolated kernel
benchmarks are cache-hot repeated dispatches (weights 8–34 MB fit the 96 MB
Infinity Cache). A real full-request profile with rotation/cold caches and
kernel timestamps should be collected before claiming a specific bandwidth
shortfall.

## 5. Ranked optimization opportunities (informed by the model + evidence)

Expected savings are order-of-magnitude estimates for a 20 s utterance
(~30 ms GPU TTFS) from Amdahl-style share × plausible speedup; every item
still needs measurement on the idle GPU and full-request correctness/quality
gates.

| Priority | Opportunity | Why / evidence | Expected effect | Effort |
| ---: | --- | --- | --- | --- |
| 1 | **Raise GEMM reuse (N-tiling / multi-wave tiles / better grid)** — **DONE (`sw-gra.12.1`)** | Baseline `MTiles=4, NTiles=1` AI≈12.7 FLOP/B; isolated FF1/q/CTC at 1.5–1.9 TB/s logical loads, 19–25 TFLOP/s. Probes showed larger grids lose L1 weight reuse; NT2/MT4 drops occupancy 75→56% and hurts FF1/CTC; in-loop tail skip hurts low-wave serving. Implemented compile-time NTiles=2/MTiles=2 (32×32) for rows=1024 shapes only: 72 VGPR / 75% occupancy, same task count, ~20% less logical A+B traffic. | Measured isolated 375: Q 40.7→26.7 us (-34%), mid_in 625.8→463.9 us (-26%), FF1/CTC unchanged. Full serving final `long_20s` 27.95/29.02 ms, A/B ~5% better; med/asr neutral within variance; WER 0.0430 unchanged. | Done |
| 2 | **Fix small-M GPU path** — **DONE (`sw-gra.12.2`)** | `<16` tokens used `linear_scalar_dynamic`, rereading weights per token: `short_1s` logic weight traffic 12.9× (12.2 GB), 31.7 ms ≈1.8× amplified 80% roof. Implemented: padded 16-row WMMA `MTiles=1` with publish mask `token < tokens`; weight pass reads weights once per tile. | Measured `short_1s` 31.7→8.0 ms (3.94×); 12-token isolated FF1 277→14.7 us, Q 50.6→9.3 us, CTC 1177→142 us; WER unchanged. | Done |
| 3 | **Fuse/optimize block relative-position attention** — **DONE (`sw-gra.12.3`)** | Two kernels 448 µs/layer at 375 tokens (~0.67 TFLOP/s); weights buffer materialized globally; per-key workgroup reductions; at 20 s attention ~5–6 ms despite ~1.5% FLOPs. Implemented fused 4-query-token/head kernel: Q/probs in regs/LDS (2 KiB), BF16x4 K/R/V loads, K/V shared across query tile, F32 values, BF16-rounded probs; portable single-lane fallback on x86; old kernels kept as oracle. | Isolated 375 fused 71.9 µs vs 450.2 µs separate (6.3×). Full serving A/B: med 16.36→14.50 ms, asr 34.99→31.64 ms, long 29.85→24.29 ms; WER 0.0430 unchanged. | Done |
| 4 | **FFT-based log-mel front end** — **DONE (`sw-gra.12.4`)** | Direct DFT 2.93 ms/30 s (~0.53 TFLOP/s); implemented gfx11 workgroup real FFT from benvanik `experimental/fft` helpers (`granite_fft.h`, 512-point, LDS frame+workspace, 64-thread workgroups), portable x86 direct-DFT fallback kept. | Isolated 30 s fbank 2,928.9→28.8 µs (~101×); frontend fixtures pass both targets + GPU sanitizer; full serving long_20s 21.9 ms, asr 30.2 ms, med 14.3 ms, WER 0.0430 unchanged. | Done |
| 5 | **Softmax single-exp pass; fuse CTC head+argmax** | softmax does 2× exp (257 µs at 375); argmax reads 12 MB twice (144 µs); could store F32 exp in scratch / online softmax, fuse argmax with ctc head or single-pass argmax. | ~0.1–0.25 ms saved per utterance (~0.5%); low priority but simple after main wins. | Low |
| 6 | **Conv module/store fusion** | GLU (8.7 µs) and conv pointwise lin1 write/read a 3 MB `[T,4096]` interim at 375; fuse GLU into paired-row linear tile or fuse BN/SiLU/dwconv already fused; saves a launch + memory. | ~0.05–0.2 ms per utterance (~0.5%); modest. | Low–medium |
| 7 | **Dispatch/kernel fusion vs graph replay** | ~302 launches at 1–3 µs = 0.3–0.9 ms (1–3%); hipEngine graph replay only 2.6–3.9% on decode; fusion of repeated small kernels (layernorm/residual, norm+linear) has more upside than replay alone. | 1–3% at best without structural fusions. | Low (if Loom exposes replay) / medium for fusions |
| 8 | **CPU path** | Already ~0.18 RTF (~5.5× real time); scalar loops in fbank/dwconv/glu/pool/attention/softmax/argmax could be vectorized like the linear path; CPU is correctness/oracle target, not latency target. | RTF ~0.18 → ~0.1–0.12 expected from fbank/FFT + vectorizing non-linear kernels; reported separately, never traded for GPU correctness. | Medium |

### Recommended first experiments (cheap probes before implementation)

1. **Occupancy probe on existing kernels**: change WMMA launch grid from 1024
   to 2048/4096 workgroups (cube grid still grid-strides over tasks) and
   measure FF1/q/CTC isolated `dispatch_complete`; check compile-report VGPR/occupancy
   and full request. Confirms whether resident-wave shortage (vs tile traffic)
   limits the 1024-wave grid.
2. **NTiles=2/4 prototype** in `granite_linear_tile` (one wave computes 2/4
   adjacent N tiles per k-step, reusing A fragments) with register/occupancy
   report; verify against existing unit fixtures and compare logical A+B
   traffic reduction (expected AI 12.7→21/32 FLOP/B).
3. **Small-M routing probe**: select `linear_vec_dynamic` for gfx11 `tokens <
   16` (already in-tree for non-gfx11) and measure `short_1s` RTF; expected
   to confirm the memory-traffic model.
4. **Attention sketch**: fuse scores→softmax→values for block 128 using LDS
   for probabilities and lane-stride key QK, preserving relative bias; compare
   against existing `attn_expected` fixture and full transcripts.
5. **Fbank FFT prototype**: 512-point real FFT + existing mel filters; compare
   `fbank_expected_{1s,odd}` fixtures; measure 30 s fbank p50.
6. **Cold-cache/server profile**: add a rotating weight read / cold-cache
   serving run or collect Loom/runtime counters if available, to replace the
   analytical DRAM vs L2 attribution with measured traffic before larger tile
   changes.

Priority order for implementation: **#2 small-M routing (done) → #1 GEMM reuse
(done) → #3 attention (done) → #4 FFT fbank (done) → #5/#6 micro-fusions #7
dispatch** (remaining low-priority beads). The memory-traffic model says the biggest wins come from reducing
repeated weight/activation tile loads and improving resident-wave latency
hiding, not from reducing arithmetic operation count.

---

## 6. Strix Halo (`gfx1151`) Optimization — Load-Time Packing, 4-Wave Split-K & LDS-Only Barriers (2026-12-30)

Profiling the validated upstream baseline (`51f683a`) on AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, 32 MB MALL, LPDDR5X-8000 256-bit theoretical bus peak **256 GB/s**, canonical `loom-roofline` streaming read **228 GB/s** — **4.15 ms** floor for 946.25 MB resident weights and **4.27 ms** for 973.73 MB 1× across all 164 GEMM reads including the tied `encoder.out.weight` read twice — and local cold-DRAM streaming read **223.2 GB/s** — **4.24 ms** / **4.36 ms**) revealed a different bottleneck regime than the 96-CU / 96 MiB Infinity Cache W7900:

### Root Causes Identified via HAL Profiling & ISA Inspection
1. **93–95% of GPU busy time in BF16 linear GEMMs:** HAL per-dispatch profiles showed baseline GPU busy time was **19.01 ms** on 3.15 s audio (`T1=39`, **92.8%** GEMMs), **34.59 ms** on 8.0 s (`T1=100`, **93.3%** GEMMs), and **82.33 ms** on 20.0 s (`T1=250`, **94.8%** GEMMs).
2. **16-way uncoalesced strided global fragment loads:** On cold DRAM (`--input-ring-count=16`), direct `vector.fragment.load` on row-major `[N, K]` weights issued 16 distinct strided global addresses per wave (`(lane % 16) * 2048 B` up to `32768 B`), wasting ~75% of every cache line and capping `ctc` / `mid_in` at 35–52 GB/s.
3. **Unnecessary L0/L1 cache flushes from generic barriers:** `loom::kernel::workgroup::barrier()` lowers to `buffer_gl1_inv` + `buffer_gl0_inv` + two `s_barrier`s on `gfx11`. Replacing workgroup barriers guarding LDS-only scratch with explicit `loom::kernel::barrier<loom::memory_space::workgroup, loom::atomic::scope::workgroup, loom::atomic::ordering::acq_rel>()` (and `subgroup`-scoped fences for single-wave LDS aliasing) eliminated all `buffer_gl*_inv` instructions and improved LDS-tiled kernels by 20–50%.

### Rejected Designs (Cold-DRAM Microbenchmarked)
- **B-only LDS staging (loading A directly from global):** 2–5× slower than both-A-and-B LDS on `ff2`/`mid_in`/`ctc` because global `A` fragment loads suffer the same 16-way strided penalty.
- **Manual software register prefetching (`BFloat8 pf_a[4], pf_b[4]`):** 35–70% slower across shapes due to VGPR bloat (88 → 112–168 VGPRs) and conditional join serializing `s_waitcnt`.
- **8-wave `128×128` tiles:** 36.8 KiB LDS + 120 VGPRs dropped occupancy and left CUs under-subscribed on `N=1024`/`4096`.

### Implemented Design
- **Load-time `[N/16, K/16, 16, 16]` BF16 weight packing (`program/model/weights.loom` + `commands.cxx`):** Reorders all 163 2D conformer/CTC linear weight tensors once at model load (**6.2–6.3 ms** total GPU time on Strix Halo, identical byte length, zero extra resident VRAM — load-time staging uses up to 33.55 MB transiently for the largest `16384×1024` tensor — and zero checkpoint changes; cold `loom-import-cxx` + `loom-link` + `loom-compile` for all 9 commands / 65 distinct kernel definitions (51 command-launched: 44 serving + 7 `granite_pack_*`, plus 14 standalone/oracle) on `amdgpu:gfx11-generic` completes in **1.05 s** (`0.12 s` import + `0.93 s` link/compile)). Every `16×16` WMMA RHS tile becomes 512 contiguous bytes on `gfx11` while preserving contiguous 8-wide BF16 loads for the portable `x86:avx2` fallback (`linear_vec_packed_dynamic`).
- **4-wave (`128`-thread) packed split-K WMMA (`wmma_packed_splitk<MTiles, 4>`):** Used for `M <= 64` across all shapes and for `N=1024` wide-K shapes (`ff2`, `conv2`, `mid_in`, `input_linear`). Zero LDS and zero barriers inside the K-loop; N-major tile order maximizes L2 weight reuse across M-tiles; 75% occupancy (80 VGPRs).
- **4-wave hybrid packed LDS-A (`wmma_packed_ldsA<32|64>`):** Used for `M > 64` on `RowsN=4096` (`BN=32`, 87% occupancy) and `RowsN=16384` / `1024×1024` (`BN=64`, 75% occupancy). Stages only `A` (9 KiB LDS, bank-conflict-free stride 72, aliased epilogue scratch) and streams packed `B` directly from global/L2.
- **Unpacked 4-wave coalesced LDS-tiled fallback (`wmma_lds_wg128<64, 16, true>`):** Retains full compatibility for unpacked `[N, K]` unit tests and external callers with 2.2–6.2× faster cold-DRAM execution.
- **LDS-only barriers in `attn_fused_body`:** Replaces three generic `workgroup::barrier()` calls guarding LDS `probs` with workgroup-memory-only barriers.

### Measured Results on Strix Halo (`gfx1151` Hardware, Compiled for `amdgpu:gfx11-generic`, `completion_spin_ns=2000000`)

> Note: Latency, throughput, and dispatch-profile figures below are hardware-specific to AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, 40 CUs, 32 MB MALL, 256 GB/s LPDDR5X-8000 bus peak / 228 GB/s canonical `loom-roofline` streaming read / 223.2 GB/s local cold-DRAM read) compiled with `--target=amdgpu:gfx11-generic`. Other `gfx11` GPUs (e.g., W7900) have different CU/cache/bandwidth ratios and were not re-benchmarked in this pass.

#### Interleaved ABBA Serving Latency (Single `loom-serve`, 8 ABBA cycles = 16 reqs/model/clip)

| Audio Clip | Baseline p50 (min) | Optimized p50 (min) | Speedup | Transcript Parity |
| --- | ---: | ---: | ---: | :---: |
| `1.0s` (`T1=12`) | 16.57 ms (16.45 ms) | **8.08 ms** (7.75 ms) | **2.05×** | EXACT |
| `2.0s` (`T1=25`) | 20.31 ms (20.08 ms) | **8.74 ms** (8.30 ms) | **2.32×** | EXACT |
| `3.15s` speech (`T1=39`) | 20.30 ms (20.01 ms) | **8.85 ms** (8.03 ms) | **2.29×** | EXACT |
| `5.0s` (`T1=62`) | 22.50 ms (22.25 ms) | **9.89 ms** (9.58 ms) | **2.28×** | EXACT |
| `8.0s` (`T1=100`) | 36.26 ms (35.17 ms) | **12.96 ms** (12.59 ms) | **2.80×** | EXACT |
| `20.0s` (`T1=250`) | 78.28 ms (76.43 ms) | **23.04 ms** (21.88 ms) | **3.40×** | EXACT |

- **HAL GPU busy:** 3.15 s dropped **19.01 → 7.33 ms** (**2.59×**; **973.73 MB / ~6.20 ms GEMM-only = 157.1 GB/s** out of 7.33 ms total HAL busy, i.e., **68.9%** of 228 GB/s canonical Loom streaming read, **61.3%** of 256 GB/s theoretical bus peak, **70.4%** of 223.2 GB/s local cold-DRAM read; `mid_in` reached **205.8 GB/s** = 90.3% / 80.4% / 92.2%, `ff_lin2_t2` **196.5 GB/s** = 86.2% / 76.8% / 88.0%); 20.0 s dropped **82.33 → 18.55 ms** (**4.44×**).
- **Isolated `bench_kernels` p50 (`dispatch_complete`):** `ctc_head_12` 645.5 → **61.3 µs** (10.53×), `ctc_head_375` 3443.8 → **374.6 µs** (9.19×), `enc_ff1_375` 980.1 → **124.5 µs** (7.87×), `enc_q_375` 311.5 → **49.3 µs** (6.32×), `mid_in_375` 4926.5 → **1603.6 µs** (3.07×), `enc_q_12` 19.7 → **8.4 µs** (2.35×), `enc_ff1_12` 45.8 → **21.2 µs** (2.16×).
- **Runtime validation gates:** 22/22 unit cases (2 frontend + 20 encoder, covering packed split-K 12-token small-M, `wmma_packed_ldsA<32|64>`, multi-N-block / multi-K-step, boundary token counts `1, 16, 17, 32, 33, 48, 49, 64, 65`, in-place residual aliasing, defensive `wmma_ok == 0` / non-divisible-N fallback guards, and unpacked odd-row `rows=17` vector fallback) pass on Strix Halo (`gfx1151`, `amdgpu:gfx11-generic`) with `--sanitizer=access` and on `x86:avx2` CPU (`task`); 22/22 real speech clips produce bit-exact transcripts across `default`, `streaming` (8.29 ms vs 20.03 ms), and `cpu` (0.126 RTF) presets.
- **Cross-target compile check (compile-only for non-`gfx11` GPUs):** All 65 production kernels (`program/model/granite.cxx`) and 32 unit-test kernels (`test/loom/test_kernels.cxx`) link and compile cleanly for `amdgpu:gfx11-generic`, `amdgpu:gfx12-generic`, `amdgpu:gfx942`, `amdgpu:gfx90a`, and `x86:avx2` (`program/model/weights.loom` also passes `loom-lint` and `loom-format --check`). Non-`gfx11` GPU targets lower to the portable `linear_vec_packed_dynamic` fallback and were compile-verified only (no `gfx9`/`gfx12` hardware runtime testing performed).
