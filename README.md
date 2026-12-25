# Granite Speech 5.0 470M TurboCTC in Loom

A source-defined [Loom](https://github.com/ROCm/hrx-system/tree/main/loom)
model package for
[Granite Speech 5.0 470M TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc),
ported to run locally on an AMD Radeon PRO W7900 (`amdgpu://1`) and on x86-64
CPU (`--device=task`) without a PyTorch/ROCm serving stack in the middle.
This is the fast/small non-autoregressive CTC companion rung in media-hub's
ASR ladder (wave-2 bead `sw-gra.6`).

The package implements the Granite Speech 5.0 470M TurboCTC architecture end
to end in portable Loom C++:

- 16 kHz mono log-mel + delta front end: 512-point STFT / 400-sample Hann
  window / 160-sample hop, 80 HTK mel bins (torchaudio defaults), log floor
  8 dB, `/4 + 1`, `win_length=3` deltas, two consecutive mel frames stacked
  into 320-dim features, rounded to BF16 at the encoder input;
- 16-layer conformer acoustic encoder (hidden 1024, 8 heads x 128, FFN 4096,
  SiLU, block relative-position attention with 128-frame blocks, GLU +
  depthwise conv kernel 7 + F32 BatchNorm + SiLU convolution module); layers
  0 and 1 subsample time by 2 (stride-2 depthwise conv + mean-pooled residual)
  for 8x total downsampling to 12.5 Hz; self-conditioned CTC injection after
  layer 7 via the tied 16,384-vocab output head and `out_mid` projection;
- tied CTC head over 16,384 multilingual BPE tokens, greedy frame argmax,
  greedy CTC collapse (group consecutive equal tokens, drop blank 0),
  `skip_special_tokens` tokenizer decode (`<|nospeech|>` -> empty transcript),
  native punctuation/capitalization; 7 languages (English, French, German,
  Spanish, Portuguese, Italian, Japanese);
- recognition service ABI 1 (`kind: "recognition"`, version 1): continuing
  normalized F32 PCM input with explicit EOF, bounded 30 s input credit, typed
  finalized transcript events; v0 performs one full-context cold encode + CTC
  at utterance commit (the finite HTTP upload `POST /v1/audio/transcriptions`
  is the observed path).

No checkpoint or tokenizer files are committed here. The portable card in
[`model.json`](model.json) points at the original Hugging Face snapshot by
origin descriptors, with `model.json.lock` recording the verified asset
hashes; [`loom-fetch`](https://rocm.github.io/hrx-system/loom/serving/workflows/fetch-and-serve/)
(or `loom-serve` on first load) materializes a relocatable local card with the
weights next to it.

## Layout

```text
model.json                       portable model card
model.json.lock                  asset lock (checkpoint + tokenizer hashes)
program/model/                   model kernels and encode command program (C++)
program/model/weights.loom       identity weight-preparation policy
program/service/recognition/     recognition ABI 1 prepare/control programs
docs/porting-notes.md            numerical contract, validation record, limits
docs/cxx-authoring-notes.md      C++ authoring/A-B and GPU-validation notes
docs/roofline-optimization.md    calculated roofline/memory-traffic model + optimization opportunities
test/                            kernel unit checks + fixtures, benchmark runner,
                                 stdlib-only smoke/boundary/bench scripts
tools/verify_checkpoint.py       pinned snapshot size/hash verifier
```

## Requirements

- A tip-of-tree **hrx-loom** build with the C++ frontend facades from
  [`stellarmuppet/hrx-system`](https://github.com/stellarmuppet/hrx-system)
  `main` @ `ad1e21cf40` (upstream draft PR #4256 / issue #4255). On the
  workspace dev host the staged tools live in
  `/home/stella/workspace/venvs/hrx-serve/bin`; pass
  `--loom-bin-dir=/home/stella/workspace/venvs/hrx-serve/bin` to the test
  runners or put that directory first on `PATH`. (The older packaged 0.3.0
  SDK in the workspace `.venv` predates C++ facade features used here.)
- A verified checkpoint copy of `ibm-granite/granite-speech-5.0-470m-turboctc`
  at revision `b8e0718e5b6d70b2e079add8a07c7689c95b89f1` (2026-10-21
  multilingual release, Apache-2.0; 14 files, 949,344,542 bytes;
  `model.safetensors` 946,311,576 bytes sha256
  `5b569c3744c42a9172ac976881539926b66176d03fbaaa3c51b5d2960067f6fc`).
  On the dev host it is archived read-only at
  `/archive/checkpoints/huggingface/ibm-granite/granite-speech-5.0-470m-turboctc/b8e0718e5b6d70b2e079add8a07c7689c95b89f1/`
  and verified locally at
  `checkpoints/huggingface/ibm-granite/granite-speech-5.0-470m-turboctc/b8e0718e5b6d70b2e079add8a07c7689c95b89f1/`
  (workspace git-ignored). `tools/verify_checkpoint.py` checks the local copy.
- A Loom-supported compute device: AMD Radeon PRO W7900 (`amdgpu://1` on the
  dev host, target `amdgpu:gfx11-generic`) or x86-64 CPU (`--device=task`,
  target `x86:avx2`; `x86:scalar` is blocked by the same compiler math
  policy gap `LOWERING/034` accepted for the Qwen3-ASR wave-1 port).

Local direct-serve setup on the dev host (paths are git-ignored):

```sh
ln -sfn /home/stella/media-hub-ws/checkpoints/huggingface/ibm-granite/granite-speech-5.0-470m-turboctc/b8e0718e5b6d70b2e079add8a07c7689c95b89f1/model.safetensors model.safetensors
ln -sfn /home/stella/media-hub-ws/checkpoints/huggingface/ibm-granite/granite-speech-5.0-470m-turboctc/b8e0718e5b6d70b2e079add8a07c7689c95b89f1/tokenizer.json tokenizer.json
```

## Serving

```sh
# GPU (W7900, GPU 1): ~0.95 GB parameters in an elastic pool (2 GiB is ample)
/my/venv/bin/loom-serve --device=amdgpu://1 --pool_backing=elastic \
  --memory_bytes=2gib --workers=8 --model=model.json --preset=default \
  --listen=127.0.0.1:18080

# CPU: fixed backing, ~0.95 GB weights + ~80 MiB workspace
/my/venv/bin/loom-serve --device=task --pool_backing=fixed --workers=8 \
  --model=model.json --preset=cpu --listen=127.0.0.1:18081
```

On the dev host use
`/home/stella/workspace/venvs/hrx-serve/bin/loom-serve`. Registration compiles
one command program / 43 kernels and is ready in ~0.6 s; the first GPU request
activates the 946,249,728 B (902.4 MiB) parameter set (elastic pool; ~106 ms
observed cold for an 8 s clip including activation). Check `/v1/status` until
`registration: ready` and `parameters.primary.phase: ready` before sending
requests (the server listens while cold `prepare` is still finishing).

Transcribe a recording:

```sh
curl --fail-with-body http://127.0.0.1:18080/v1/audio/transcriptions \
  -F model=ibm-granite/granite-speech-5.0-470m-turboctc \
  -F 'file=@recording.wav;type=audio/wav' \
  -F response_format=json
```

`language` (optional) accepts one of the 7 supported languages by name or code
(`English`/`en`, `French`/`fr`, `German`/`de`, `Spanish`/`es`,
`Portuguese`/`pt`, `Italian`/`it`, `Japanese`/`ja`); it is validated as an
advisory hint only because the CTC encoder has no language-conditioning
tokens. Unsupported language strings and non-empty `prompt` are rejected with
HTTP 400. `temperature` is greedy-only (0); only transcript output is
supported. Raw/encoded uploads follow Loom's HTTP audio profile; maximum
duration is 30 s (480,000 frames); longer uploads return HTTP 400 and leave
the model ready. Inputs shorter than 70 ms (1120 safe samples) are zero-padded
to 70 ms. On silence/non-speech the model emits `<|nospeech|>`/blank, which
decodes to an empty transcript.

The portable card also materializes with `loom-fetch` using the archived/local
checkpoint (the fetched card keeps the selected preset):

```sh
loom-fetch model.json --preset=default --offline \
  --origin=checkpoint=/home/stella/media-hub-ws/checkpoints/huggingface/ibm-granite/granite-speech-5.0-470m-turboctc/b8e0718e5b6d70b2e079add8a07c7689c95b89f1 \
  --output=scratch/fetched
loom-serve --device=task --pool_backing=fixed --model=scratch/fetched/model.json --preset=default --listen=127.0.0.1:18082
```

Refresh `model.json.lock` with `loom-fetch model.json --update-lock
--all-variants` (asset scope; program/source edits stay Git-versioned).

## Tests

On the dev host run with tip tools:

```sh
BIN=/home/stella/workspace/venvs/hrx-serve/bin
python3 test/run_loom_unit.py --loom-bin-dir=$BIN --device=amdgpu://1
python3 test/run_loom_unit.py --loom-bin-dir=$BIN --device=task
python3 test/run_loom_unit.py --loom-bin-dir=$BIN --device=amdgpu://1 --sanitizer=access
python3 test/run_loom_bench.py --loom-bin-dir=$BIN --device=amdgpu://1 \
  --measure=dispatch_complete --batch-size=32 --max-batches=50
```

Live-server checks are stdlib-only and take `--url`:

```sh
python3 test/smoke_asr.py --url http://127.0.0.1:18080
python3 test/asr_boundary.py --url http://127.0.0.1:18080
python3 test/bench_asr.py --url http://127.0.0.1:18080 \
  --manifest test/bench_cases.json --warm-repeats 5 --json-out bench_gpu.json
```

Speech fixtures are documented local files (git-ignored) under the workspace
`scratch/audio/` directory:

- `bench_en_1s.wav` — 1.0 s English quip, reference `Mm-hmm.`
- `bench_med_8s.wav` — 8 s English utterance
- `asr_en.wav` — 15 s 48 kHz English utterance
- `bench_long_20s.wav` — 20 s long utterance

`test/bench_cases.json` records the ground-truth references and per-case
audio geometry. `test/smoke_asr.py` checks `/v1/status`, tokenizer detokenize
oracle, short and longer English transcripts (WER against ground truth),
text response formatting, silence/nospeech -> empty, language-hint acceptance
and rejection, and prompt rejection. `test/asr_boundary.py` checks empty WAV,
1 s silence, exactly 480,000 frames, 480,001-frame HTTP 400 rejection with
health, and client disconnect cancellation/health.

## Benchmarks

Informal client-side numbers from the development workstation **as-is** — the
headless compute AMD Radeon Pro W7900 (`amdgpu://1`) running under a
self-imposed **204 W board power cap** (intentional, for stability under
sustained load). They are not a claim about an uncapped card or a different
host. Client wall time and server `service_ms` agreed closely.

### Test workstation

- **CPU:** AMD Ryzen Threadripper 3970X (32 cores / 64 threads)
- **RAM:** 128 GiB DDR4; **GPUs:** 2 × AMD Radeon Pro W7900 48 GB; GPU 1
  (`0000:4c:00.0`, `amdgpu://1`) is the compute card
- **OS:** Fedora Linux 45, kernel 7.3.9; GPU runtime: 204 W cap, runpm off
- **Toolchain:** `stellarmuppet/hrx-system` `main` @ `ad1e21cf40`, staged tip
  tools in `/home/stella/workspace/venvs/hrx-serve/bin`; model code commit
  `bbce007` (+ validation docs commit); BF16 native weights/activations (no
  quantization); checkpoint served from the verified local NVMe copy.

### Serving latency and WER

Measured with `test/bench_asr.py --manifest test/bench_cases.json
--warm-repeats 5` (GPU) / `--warm-repeats 1` (CPU) at concurrency 1 after
`smoke_asr.py` warmup. `cold` is the first request for a case in that run;
fresh-model GPU cold for `med_8s` (separate fresh `loom-serve`, first request,
includes elastic weight activation) was **106.2 ms** client wall (102.3 ms
server), then 16.6 ms warm. TTFS is client wall time from request start to
final response for a finite upload; RTF = wall time / audio duration. WER
compares normalized word tokens against ground-truth references on the same
audio (English-only; no CJK normalization needed).

GPU (W7900, 204 W cap, `--pool_backing=elastic --memory_bytes=2gib
--workers=8 --preset=default`):

| Case | Audio | GPU cold TTFS | GPU warm TTFS p50 / p95 | GPU RTF p50 | WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| `short_1s` (en) | 1.0 s | 11.0 ms | 7.9 / 8.2 ms | 0.008 | 0.0000 |
| `med_8s` (en) | 8.0 s | 13.7 ms (fresh 106.2 ms) | 14.3 / 14.7 ms | 0.002 | 0.1000 |
| `asr_en` (en) | 15.05 s | 31.1 ms | 30.2 / 32.4 ms | 0.002 | 0.0278 |
| `long_20s` (en) | 20.0 s | 21.0 ms | 21.9 / 23.1 ms | 0.001 | 0.0278 |

CPU (`--device=task --pool_backing=fixed --workers=8 --preset=cpu`):

| Case | Audio | CPU cold TTFS | CPU warm TTFS p50 | CPU RTF p50 | WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| `short_1s` (en) | 1.0 s | 180.2 ms | 177.8 ms | 0.178 | 0.0000 |
| `med_8s` (en) | 8.0 s | 1436.6 ms | 1424.5 ms | 0.178 | 0.1000 |
| `asr_en` (en) | 15.05 s | 2689.2 ms | 2698.4 ms | 0.179 | 0.0278 |
| `long_20s` (en) | 20.0 s | 3659.7 ms | 3639.6 ms | 0.182 | 0.0278 |

Weighted WER across the four cases is **0.0430** on both GPU and CPU. The GPU
warm TTFS p50/p95 is far inside the 250/500 ms budget at every length. The
optimization bead `sw-gra.12.2` routed small-token (`T1 < 16`) gfx11 linears to
a padded 16-row WMMA tile instead of the scalar weight-rereading fallback,
reducing `short_1s` from 31.7/31.8 ms to 8.0/8.1 ms (3.94×) and removing the
short-clip latency floor. Optimization `sw-gra.12.1` added a compile-time
N-tiled 32×32 WMMA provider for rows=1024 shapes (72 VGPR/75% occupancy, ~20%
less logical A+B traffic), cutting isolated Q 40.7→26.7 us and mid_in
625.8→463.9 us; full serving `long_20s` improved ~5% in alternating A/B.
Optimization `sw-gra.12.3` fused block relative-position attention (four query
tokens/head per workgroup, Q/probabilities in registers/2 KiB LDS, shared
K/V, BF16x4 loads), cutting isolated attention 450.2→71.9 us (6.3×) and full
serving A/B med 16.36→14.50 ms, asr 34.99→31.64 ms, long 29.85→24.29 ms; WER
stayed 0.0430. Optimization `sw-gra.12.4` replaced the gfx11 direct-DFT
fbank with the adapted benvanik workgroup 512-point real FFT
(`program/model/granite_fft.h`), cutting isolated 30 s fbank 2,928.9→29.7 µs
(~101×) and final serving to the numbers above (x86 direct-DFT fallback
retained). Earlier baseline numbers and full roofline analysis are in
`docs/roofline-optimization.md`. The CPU path is a portable vectorized
task-device path (~0.18 RTF, about 5.5× faster than real time).

Memory/status (GPU, elastic 2 GiB pool): parameters reserved/committed
`946,249,728` B (902.4 MiB); pool retained reserved `1,026,088,960` B,
committed and peak `1,080,467,456` B (~1.01 GiB); workspace committed
~79.8 MiB (fresh) to ~84.1 MiB (full suite). Registration cold prepare
~0.62 s; compilation event: 1 command, 43 kernels, 0 warnings, 0 errors.
CPU fixed backing: active parameters 946,249,728 B + ~80 MiB workspace;
registration ~0.60 s. Kernel-level timings sit in `docs/porting-notes.md`.

### Isolated kernel benchmarks

Idle-GPU `dispatch_complete` numbers from `test/run_loom_bench.py
--measure=dispatch_complete --batch-size=32 --max-batches=50` (10/10
correctness checks passed; 375-token production shapes, 30 s fbank, plus
12-token small-M cases):

| Kernel | Workload | p50 | p90 |
| --- | --- | ---: | ---: |
| `granite_fbank_power` | 3000 frames / 30 s | **28.8 µs** | 30.8 µs |
| `granite_layernorm` | 375 tokens × 1024 | 4.3 µs | 6.0 µs |
| `granite_attn_weights` (oracle) | 375 tokens, 8 heads | 259.2 µs | 265.0 µs |
| `granite_attn_values` (oracle) | 375 tokens, 8 heads | 192.0 µs | 195.8 µs |
| `granite_attn_fused` | 375 tokens, 8 heads | **71.9 µs** | 73.3 µs |
| `bench_linear_ff1` | 375 tokens, 1024→4096 SiLU | 147.4 µs | 149.0 µs |
| `bench_linear_mid_in` | 375 tokens, 16384→1024 resid | 465.3 µs | 468.1 µs |
| `bench_linear_q` | 375 tokens, 1024→1024 | 25.9 µs | 26.3 µs |
| `bench_linear_ctc` | 375 tokens, 1024→16384 | 519.4 µs | 543.3 µs |
| `bench_linear_ff1_12` | 12 tokens, 1024→4096 SiLU | 14.7 µs | 14.8 µs |
| `bench_linear_q_12` | 12 tokens, 1024→1024 | 9.3 µs | 9.4 µs |
| `bench_ctc_head_12` | 12 tokens, 1024→16384 | 142.0 µs | 146.4 µs |
| `granite_glu` | 375 tokens, 4096→2048 | 8.6 µs | 8.7 µs |
| `granite_softmax_vocab` | 375 × 16384 | 257.3 µs | 257.8 µs |
| `granite_ctc_argmax` | 375 × 16384 | 143.8 µs | 144.3 µs |

These are single-dispatch microbenchmarks, not serving numbers. Full compile
reports (gfx11 and x86:avx2, 0 errors/0 warnings), unit/sanitizer results, and
the validation record are in [`docs/porting-notes.md`](docs/porting-notes.md).

### Comparison with Qwen3-ASR-1.7B and Moonshine

Same workstation, concurrency 1, ground-truth English WER; Qwen3-ASR rows are
from its validated package README (`/home/stella/media-hub-ws/sources/qwen3-asr-loom`,
current optimized wave-1 package) for overlapping fixtures:

| Model | Weights | Languages | `med_8s` TTFS p50 (GPU) | `long_20s` TTFS p50 (GPU) | CPU RTF `med_8s` / `long_20s` | `med_8s` / `long_20s` WER |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Granite Speech 5.0 470M TurboCTC | 0.95 GB | 7 (+ no Chinese) | 14.3 ms | 21.9 ms | 0.178 / 0.182 | 0.1000 / 0.0278 |
| Qwen3-ASR-1.7B (optimized wave-1) | 4.08 GB | 52 + language ID | 232.2 ms | 423.6 ms | 1.902 / 1.722 | 0.0500 / 0.0278 |
| Moonshine Streaming Tiny | ~0.1–0.2 GB | English | not re-measured | not re-measured | not re-measured | not re-measured |

Granite is ~16×/19× lower GPU TTFS (`med_8s`/`long_20s`) and ~10× lower CPU RTF than Qwen3-ASR on the
overlapping 8 s/20 s fixtures at ~4.3× smaller weight footprint, with slightly
higher WER on `med_8s` (filler `hm`/`mhm` vs `Hmm.`, `in` vs `and`) and equal
WER on `long_20s`; Qwen covers 52 languages including Chinese and language
conditioning. The Moonshine bring-up baseline was not re-measured here (the
same caveat as the wave-1 Qwen notes; the cached Moonshine package fails CPU
registration on this toolchain), so no Moonshine latency/WER number is claimed.

## Known limits

- v0 is full-context cold encode + CTC at utterance commit; no partial
  transcripts, no cached-prefix/streaming state, no activity/timestamps/
  diarization/word alignment (the model provides none natively).
- Seven supported languages only (En/Fr/De/Es/Pt/It/Ja); language hints are
  validated advisory input only; prompts are rejected.
- Max recording length is 30 s (480,000 samples); longer uploads return HTTP
  400 and leave the model ready. Inputs shorter than 70 ms are zero-padded to
  70 ms; reference `GraniteSpeech5FeatureExtractor` itself fails below 1120
  samples.
- Native BF16 weights/activations are preserved (F32 BatchNorm/LayerNorm/
  softmax/accumulations as in the checkpoint); no quantization in v0.
- BF16 near-tie filler/punctuation differences occur between GPU, CPU, and
  the float/BF16 HF reference (e.g. `hm`/`mhm` for `Hmm.`, extra trailing
  period); weighted WER matches on both targets (0.0430).
- CPU `x86:avx2` is validated; `x86:scalar` remains blocked by compiler gap
  `LOWERING/034` (documented in `docs/porting-notes.md`; same accepted
  exception as Qwen3-ASR). CPU access sanitizer is not supported by the task
  HAL backend (`flags 0x3`).
- GPU short inputs (`T1 < 16`, roughly < 1.3 s) now use a padded 16-row WMMA
  tile (reads weights once per task) and are 8.0 ms for 1 s; remaining
  optimization opportunities are tracked under `sw-gra.12`.
- The WER fixture set is tiny and informal (4 local English clips); it is a
  sanity check, not a broad corpus evaluation.

## Generated with

The port, optimization pass, validation runs, benchmarks, and documentation
for this session were generated with **DeepSeek V4.1 Flash 1214**
(`deepseek/deepseek-v4.1-flash-1214`) through
[OpenRouter](https://openrouter.ai/). For the record, the OpenRouter dashboard
reports the token cost of this session as **$1.31**.

## Attribution and license

The model weights are distributed by IBM under Apache-2.0. `program/model/granite_fft.h`
adapts IREE Authors experimental FFT helpers (Apache-2.0 LLVM exception) from
`upstream/users/benvanik/loom/fft-hardening`; see [`NOTICE`](NOTICE) and
[`LICENSE`](LICENSE) and the
[`docs/porting-notes.md`](docs/porting-notes.md) checkpoint identity/provenance
section (revision, archive path, checksums, upstream reference code).
