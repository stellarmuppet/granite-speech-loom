# Granite Speech 5.0 470M TurboCTC in Loom

Scaffold for a source-defined [Loom](https://github.com/ROCm/hrx-system/tree/main/loom)
model package for
[Granite Speech 5.0 470M TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc),
the fast/small non-autoregressive CTC companion port in media-hub's ASR ladder
(D12, `sw-gra.6`).

Implementation is in progress by the porting agent; this first commit is
license, provenance, and README scaffolding only.

## Model

- **Checkpoint:** `ibm-granite/granite-speech-5.0-470m-turboctc` (Apache-2.0),
  pinned revision `b8e0718e5b6d70b2e079add8a07c7689c95b89f1`
  (2026-10-21 multilingual release, 7 languages: English, French, German,
  Spanish, Portuguese, Italian, Japanese).
- **Architecture (to be pinned in `docs/porting-notes.md`):** 470M-parameter
  conformer acoustic encoder with block self-attention + CTC head, no
  autoregressive decoder or KV cache; 16,384-token BPE vocabulary; greedy CTC
  collapse; native punctuation/capitalization; `<|nospeech|>` control token.
- **Weights:** `model.safetensors` (946,311,576 bytes, sha256
  `5b569c3744c42a9172ac976881539926b66176d03fbaaa3c51b5d2960067f6fc`) and
  tokenizer files are **not** committed here; the card will reference the
  pinned Hugging Face origins and `loom-fetch`/local checkpoints.
- **Serving target:** Loom recognition service ABI 1
  (`POST /v1/audio/transcriptions`, continuing normalized F32 PCM + EOF;
  finite HTTP upload is the observed path), dual target:
  `amdgpu://1` (`amdgpu:gfx11-generic`, W7900) and `--device=task`
  (`x86:avx2`) on x86-64 CPU.

Goal prompt and scope:
`sources/media-hub/docs/goals/granite-speech-470m-port.md`
(bead `sw-gra.6`, epic `sw-gra`).

## Layout (planned)

```text
model.json                       portable model card (to be added by port)
program/model/                   model kernels and command programs (C++/Loom)
program/service/recognition/     recognition ABI 1 prepare/control programs
motif/                           shared target-neutral helpers (if needed)
docs/porting-notes.md            checkpoint identity, numerical contract, validation
test/                            kernel unit checks and live-server checks
tools/                           checkpoint/tokenizer verification helpers
```

## Requirements

- Loom toolchain from `stellarmuppet/hrx-system` `main` @ `ad1e21cf40`
  (C++ frontend facades, upstream draft PR #4256 / issue #4255); on the dev
  host the tip tools are in `/home/stella/workspace/venvs/hrx-serve/bin`.
- Verified checkpoint copy of `ibm-granite/granite-speech-5.0-470m-turboctc`
  at the pinned revision (HF cache prefetched 2026-12-25; archive/provenance
  to be completed per the workspace policy; never commit weights).
- Loom-supported compute device: AMD Radeon PRO W7900 (`amdgpu://1` on the
  dev host, target `amdgpu:gfx11-generic`) or x86-64 CPU (`--device=task`,
  target `x86:avx2`).

## Status

Scaffold commit only. Numerical contract, `model.json`, kernels, tests,
validation record (WER, TTFS p50/p95 on W7900, CPU RTF), and handoff are the
porting agent's deliverables; see `docs/porting-notes.md` for the starting
checkpoint identity and the goal prompt above.

## Attribution and license

The model weights are distributed by IBM under Apache-2.0. See
[`NOTICE`](NOTICE) and [`LICENSE`](LICENSE).
