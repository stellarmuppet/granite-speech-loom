# Granite Speech 5.0 470M TurboCTC porting notes

Status: **scaffold** (2026-12-25). Checkpoint identity is recorded below at
tee-up; the numerical contract, architecture notes, validation record, and
remaining limits are to be filled in by the porting agent per
`sources/media-hub/docs/goals/granite-speech-470m-port.md` and
`sources/media-hub/docs/guides/model-implementation-guide.md`.

## Checkpoint identity

- `ibm-granite/granite-speech-5.0-470m-turboctc` (Apache-2.0, ungated)
- revision `b8e0718e5b6d70b2e079add8a07c7689c95b89f1` (2026-10-21 release,
  7 languages: English, French, German, Spanish, Portuguese, Italian,
  Japanese)
- files (HF tree at that revision): `.gitattributes` (1,936 B), `README.md`
  (12,783 B), `assets/` (4 PNGs), `config.json` (921 B), `generation_config.json`
  (153 B), `model.safetensors` (946,311,576 B; sha256
  `5b569c3744c42a9172ac976881539926b66176d03fbaaa3c51b5d2960067f6fc`),
  `model.sig` (8,365 B), `processor_config.json` (430 B), `tokenizer.json`
  (1,699,784 B), `tokenizer_config.json` (223 B)
- `config.json`: `architectures: ["GraniteSpeech5ForCTC"]`,
  `model_type: "granite_speech5_ctc"`, `dtype: "bfloat16"`,
  `vocab_size: 16384`, `tie_word_embeddings: true`; encoder config: 16 layers,
  hidden 1024, 8 attention heads, FFN 4096, block `context_size: 128`,
  conv kernel 7 / expansion 2, subsample layers `[0, 1]`, 80 mel bins.
- `processor_config.json`: `GraniteSpeech5FeatureExtractor`, 16 kHz,
  `feature_size: 320`, `num_mel_bins: 80`, `n_fft: 512`, `win_length: 400`,
  `hop_length: 160`, `delta_win_length: 3`, `logmel_floor_db: 8.0`.
- Publisher card notes: non-autoregressive CTC with greedy decoding, native
  punctuation/capitalization, `<|nospeech|>` control token on
  silence/non-speech, ~470M parameters.
- Local cache snapshot prefetched 2026-12-25 under HF cache
  `models--ibm-granite--granite-speech-5.0-470m-turboctc` (sha256 of
  `model.safetensors` verified against the HF LFS oid). Archive read-only copy,
  manifest/checksums, and `docs/setup.md` provenance are to be completed by
  the porting agent.
- Reference code to inspect: `transformers` Granite Speech 5.0 /
  `GraniteSpeech5ForCTC` implementation (`transformers>=5.16`), plus the
  publisher's model card/technical notes.

## Numerical contract

To be written by the porting agent before kernels: log-mel front end and
deltas, masking/padding, conformer encoder geometry (subsampling, block
attention, conv module, self-conditioning), CTC head/greedy collapse,
`<|nospeech|>` handling, tokenizer, max audio length, dtype/precision, and
streaming/continuation semantics.

## Package architecture

Planned: `model.json` speech/recognition card (origins, programs, variants,
presets, tokenizer), `program/model/` kernels + commands,
`program/service/recognition/` ABI 1 prepare/control, `test/` unit runner +
`smoke_asr.py`/`asr_boundary.py`/`bench_asr.py`, `tools/` checkpoint
verification. None of these are implemented yet.

## Validation record

To be added with dated evidence: compile reports (gfx11 + x86:avx2, 0
warnings/errors), unit + access sanitizer, isolated kernel benchmarks,
full-model `loom-serve` smoke/boundary on both targets, `loom-fetch` flow,
WER on local fixtures vs Qwen3-ASR/Moonshine, TTFS p50/p95 on W7900, CPU RTF,
peak memory, warmup.

## Remaining limits

To be filled (initial known constraints: 7 languages only, no word
timestamps/activity output, CTC non-autoregressive whole-utterance encode,
`x86:scalar` compiler gap if still present).
