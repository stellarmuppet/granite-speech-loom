# Granite Speech 5.0 470M TurboCTC porting notes

Status: **implementation + validation in progress** (2026-12-25). The
numerical contract below was pinned against the pinned checkpoint and the
upstream `transformers` `granite_speech5` implementation before kernels were
written.

## Checkpoint identity

- `ibm-granite/granite-speech-5.0-470m-turboctc` (Apache-2.0, ungated),
  revision `b8e0718e5b6d70b2e079add8a07c7689c95b89f1` (2026-10-21 multilingual
  release; 7 languages: English, French, German, Spanish, Portuguese, Italian,
  Japanese; **not** the earlier English-only `947f59a` release and not an NC
  variant).
- Architecture: `GraniteSpeech5ForCTC` (`model_type: granite_speech5_ctc`),
  checkpoint dtype `bfloat16`, `vocab_size: 16384`,
  `tie_word_embeddings: true` (`ctc_head.weight/bias` tied to
  `encoder.out.weight/bias`; the checkpoint stores only `encoder.out.*`).
- Encoder config (`GraniteSpeech5EncoderConfig`): 16 layers, hidden 1024,
  8 attention heads (head dim 128, 8 KV heads), FFN 4096, SiLU,
  `context_size: 128`, `max_position_embeddings: 512`,
  `conv_kernel_size: 7`, `conv_expansion_factor: 2` (inner dim 2048),
  `subsample_layers: [0, 1]`, 80 mel bins, `attention_bias: true`.
- Feature extractor config (`GraniteSpeech5FeatureExtractor`): 16 kHz mono,
  `n_fft: 512`, `win_length: 400`, `hop_length: 160`, `num_mel_bins: 80`,
  `delta_win_length: 3`, `logmel_floor_db: 8.0`, feature size 320 (80 log-mel
  + 80 deltas, two consecutive mel frames stacked).
- Files (HF tree at that revision, 14 files, 949,344,542 bytes):
  `.gitattributes` (1,936 B), `README.md` (12,783 B), `assets/` (5 PNGs),
  `config.json` (921 B), `generation_config.json` (153 B),
  `model.safetensors` (946,311,576 B; sha256
  `5b569c3744c42a9172ac976881539926b66176d03fbaaa3c51b5d2960067f6fc`),
  `model.sig` (8,365 B), `processor_config.json` (430 B),
  `tokenizer.json` (1,699,784 B; sha256
  `a1c3ca763ce0690faf0df3456365358547acfdf766122c9e4a69be8e8708042e`),
  `tokenizer_config.json` (223 B).
- Checkpoint tensors: 550 entries (16 layers × 34 tensors + top-level
  `encoder.input_linear`, `encoder.out`, `encoder.out_mid`; 16
  `conv.norm.num_batches_tracked` I64 metadata counters are unused). 946,249,856
  bytes of tensor payload; all modeled weights BF16 except the per-layer
  BatchNorm statistics/affine parameters (`conv.norm.{weight,bias,running_mean,running_var}`)
  which are F32 in the checkpoint. Weight bank size ~902 MiB BF16.
- Archive: read-only publisher-original copy at
  `/archive/checkpoints/huggingface/ibm-granite/granite-speech-5.0-470m-turboctc/b8e0718e5b6d70b2e079add8a07c7689c95b89f1/`
  (14 files, no write bits; manifest record
  `huggingface/ibm-granite/granite-speech-5.0-470m-turboctc@b8e0718e5b6d70b2e079add8a07c7689c95b89f1`,
  checksums `ibm-granite__granite-speech-5.0-470m-turboctc__b8e0718e.sha256`).
  Verified local NVMe copy for serving:
  `checkpoints/huggingface/ibm-granite/granite-speech-5.0-470m-turboctc/b8e0718e5b6d70b2e079add8a07c7689c95b89f1/`
  (workspace git-ignored).
- Reference code inspected: `transformers` 5.16.1 (the
  `transformers_version` in `config.json`) and 5.27.1
  `models/granite_speech5/{configuration,feature_extraction,modeling,processing}_granite_speech5.py`
  and `models/parakeet/tokenization_parakeet.py`. The only modeling-code
  difference between 5.16.1 and 5.27.1 relevant to inference is
  `BatchNorm1d(inner_dim, dtype=torch.float32)` in `GraniteSpeech5EncoderConvolutionModule`;
  5.16.1 already keeps `conv.norm` F32 through
  `_keep_in_fp32_modules_strict = ["conv.norm"]`. Feature extractor code is
  identical. Reference oracle ran with `transformers` 5.27.1 + PyTorch
  2.16.0 CPU on the pinned snapshot (and a pure-PyTorch `torchaudio.clone`
  replica of `torchaudio.transforms.MelSpectrogram`/`compute_deltas` because
  the installed torchaudio binary was ABI-incompatible with torch 2.16;
  the replica matches torchaudio's Python implementation exactly and the
  feature prototype matched `GraniteSpeech5FeatureExtractor` bit-for-bit).

## Numerical contract

### Audio front end (log-mel + deltas, 320-dim stacked)

- Input: mono normalized F32 PCM at 16 kHz in `[-1, 1]`; continuing through
  the recognition service. No dither.
- Effective length: `L_eff = max(N, 1120)` samples (70 ms minimum so the two
  stride-2 subsampling layers have at least 4 stacked frames; reference
  `GraniteSpeech5FeatureExtractor` fails for `N < 1120`, and the service
  treats shorter/empty inputs as zero-padded 70 ms; a blank/`<|nospeech|>`
  result decodes to an empty transcript).
- Mel frame geometry: `mel_frames = L_eff // 160`;
  `padded_mel_frames = 2 * ceil(mel_frames / 2)` (right-pad to even);
  `samples_needed = (padded_mel_frames - 1) * 160 + 1`;
  waveform is zero-padded on the right to `W = max(L_eff, samples_needed)`.
  Stacked encoder input frames: `T = padded_mel_frames / 2 = ceil(mel_frames/2)`.
  The feature extractor's attention mask has length `T` and is **all ones**
  for a single clip (a partial final stacked frame includes one padded mel
  frame and is marked valid); the encoder therefore never masks valid frames.
- STFT: `torch.stft(audio, n_fft=512, hop_length=160, win_length=400,
  window=hann_window(400), center=True, pad_mode="reflect",
  onesided=True, normalized=False)`. Periodic Hann window of length 400
  (`0.5 - 0.5 cos(2*pi*n/400)`) zero-padded to 512 centered (56 zeros on each
  side). Center reflect-padding of 256 samples on both sides of the
  `W`-sample zero-padded waveform; frame `t` reads padded samples at original
  coordinates `j = t*160 + n - 256`, reflected as `-j` on the left and
  `2*W - 2 - j` on the right. Power spectrum `|STFT|^2` for bins `0..256`.
  Only frames `0..padded_mel_frames-1` are kept (the padded tail frame is
  computed from real overlapping samples/padding, not forced to zero).
- Mel filter bank: `torchaudio.functional.melscale_fbanks` with **HTK**
  mel scale (2595*log10(1+f/700)), `f_min=0`, `f_max=8000`,
  `n_freqs=257`, `n_mels=80`, `norm=None` (no Slaney area normalization).
- Log-mel: `log10(clamp(mel, min=1e-10))`; global maximum over all
  `padded_mel_frames` frames and bins; floor `max(x, max_log - 8.0)`;
  normalize `x / 4.0 + 1.0` (equivalently `(x + 4)/4`). All F32.
- Deltas: `torchaudio.functional.compute_deltas(logmel, win_length=3,
  mode="replicate")` per mel bin along time over the `padded_mel_frames`
  frames: `d[t] = (x[t+1] - x[t-1]) / 2` with replicate padding at both ends.
- Feature layout per stacked frame `t` (320 values):
  `[logmel[2t, 0..79], delta[2t, 0..79], logmel[2t+1, 0..79], delta[2t+1, 0..79]]`.
  Features are computed in F32 and rounded to BF16 at the encoder input
  boundary (`input_features.to(weight.dtype)`).
- Max length in v0 preset: 30 s = 480,000 samples -> `mel_frames=3000`,
  `T=1500`, `T0=750`, `T1=375` encoder frames. Longer uploads are rejected
  by the service frame limit (HTTP 400); input credit is bounded by
  `input_samples=480000`.

### Audio encoder (16-layer conformer with block self-attention)

- `input_linear`: Linear 320 -> 1024 with bias (BF16 weights, F32 accumulation,
  BF16 output). Applied to every stacked frame (length `T`).
- `T0 = T // 2` (layer-0 output), `T1 = T0 // 2` (layer-1 output and all
  later layers). Layer indices 0 and 1 are subsampling blocks; layers 2..15
  are regular blocks. All layers operate at length `T1` after layer 1.
- Pre-norm conformer block (all LayerNorms: weight+bias, `eps=1e-5`, F32
  mean/variance over the 1024 features, BF16 output; all Linears BF16
  weights/activations, F32 accumulation, bias added in F32, BF16 output):
  1. `x = x + 0.5 * feed_forward1(norm_feed_forward1(x))`
     (`feed_forward1`: linear1 1024->4096 + bias, SiLU on BF16 linear output,
     linear2 4096->1024 + bias; residual scale 0.5 applied in BF16:
     `bf16(aux + 0.5*bf16(ff1))`).
  2. `x = x + self_attn(norm_self_att(x))` (`o_proj` 1024->1024 with bias;
     fused residual add BF16).
  3. conv module on `norm_conv(x)`:
     - `pointwise_lin1`: Linear 1024 -> 4096 + bias.
     - `glu(dim=-1)`: `a * sigmoid(b)` splitting 4096 into two 1024? No:
       halves of 4096 -> 2048: `a = first 2048`, `b = second 2048`,
       `out = a * sigmoid(b)` (BF16 inputs from linear, F32 sigmoid, BF16
       output).
     - attention mask zeroing (all ones for single-clip service; applied for
       contract parity).
     - `depthwise_conv`: Conv1d(2048 -> 2048, kernel 7, padding 3, groups
       2048, bias=False), stride 1 on regular blocks and **stride 2** on
       layers 0 and 1. BF16 convolution output rounded BF16.
     - `norm`: BatchNorm1d eval affine in F32 over the 2048 channels using
       checkpoint `running_mean`, `running_var`, `weight`, `bias`,
       `eps=1e-5`: `bf16((bf16(x) - mean) / sqrt(var + 1e-5) * weight + bias)`.
     - SiLU on the BF16 BN output, rounded BF16.
     - `pointwise_lin2`: Linear 2048 -> 1024 + bias.
  4. Regular block: `x = x + conv_output` (BF16 residual add).
     Subsampling block (layers 0 and 1): `pooled = mean` of consecutive
     `(2i, 2i+1)` frames of the post-attention `x` (`floor(T_in/2)` frames;
     a trailing odd frame is dropped); `x = pooled + conv_output[:len(pooled)]`
     (conv stride-2 output length is `ceil(T_in/2)`; the last frame is unused).
     Thus layer 0 maps `T -> T0` and layer 1 maps `T0 -> T1`.
  5. `x = x + 0.5 * feed_forward2(norm_feed_forward2(x))` (same as step 1).
  6. `x = norm_out(x)`.
- Self-attention (block-wise, bidirectional, Shaw relative positions):
  - `q_proj/k_proj/v_proj`: Linear 1024 -> 1024, **no bias**.
  - 8 heads, head dim 128, `scaling = 1/sqrt(128)`.
  - Sequence is logically right-padded to a multiple of `context_size=128`;
    every block of up to 128 consecutive tokens attends only within itself
    (padded positions are zero and masked out, so valid outputs are
    identical to computing only valid tokens within each block window).
  - Relative position embedding: per-layer `rel_pos_emb.weight` [1025, 128]
    BF16 (shared across heads, indexed by `512 + clamp(i_local - j_local,
    -128, 128)` where `i_local,j_local` are positions within the 128 block;
    the clamp is inactive for valid indices).
  - Logits: `q_i·k_j * scaling + (q_i·rel_emb[512+i_local-j_local]) * scaling`
    where `q_i·rel_emb = sum_d q_i[d] * rel_emb[idx,d]`. Softmax over the
    block keys in F32, cast to BF16, then value accumulation in F32 with
    BF16 values (reference matmul BF16 -> F32 accumulate -> BF16 output).
  - `o_proj`: Linear 1024 -> 1024 **with bias**, fused residual add.
- Self-conditioned CTC injection after layer index 7 (after 8 of 16 layers,
  before layer 8): `mid_logits = encoder.out(hidden)` (Linear 1024 -> 16384
  + bias, BF16); `probs = softmax(mid_logits, dim=-1)` in F32 rounded BF16;
  `mid_injection = encoder.out_mid(probs)` (Linear 16384 -> 1024 + bias);
  `hidden = bf16(hidden + mid_injection)`.
- Final CTC logits: `encoder.out(hidden)` (same tied weights as
  `ctc_head`) [T1, 16384] BF16. `generate` takes `argmax(dim=-1)` per frame
  (ties resolved to lowest token id), masks padded output frames (none for a
  single valid clip), and returns frame token ids.

### CTC collapse, tokenizer, control tokens

- Greedy CTC collapse follows `ParakeetTokenizer._decode`: group consecutive
  identical frame tokens (`itertools.groupby`, keeping the first of each
  run), then remove the blank token (`pad_token_id = 0`). Identical tokens
  separated by a blank (`a,0,a`) remain two emissions.
- Token decoding uses the checkpoint's `tokenizer.json` (`huggingface-json`),
  with `skip_special_tokens=True`: added special tokens are ids `0..254`
  (including `<unk>` 0, `<|nospeech|>` 1, `<pad>` 2, `<|endoftext|>` 3,
  language/emotion/speaker tokens); `vocab_size=16384` BPE (20,731 merges,
  `ignore_merges: true`). Decoder chain: `Replace("▁", " ")`, `ByteFallback`,
  `Fuse`, `Strip(" ", start=1, stop=0)`.
- `<|nospeech|>` (token 1) is a control token: on silence/non-speech the
  model may emit `<|nospeech|>`; with special tokens skipped this decodes to
  an empty transcript. The recognition service treats `<|nospeech|>` as no
  speech (empty finalized transcript). Other special tokens are omitted by
  skip-special decoding. Trimming: decoded text is emitted as decoded by
  `skip_special_tokens=True` (no extra punctuation/ITN/post-processing);
  control stream emits a finalized transcript event (empty allowed).
- Native punctuation/capitalization are produced by the model directly; no
  external punctuation restoration or inverse text normalization is applied.
- Language/prompt: the model is multilingual (En/Fr/De/Es/Pt/It/Ja) and has
  no language-conditioning or prompt tokens. `prepare_request` accepts an
  empty or supported-language hint (validated name/code; advisory only, the
  model auto-detects/preserves the language of the audio) and rejects
  unsupported language strings and non-empty prompts; `temperature` must be
  0 (greedy CTC); only transcript output is supported (no activity,
  timestamps, diarization, or word alignment).

### Precision and state

- Native checkpoint precision: BF16 weights/activations (except F32
  BatchNorm statistics and F32 LayerNorm/softmax/accumulations as noted); no
  quantization in v0. Reference kernels and fixtures are kept for
  differential checks.
- v0 service semantics: recognition ABI 1 continuing normalized F32 PCM +
  explicit EOF. The source accepts PCM in bounded snapshots and buffers it
  until EOF, then performs one full-context cold encode + CTC argmax at
  utterance commit. No partial transcripts are emitted (single finalized
  transcript segment revision 1 at completion). The source is written
  against the continuing-input contract (explicit EOF, sample clock, bounded
  work packet) so cached-prefix/streaming experiments can reuse the package
  later, but encoder state is not cached across offers in v0.

## Package architecture

- `model.json`: portable card (schema v1), HF origin for `model.safetensors`
  and `tokenizer.json` at the pinned revision, recognition service version 1
  (`input`: f32/16000/1), variant `bf16`, presets `default` (GPU) and `cpu`
  (task device, fixed backing).
- `program/model/`: portable C++ kernels and command programs:
  - `model.h` / `model_math.h`: geometry, workspace/work-header layouts,
    target helpers, BF16/SiLU/GLU helpers.
  - `granite.cxx`: log-mel front end, input projection, 16 conformer layers
    (LayerNorm, BF16 linear tiles with gfx11 WMMA fast path + portable
    vector/scalar fallback, block relative-position attention, GLU/depthwise
    conv/BatchNorm/SiLU conv module, subsampling pool), self-conditioned CTC
    injection, CTC head softmax/argmax, and command-specific wrappers reading
    the work header (separate sequence-length selectors for `T`, `T0`, `T1`).
  - `commands.cxx`: single `granite_encode` command program: front end ->
    input projection -> 16 unrolled layers -> mid-layer self-conditioning ->
    CTC argmax into the bounded output token packet.
  - `weights.loom`: identity `prepare_weight` policy (canonical checkpoint
    tensors load directly, including F32 BatchNorm tensors).
- `program/service/recognition/`: `prepare.cxx` (one stage, weight policy
  binding, geometry/output/feedback/event limits) and `control.cxx` (ABI 1
  validation, PCM buffering, work header packing, batch plan, completion,
  CTC collapse + tokenizer decode, finalized transcript event).
- `test/`: `loom/` kernel unit checks + fixtures, dual-target runner,
  isolated kernel benchmark runner, stdlib-only `smoke_asr.py`,
  `asr_boundary.py`, `bench_asr.py`.
- `tools/verify_checkpoint.py`: local snapshot file sizes/hashes verifier.

## Validation record

To be added with dated evidence: compile reports (gfx11 + x86:avx2, 0
warnings/errors), unit + access sanitizer, isolated kernel benchmarks,
full-model `loom-serve` smoke/boundary on both targets, `loom-fetch` flow,
WER on local fixtures vs Qwen3-ASR/Moonshine, TTFS p50/p95 on W7900, CPU RTF,
peak memory, warmup.

## Remaining limits

- v0 is full-context cold encode + CTC at utterance commit; no partial
  transcripts, no streaming cache, no activity/timestamps/diarization/word
  alignment.
- 7 supported languages only (Chinese/Korean etc. are not supported; they
  are out of the model's training data).
- No decoder loop / KV cache; no language forcing or prompt conditioning.
- Max recording length 30 s (480,000 samples) in the initial preset; longer
  uploads are rejected.
- `x86:scalar` compiler gap (LOWERING/034) is being checked; `x86:avx2` is
  the validated CPU target.
