# Granite Speech 5.0 470M TurboCTC porting notes

Status: **validated** (2026-12-25). The numerical contract below was pinned
against the pinned checkpoint and the upstream `transformers`
`granite_speech5` implementation before kernels were written.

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
     - `glu(dim=-1)`: splits the last dimension 4096 into two equal halves
       of 2048 (`a = first 2048`, `b = second 2048`) and computes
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
- Cold service semantics (`default`/`cpu` presets): recognition ABI 1
  continuing normalized F32 PCM + explicit EOF. The source accepts PCM in
  bounded snapshots and buffers it until EOF, then performs one full-context
  cold encode + CTC argmax at utterance commit. No partial transcripts are
  emitted (single finalized transcript segment revision 1 at completion). This
  path is unchanged by the half-streaming mode.

### Half-streaming mode (2026-12-27, `sw-aw7.5`)

- Enabled by the source-owned preparation option `half_streaming: true`
  (`streaming` and `streaming_cpu` presets; `default`/`cpu` pass `{}`). Cold
  preparation declares two stages: stage 0 `granite_encode` (weighted front end
  + 16-layer conformer + self-conditioned CTC + tied head argmax, unchanged)
  and stage 1 `granite_finalize` (tiny marker kernel bound to
  `encoder.out.bias`, writes token count 0; used only to drain EOF when the
  tail adds no CTC frame). Pre-packing registration compiled 2 commands / 44
  serving kernels; with load-time BF16 packing enabled (`weights.loom`),
  registration compiles 9 commands (2 serving + 7 `granite_pack_*`) and 65
  distinct kernel definitions (51 command-launched: 44 serving + 7 packing,
  plus 14 standalone/oracle).
- Geometry: encoder block attention context is 128 output tokens; after 8x
  downsampling one token spans 1280 samples (8 mel frames x 160 samples), so
  one attention block is 128 tokens = 1024 mel frames = 163,840 samples
  (10.24 s). Streaming preset sets the host input snapshot window/credit to
  `input_frames = kStreamBlockSamples = 163840` (0.64 MiB PCM ring) while
  `frame_limit` stays 480,000 (30 s). Host snapshots are block-aligned
  (`position % 163840 == 0`); full windows are encoded and acknowledged as
  `consumed=163840`, `complete=0`, no event.
- Source-owned state: request state is resized to 64 header words + 375 cached
  CTC frame ids (i32 each; blank 0 included) = 1,756 B. Header keeps existing
  cold fields plus mode, finalize stage index, tokens written, pending
  stage/final flags. `complete` copies each block's greedy frame ids from
  feedback into the request-owned array; at EOF it concatenates all cached
  ids in stream order and runs one greedy CTC collapse + tokenizer decode
  (`build_event_tokens`) into a single finalized transcript event revision 1
  covering `[0, total_samples)`. Every block also validates vocabulary range,
  frame capacity and tail frame-count accounting (`guard`).
- Frame accounting: splitting at 163,840-sample boundaries is additive for the
  cold frame-count formula: for N = 128*1280*k + R, `T1(N) = 128k + T1(R)` for
  R >= 1120, and R < 1120 contributes 0 frames once k > 0 (or 1 frame from the
  70 ms zero-padded minimum when k = 0). At EOF `prepare_work` computes the
  cold total `T1` for `position + frames`, subtracts `tokens_written`:
  - `remaining == 0` (exact block multiple, or sub-70 ms tail after a block):
    offer stage 1 `granite_finalize` with header-only work; `complete` emits
    the finalized transcript and consumes the offered tail frames (possibly 0).
  - `remaining > 0`: encode the tail snapshot as an independent chunk with
    `eff=max(frames,1120)`; asserted natural `T1 == remaining`; `complete`
    appends its frame ids and emits the final event (consuming all offered
    frames).
- Architecture limits: the encoder is block-wise bidirectional attention
  (128 tokens) with depthwise conv kernel 7 across layers (cross-layer conv
  coupling crosses block boundaries), and log-mel global maximum normalization
  spans the clip. Exact incremental recomputation inside a partial attention
  block or across block halos is therefore impossible without future audio.
  For clips <= 10.24 s (single block), streaming mode buffers to EOF and runs
  the identical single full-context encode as cold, yielding bit-identical
  transcripts. For > 10.24 s, complete blocks are encoded independently with
  zero-padded conv edges and per-block normalization. Measured with the HF
  reference: block size 128 tokens preserves fixture WER; 64/32/16-token
  blocks degrade transcripts severely (extra boundary words), so only
  128-token blocks are offered. Fixture outputs differ from cold only in
  near-tie filler/punctuation on > 10.24 s audio (e.g. `mhm Oh,` vs `Oh,`);
  WER is unchanged on the four-case set.
- Latency model: finalize at commit processes only the trailing partial block
  (<= 10.24 s), so theoretical commit-final compute fraction is `(-N mod
  10.24 s)/N`: 20 s -> 9.76 s tail (~2.05x less encode), 15.05 s -> 4.81 s
  tail (~3.1x), 30 s -> 9.52 s tail (~3.15x); actual measured ratios are in
  the validation record below. No partial captions are emitted.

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
  - `commands.cxx`: `granite_encode` command program (front end -> input
    projection -> 16 unrolled layers -> mid-layer self-conditioning -> CTC
    argmax into bounded output packet) and `granite_finalize` marker command
    program for the streaming EOF-drain stage.
  - `weights.loom`: load-time `[N/16, K/16, 16, 16]` BF16 weight-packing
    `prepare_weight` policy (reorders 2D conformer linear and tied CTC weights
    once at load with 64-byte alignment; biases, norms, relative-position
    embeddings, depthwise conv weights, and F32 BatchNorm tensors pass through
    untouched).
- `program/service/recognition/`: `prepare.cxx` (two stages, option JSON
  parsing via `json.members`, weight policy binding, geometry/output/
  feedback/event limits, mode flag in `model_state`) and `control.cxx` (ABI 1
  validation, cold buffering or half-streaming block scheduling/frame cache,
  work header packing, stage plan, completion, CTC collapse + tokenizer
  decode, finalized transcript event).
- `test/`: `loom/` kernel unit checks + fixtures (including
  `finalize_marker_zero_tokens`), dual-target runner, isolated kernel
  benchmark runner, stdlib-only `smoke_asr.py`, `asr_boundary.py`,
  `bench_asr.py`, and `streaming_asr.py` + `streaming_golden.json`
  (`loom.stream.v1` WebSocket suite/measurement for the streaming presets).
- `tools/verify_checkpoint.py`: local snapshot file sizes/hashes verifier.

## Validation record

### 2026-12-25, model commit bbce007 (+ docs commit), hrx-system @ ad1e21cf40

Environment: AMD Radeon PRO W7900 GPU 1 (`amdgpu://1`,
`amdgpu:gfx11-generic`, 204 W board power cap active, `runpm=0`), AMD Ryzen
Threadripper 3970X (64 threads, x86-64 AVX2), Loom tip-of-tree from
`stellarmuppet/hrx-system` `main` @ `ad1e21cf40`
(`/home/stella/workspace/venvs/hrx-serve/bin`). Checkpoint
`ibm-granite/granite-speech-5.0-470m-turboctc` @
`b8e0718e5b6d70b2e079add8a07c7689c95b89f1` (verified local NVMe copy; archived
read-only at `/archive/checkpoints/huggingface/ibm-granite/granite-speech-5.0-470m-turboctc/b8e0718e5b6d70b2e079add8a07c7689c95b89f1/`).
GPU activities ran under the workspace GPU 1 lock
(`gpu-lock run --owner porting-granite --bead sw-gra.6 --mode
functional|benchmark`), MOTD revision
`cb4be2b369f99ee3b21342f072439c0e8afc5743473de88cd2c9cdb37b0dbe39` read
(current revision was already acknowledged by the workspace lead; no
non-roster agent identity exists for `sw-agent motd ack`). Reference oracle:
`transformers` 5.27.1 + torch 2.16.0 CPU on the pinned snapshot (with a
bit-exact PyTorch replica of torchaudio `MelSpectrogram`/`compute_deltas`
because the installed torchaudio binary was ABI-incompatible with torch
2.16). Offline reference fixtures live under the git-ignored workspace
`scratch/granite_ref/` and `scratch/audio/`.

#### Checkpoint intake / provenance

- `tools/verify_checkpoint.py` verifies 14 files, 949,344,542 bytes,
  `model.safetensors` sha256
  `5b569c3744c42a9172ac976881539926b66176d03fbaaa3c51b5d2960067f6fc`,
  `tokenizer.json` sha256
  `a1c3ca763ce0690faf0df3456365358547acfdf766122c9e4a69be8e8708042e`;
  `hf cache verify --fail-on-missing-files` checked 14 files.
- Publisher-original files staged under `/archive/staging/`, verified,
  promoted read-only (no write bits), checksum file
  `/archive/manifests/checksums/ibm-granite__granite-speech-5.0-470m-turboctc__b8e0718e.sha256`,
  manifest record appended to `/archive/manifests/assets.jsonl`. License
  Apache-2.0 (README metadata; 2026-10-21 multilingual 7-language release,
  not the earlier English-only / NC variants).
- `model.json.lock` generated with `loom-fetch model.json --update-lock
  --all-variants --offline --origin=checkpoint=<local verified dir>` (asset
  scope; 2 files: model.safetensors + tokenizer.json with sizes/sha256).

#### Static / compile

- 57 kernel roots (`granite.cxx`, including direct/bench wrappers) compiled
  for `amdgpu:gfx11-generic` (`amdgpu-hsaco`) and `x86:avx2` with **0 errors
  / 0 warnings** (114 summary compile reports under git-ignored
  `scratch/compile_reports_opt4/`); command program registration compiles 1
  command / 43 kernels with 0 warnings / 0 errors.
- 6 VM control roots (`recognition_prepare_v1`,
  `recognition_prepare_request_v1`, `recognition_prepare_work_v1`,
  `recognition_prepare_batch_v1`, `recognition_generate_v1`,
  `recognition_complete_v1`) compiled for `vm:core` with status OK.
- `x86:scalar` baseline is blocked by the same compiler math policy gap
  `LOWERING/034` (missing target math policy for `x86.scalar.core` when
  legalizing `scalar.subf`/`vector.addf`, e.g. `granite_mel_tables`,
  `granite_layernorm`, `granite_cmd_fbank_power`); `x86:avx2` is the
  validated CPU target. This repeats the human-accepted wave-1 Qwen3-ASR
  exception rather than silently dropping the scalar target.
- Representative gfx11 resources (summary reports): `granite_cmd_ff_lin1_t2`
  72 VGPR / 36 SGPR / 75% occupancy / 1024 B LDS; `granite_cmd_qkv_t2`
  72 VGPR / 75% / 2048 B LDS (NT2/MT2); `granite_cmd_softmax` 11 VGPR /
  12 SGPR / 100%; `granite_cmd_attn_t2` (fused attention) 44 VGPR /
  32 SGPR / 100% / 2048 B LDS; `granite_cmd_fbank_power` (workgroup FFT)
  37 VGPR / 68% / 5380 B LDS; no spills/materialized reloads on inspected
  kernels.
- Model card imports cleanly; `/v1/status` reports `kind: recognition`,
  endpoint `/v1/audio/transcriptions`, `tokenize: true`, registration ready.

#### Kernel unit suite (both targets)

- `test/run_loom_unit.py --loom-bin-dir=... --device=task` and
  `--device=amdgpu://1`: `frontend_test.loom` 2 cases (1.0 s even and
  16160-sample/51-stacked-frame odd log-mel+delta+stacking vs HF
  `GraniteSpeech5FeatureExtractor`, atol/rtol 0.02 on BF16 features) and
  `encoder_kernels_test.loom` 12 cases (LayerNorm small/wide; BF16 linear
  plain/SiLU/residual/scaled-residual on scalar and WMMA tile shapes
  including in-place aux==output tail-overlap regressions, 12-token small-M
  and 32x64 NT2/MT2 cases; block relative-position attention weights/values
  and fused attention; GLU; pooling; depthwise conv + BatchNorm + SiLU
  stride 1 and 2; vocabulary softmax; tie-breaking greedy CTC argmax) pass
  on both targets (14 cases total). Frontend FFT fixtures pass both targets
  and GPU access sanitizer.
- `--sanitizer=access` passes both suites on `amdgpu://1`; the task HAL
  backend rejects sanitizer runtime feature flags `0x3` (recorded backend
  limitation, same as Qwen3-ASR).
- Reference fixture generation matched `GraniteSpeech5FeatureExtractor`
  bit-for-bit in the pure-PyTorch prototype; kernel fixtures are committed
  under `test/loom/fixtures/`.

#### GPU validation finding / fix

Initial GPU serving exposed corrupted tail tokens on clips with >32 encoder
frames while CPU transcripts matched the HF reference exactly. Root cause:
the gfx11 WMMA `MTiles=4` linear path clamped tail tile origins backward to
`tokens-16` but published every row `>= tok_base`; overlapping tail tiles
were therefore republished, and for residual epilogues using in-place
`aux == output` (`hidden` residual) tokens in the overlap had the residual
added twice (BF16). Fixed by publishing each 16-token tile against its
intended lower bound `want = tok_base + {0,16,32,48}` so tile windows cover
each token exactly once; added an in-place tail-overlap regression case to
`encoder_kernels_test.loom`. Re-validated on GPU clips 1.0/1.2/1.5/1.7/2.0/
3.0/4.0 s and the full suite: all match the reference.

#### Isolated kernel benchmarks (idle GPU)

`test/run_loom_bench.py --device=amdgpu://1
--target=amdgpu:gfx11-generic --measure=dispatch_complete --batch-size=32
--max-batches=50` (15/15 benchmarks, 15/15 correctness samples passed;
`scratch/bench_kernels.json`; 375-token production shapes):

| Kernel | Workload | p50 µs | p90 µs |
| --- | --- | ---: | ---: |
| `granite_fbank_power` | 3000 frames / 30 s | 28.8 | 30.8 |
| `granite_layernorm` | 375 tokens × 1024 | 4.4 | 5.7 |
| `granite_attn_weights` (oracle) | 375 tokens, 8 heads | 259.2 | 265.0 |
| `granite_attn_values` (oracle) | 375 tokens, 8 heads | 192.0 | 195.8 |
| `granite_attn_fused` | 375 tokens, 8 heads | 71.9 | 73.3 |
| `bench_linear_ff1` | 375 tokens, 1024→4096 SiLU | 147.4 | 149.0 |
| `bench_linear_mid_in` | 375 tokens, 16384→1024 resid | 465.3 | 468.1 |
| `bench_linear_q` | 375 tokens, 1024→1024 | 25.9 | 26.3 |
| `bench_linear_ctc` | 375 tokens, 1024→16384 | 519.4 | 543.3 |
| `bench_linear_ff1_12` | 12 tokens, 1024→4096 SiLU | 14.7 | 14.8 |
| `bench_linear_q_12` | 12 tokens, 1024→1024 | 9.3 | 9.4 |
| `bench_ctc_head_12` | 12 tokens, 1024→16384 | 142.0 | 146.4 |
| `granite_glu` | 375 tokens, 4096→2048 | 8.6 | 8.7 |
| `granite_softmax_vocab` | 375 × 16384 | 257.3 | 257.8 |
| `granite_ctc_argmax` | 375 × 16384 | 143.8 | 144.3 |

#### Full model test server — GPU and CPU

- GPU: `loom-serve --device=amdgpu://1 --pool_backing=elastic
  --memory_bytes=2gib --workers=8 --model=model.json --preset=default
  --listen=127.0.0.1:18095`. Registration cold prepare ~0.62 s; first
  request elastic parameter activation: parameters reserved/committed
  `946,249,728` B (902.4 MiB); pool retained reserved `1,026,088,960` B,
  committed/peak `1,080,467,456` B (~1.01 GiB); workspace committed
  79,826,944 B fresh (84,066,304 B after full suite).
- CPU: `loom-serve --device=task --pool_backing=fixed --workers=8
  --model=model.json --preset=cpu --listen=127.0.0.1:18091`. Registration
  ~0.60 s; fixed backing with 946,249,728 B active parameters + ~80 MiB
  workspace.
- `test/smoke_asr.py` passes on both targets: status/model metadata,
  tokenizer `/detokenize` oracle `[13414,945,986,7376,945,952]` ->
  `Mm-hmm.`, 1 s English transcript exact `Mm-hmm.` (with advisory
  `language=English` hint accepted), text response format, 15 s English
  transcription WER 0.0278 vs ground truth with expected key phrases,
  1 s silence -> empty transcript (`nospeech`/blank collapse), unsupported
  `language=Chinese` -> HTTP 400 with model still ready, non-empty `prompt`
  -> HTTP 400 with model still ready.
- `test/asr_boundary.py` passes on both targets: empty WAV (0 frames) -> 200
  empty, 1 s silence -> 200 empty, maximum 480,000 frames (30 s) -> 200 with
  `input_frames=480000` (exercises full T=1500/T1=375 encoder), 480,001
  frames -> HTTP 400 and model remains ready, client disconnect mid-request
  followed by healthy transcript on next request.
- `loom-fetch` materialization flow: `loom-fetch model.json --preset=default
  --offline --no-lock --origin=checkpoint=<local verified dir>
  --output=scratch/fetched` produced a relocatable card + weights/tokenizer;
  the fetched card passed `test/smoke_asr.py` on both CPU (`--device=task`,
  `--preset=default`) and GPU (`amdgpu://1`, elastically backed). The fetched
  card retains only the selected preset (`default`). Network fetch was not
  exercised; lockfile generation used the offline local origin.

#### Quality and latency (`test/bench_asr.py`, concurrency 1)

GPU W7900 (`--warm-repeats 5` after smoke warmup; fresh-model GPU cold for
`med_8s` separately measured at 106.2 ms wall / 102.3 ms server including
elastic weight activation, then 16.6 ms warm):

| case | audio | cold ms | warm TTFS p50 / p95 ms | RTF p50 | WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| `short_1s` | 1.0 s | 11.0 | 7.9 / 8.2 | 0.008 | 0.0000 |
| `med_8s` | 8.0 s | 13.7 (fresh 106.2) | 14.3 / 14.7 | 0.002 | 0.1000 |
| `asr_en` | 15.05 s | 31.1 | 30.2 / 32.4 | 0.002 | 0.0278 |
| `long_20s` | 20.0 s | 21.0 | 21.9 / 23.1 | 0.001 | 0.0278 |

Weighted WER `0.0430`; all warm p50/p95 far below the 250/500 ms budget.
Optimization `sw-gra.12.2` (small-M gfx11 path) replaced the `<16`-token
scalar fallback with a padded 16-row WMMA tile that still publishes only
`token < tokens`; `short_1s` dropped from 31.7/31.8 ms to 8.0/8.6 ms (3.94×)
and the 12-token isolated kernels dropped FF1 277→14.7 us, Q 50.6→9.3 us,
CTC 1177→142 us. Optimization `sw-gra.12.1` (GEMM tile reuse/occupancy)
probed larger grids, NTiles=2/MTiles=4, and in-loop tail-accumulator skip
(all rejected by measurement) and kept compile-time NTiles=2/MTiles=2 for
rows=1024 shapes (same 72 VGPR/75% occupancy, ~20% less logical A+B traffic):
isolated Q 40.7→26.7 us (-34%), mid_in 625.8→463.9 us (-26%), FF1/CTC
unchanged; full serving `long_20s` 28.0/29.0 ms (~5% better in alternating
A/B), med/asr neutral within variance; weighted WER 0.0430 unchanged.
Optimization `sw-gra.12.3` fused block relative-position attention (4 query
tokens/head per workgroup, Q/probabilities in registers + 2 KiB LDS, shared
K/V, BF16x4 loads, portable single-lane fallback on x86; old kernels kept as
oracle): isolated 375 fused 71.9 us vs 450.2 us separate (6.3x); alternating
A/B serving med 16.36→14.50 ms, asr 34.99→31.64 ms, long 29.85→24.29 ms;
weighted WER 0.0430 unchanged (GPU `med_8s` filler near-tie flips between
`hm`/`mhm`; WER unchanged). Optimization `sw-gra.12.4` adapted the benvanik
workgroup 512-point real FFT helpers into `program/model/granite_fft.h` and
replaced the gfx11 direct-DFT `granite_fbank_power` with a 64-thread
workgroup FFT (LDS frame + 576-float padded bank); portable x86 direct-DFT
fallback retained. Isolated 30 s fbank 2,928.9→28.8 us (~101x); final GPU
serving p50/p95 short 7.9/8.2, med 14.3/14.7, asr 30.2/32.4, long 21.9/23.1
ms; frontend fixtures pass both targets + GPU access sanitizer; WER 0.0430
unchanged. Baseline/analysis and attribution details:
`docs/roofline-optimization.md`, NOTICE.

CPU task device (`--warm-repeats 1`; same manifest/references):

| case | audio | cold ms | warm TTFS p50 ms | RTF p50 | WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| `short_1s` | 1.0 s | 180.2 | 177.8 | 0.178 | 0.0000 |
| `med_8s` | 8.0 s | 1436.6 | 1424.5 | 0.178 | 0.1000 |
| `asr_en` | 15.05 s | 2689.2 | 2698.4 | 0.179 | 0.0278 |
| `long_20s` | 20.0 s | 3659.7 | 3639.6 | 0.182 | 0.0278 |

Weighted WER is identical on GPU and CPU (`0.0430`). Transcript differences
against ground truth and between targets are BF16 near-tie filler/punctuation
choices: `short_1s` exact `Mm-hmm.`; `med_8s` GPU `mhm`/`hm` near-tie filler
and CPU `hm ... but in his solo music.` vs ground truth `Hmm. ... but and his
solo music.` (WER 0.10); `asr_en` `Mmhm Oh, ...` (WER 0.0278);
`long_20s` trailing `..` and `but and` (WER 0.0278). All CPU/GPU transcripts
were also checked against the float/BF16 HF reference on the same PCM
(`scratch/granite_ref/`).

Comparison: Qwen3-ASR-1.7B optimized wave-1 on the same host reports
`med_8s` 232.2 ms p50 / 0.0500 WER, `long_20s` 423.6 ms p50 / 0.0278 WER,
CPU RTF 1.902 / 1.722, 4.08 GB weights; Granite is ~16×/19× lower GPU TTFS
(`med_8s`/`long_20s`), ~10× lower CPU RTF, ~4.3× smaller, comparable WER (slightly worse on
`med_8s`, equal on `long_20s`), but lacks Qwen's 52-language coverage /
language ID / Chinese. Moonshine Streaming Tiny was not re-measured (same
caveat as wave-1; cached Moonshine package fails CPU registration on this
toolchain), so no Moonshine latency/WER number is claimed.

#### Caveats

- WER fixture set is four short local English clips (informal sanity check,
  not a corpus evaluation); multilingual quality was not separately scored.
- Client wall time and server `service_ms` agree within ~0.1–0.5% on these
  runs; GPU numbers are 204 W-capped; concurrency 1 only.
- BF16 rounding gives small filler/punctuation variance across targets and
  references; no token/transcript correctness issue observed on fixtures.
- Task HAL backend rejects sanitizer feature flags; CPU sanitizer not run.
- `x86:scalar` baseline blocked by `LOWERING/034` (accepted wave-1 precedent;
  evidence above). `x86:avx2` required.
- Engine A HTTP path only: finite upload cold encode; no streaming partials.

### 2026-12-27, Granite half-streaming implementation @ 22e2a82 (+ docs commit), hrx-system @ ad1e21cf40

Environment: GPU 0 media card (`amdgpu://0`, `amdgpu:gfx11-generic`, W7900,
PCI `0000:23:00.0`, 204 W cap, shared with desktop and existing media POC
`loom-serve` processes; **no `gpu-lock`**, GPU 1/qwen4-loom untouched; MOTD
revision `a23197d0ac6b18d289e8b0e964e8da929bb53af1c9f67bbdeddf9119c4e599ac`
read, already acknowledged by lead) and AMD Ryzen Threadripper 3970X CPU
(`--device=task`, `x86:avx2`, shared with other agents during timing).
Tools: `/home/stella/workspace/venvs/hrx-serve/bin` (loom-serve / unit / bench),
`loom-serve-voice` reference WS host (`bazel-bin/src/loom-serve-voice`) loaded
with a git-ignored `.tmp/stream_card` whose programs are `loom-import-cxx`
outputs of the committed `.cxx` sources plus `weights.loom`/checkpoint/
tokenizer symlinks (the existing host binary lacks the C++ importer).

- Targets/compile: `loom-serve` registration compiled 2 commands / 44 kernels
  (pre-packing 2026-12-27 baseline; current branch with `weights.loom` packing
  compiles 9 commands / 65 distinct kernel definitions: 51 command-launched +
  14 standalone/oracle)
  with **0 warnings / 0 errors** on both `amdgpu:gfx11-generic` (GPU 0) and
  `x86:avx2` (task), `preparation_duration_ns` ~0.88 s CPU / ~0.60-0.9 s GPU.
  `vm:core` control programs imported cleanly via `loom-import-cxx` (same two
  entry roots). New kernel `granite_cmd_finalize_marker` covered by
  `finalize_marker_zero_tokens`.
- Kernel unit suite: `frontend_test.loom` 2 cases + `encoder_kernels_test.loom`
  15 cases pass on `--device=task` (`x86:avx2`) and `--device=amdgpu://0`
  (`amdgpu:gfx11-generic`); `--sanitizer=access` passes both suites on
  `amdgpu://0` (task HAL still rejects sanitizer flags `0x3`). New
  `finalize_marker_zero_tokens` checks output word 0 = 0 tokens and diagnostic
  word = 1 from the bound weight.
- Cold path unchanged: `smoke_asr.py` and `asr_boundary.py` pass on GPU 0
  `--preset=default` and CPU `--preset=cpu` (empty/1 s silence/480000 frames/
  480001 HTTP 400/health/disconnect). GPU 0 cold `bench_asr.py --warm-repeats 5`
  (204 W cap, shared GPU): short cold 11.26 / warm p50 8.24 p95 8.49 ms
  (RTF 0.0082, WER 0), med 13.76 / 13.87 / 14.28 ms (0.0017, 0.1000), asr_en
  29.11 / 28.78 / 28.91 ms (0.0019, 0.0278), long_20s 24.07 / 23.88 / 24.49 ms
  (0.0012, 0.0278). CPU cold `--warm-repeats 1`: short 172.2 ms (0.172,
  0.0000), med 1407.4 ms (0.176, 0.1000), asr_en 2630.1 ms (0.175, 0.0278),
  long_20s 3520.8 ms (0.176, 0.0278) — matches prior validation record.
  Streaming presets also pass `smoke_asr.py` and `asr_boundary.py` on GPU 0
  (`--preset=streaming`) and CPU (`--preset=streaming_cpu`).
- Half-streaming conformance/golden suite (`test/streaming_asr.py --suite`
  against `loom-serve-voice` WS on GPU 0 `streaming` and CPU `streaming_cpu`;
  all checks pass both targets):
  - fixtures `short_1s` (chunks 160/320/8000; exact `Mm-hmm.`), `med_8s`
    (chunks 160/317/1600; WER 0.1000, single-block identical to cold),
    `asr_en` 15.05 s (chunks 160/317/1600; WER 0.0278), `long_20s` (chunks
    160/317/1600; WER 0.0278): chunk-boundary invariant and final event
    `final=true`, revision 1, segment 0, `begin=0`, `end=total frames`;
  - partial windows: 100-frame and 960-frame silence -> empty transcript with
    exact end frames; exact 163,840-frame block EOF (block encoded while
    streaming, 0-frame EOF drained by finalize stage); 164,340-frame
    (block + 500 < 70 ms tail) finalize stage consumes tail, same transcript;
    164,960-frame (block + 1120-frame minimum tail) adds 1 frame, same
    transcript; all complete;
  - guards: malformed JSON and unknown model rejected with `invalid_message` /
    `model_not_found` before native admission, next stream succeeds; HTTP
    480,001-frame rejection and disconnect health covered by `asr_boundary.py`
    on streaming presets;
  - reset/no cross-stream leakage: sequential `short -> med -> asr -> short2`
    with different chunk sizes on the single resident row all match their
    golden outputs; empty-stream EOF -> empty; cancel mid-stream -> `cancelled`.
  - `loom-serve-voice` host caveat observed: cancel/error after native
    admission leaves the single resident slot busy in that reference binary
    (no idle session advances the service); valid completed streams reuse it
    normally, and `loom-serve` cancel/disconnect boundary passes.
- Half-streaming commit-finalize measurements (WebSocket host,
  `test/streaming_asr.py --measure --chunk-frames 320`, PCM16):
  - GPU 0 W7900 (204 W cap, shared GPU; 5 warm unpaced runs, block encode =
    last block frame sent -> credit return; commit-final = `input.eof` sent ->
    final transcript/completed): `long_20s` block encode 15.8-19.0 ms (median
    ~17.9), commit-final 16.5-19.2 ms (median ~17.1) vs cold 37.1-40.6 ms
    (~38.7) => ~2.2x faster final; `asr_en` block 16.4-18.1 ms (~17.1),
    commit-final 11.4-14.0 ms (~11.6) vs cold 27.4-29.4 ms (~27.9) => ~2.4x;
    `med_8s` single block same path as cold (~15 ms cold, WER same). Realtime
    20 ms-paced 20 s stream: block encode 18.3 ms after the 10.24 s boundary
    (hidden behind speech), commit-final 20.6 ms after EOF, wall 20,001 ms.
  - CPU Threadripper 3970X (shared; unpaced runs): `long_20s` block encode
    ~1.80 s; commit-final 1.72 s vs cold 4.40-4.54 s (~2.6x); `asr_en`
    commit-final 0.83-0.98 s vs cold 3.35-3.38 s (~3.5x); `med_8s` single
    block commit-final ~1.39-1.40 s (same as cold HTTP warm ~1.41 s; one cold
    WS run under load measured 1.84-1.89 s); realtime-paced 20 s stream: block
    encode 1.80 s hidden after 10.24 s boundary, commit-final 1.73 s after EOF,
    wall 21.7 s. Unpaced compute RTF remains ~0.175-0.18 CPU / ~0.001-0.008 GPU.
  - Memory/status (GPU 0 elastic 2 GiB pool, streaming preset after suite):
    parameters reserved/committed `946,249,728` B (902.4 MiB); pool reserved
    `1,026,912,256`-`1,030,328,320` B, committed/peak `1,080,467,456` B
    (~1.01 GiB); workspace committed 80.65 MiB fresh to 84.07 MiB full suite;
    streaming input ring 163,840 frames (0.64 MiB) + ~1.5 KiB request frame
    cache vs cold 480,000 frames (1.92 MiB). Same weights/workspace otherwise.
  - Caveats: GPU 0 shared with desktop and other media POC `loom-serve`
    processes; CPU shared with other agents during timing (cold WS numbers
    varied 3.4-4.5 s for 20 s across runs); client WebSocket frame send overhead
    (~100 ms for 1000 chunks) appears in unserialized wall totals but not in
    EOF-to-final; concurrency 1 (one resident row); WER set is four local
    English clips.

## Remaining limits and follow-ups

- Cold presets remain full-context encode + CTC at commit. Streaming presets
  implement block-cached half-streaming (128-token attention blocks, 163,840
  samples / 10.24 s): clips <= 10.24 s are single-block identical to cold;
  longer clips encode complete blocks while audio arrives and only the
  trailing partial block at EOF. This is an architectural limit of the
  non-causal block attention + cross-layer conv coupling; no exact incremental
  prefix inside a block exists, and smaller blocks degrade quality. Blockwise
  independence causes near-tie filler/punctuation differences on >10.24 s audio
  (WER unchanged on fixtures). No partial transcripts, no activity/timestamps/
  diarization/word alignment. Current `loom-serve-voice` reference host retains
  its single resident row after cancel/post-admission error until a service
  advance; valid stream completions reuse it normally.
- 7 supported languages only (En/Fr/De/Es/Pt/It/Ja; no Chinese/Korean etc.).
- No decoder loop / KV cache; no language forcing or prompt conditioning.
- Max recording length 30 s (480,000 samples); inputs <70 ms are zero-padded
  to 70 ms (reference feature extractor fails below 1120 samples).
- `x86:scalar` compiler gap (`LOWERING/034`); `x86:avx2` validated.
- GPU short-input (`T1 < 16`, ~<1.3 s) now uses a padded 16-row WMMA tile and
  takes 8.0 ms; remaining roofline opportunities are tracked in `sw-gra.12`.
- Large vocabulary projections (`out`/`ctc_head` 16384×1024 and `out_mid`
  1024×16384) and vocab softmax dominate kernel time at T1=375; further
  fusion/optimization is possible but current TTFS is well inside budget.
- Moonshine baseline comparison not measured; multilingual WER corpus
  evaluation remains a follow-up.
