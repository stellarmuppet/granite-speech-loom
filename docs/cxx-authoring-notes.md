# C++ authoring notes (Granite Speech 5.0 470M TurboCTC)

Findings from authoring this package with the Loom C++ frontend
(`stellarmuppet/hrx-system` `main` @ `ad1e21cf40`). These complement the
model-specific numerical contract in `porting-notes.md`.

## Command-program topology and runtime lengths

- Command-program `kernel::launch` bindings accept buffer roots/typed views
  only (no runtime scalar push constants), and a kernel attached to a
  configuration function that takes an `Index` workload requires
  `loom::kernel::workload(...)` at the call site. Production command kernels
  therefore attach a zero-argument `config_cmd*` configuration function and
  read dynamic extents from the work header (`work_word(work, word)`).
- The 64-byte work header is written by the recognition control VM
  (`prepare_work`) and carries original/effective sample count, mel frame
  count, padded mel frames, `T`, `T0 = T/2`, `T1 = T0/2`, and stage index.
  Command kernels select `T`, `T0`, or `T1` by symbol suffix (`_t0`, `_t1`,
  `_t2`, `_pool_t0`, `_dw_sub_t0`, ...). Macros stamp out the small wrapper
  set (20 linear selectors, 3 layernorms, 6 attention, etc.); command
  planning resolves them into 46 live kernels for the single `granite_encode`
  root.
- Static/unrolled layer-dependent branching works: the self-conditioned CTC
  injection (`if (layer == 7)` inside the unrolled 2..15 loop) specializes at
  command-planning time. Keep parameter keys `encoder.layers.{}....` exact;
  `rel_pos_emb.weight` is `[1025, 128]` BF16 per layer and BatchNorm affine/
  statistics bind as `const float` parameters (`[2048]` F32). Depthwise conv
  weight binds as checkpoint shape `[2048, 1, 7]` and is viewed `[2048, 7]` in
  the kernel (contiguous identical bytes).
- `loom::scalar::approximate::{expf,logf,rsqrtf,sinf,cosf}` matched the
  PyTorch reference within the unit tolerances on both gfx11 and x86-avx2.
  `loom::predicate::range(...)` operands must be retained scalar values or
  compile-time constants; hoist expressions like `frames - Index{1}` into a
  local before `assume`, and use `assume(lt(index, extent))` to prove dynamic
  view bounds (`SUBRANGE` diagnostics).

## gfx11 WMMA linear template: tail-tile aliasing bug

The portable `linear_body<Rows, Cols, HasBias, Epilogue>` template uses a
vectorized single-token path, a gfx11 wave32 `wmma_linear_dynamic<1|4>`
target path for `tokens >= 16`, and a portable vectorized per-`(row, token)`
fallback for non-gfx11 (scalar fallback only for col counts not divisible by
8). `Epilogue`: 0 plain, 1 SiLU (after BF16 rounding), 2 residual add with
BF16 aux, 3 scaled residual `aux + 0.5*v` (the conformer 0.5 residual).

The original `MTiles=4` tail handling clamped tile origins backward to
`tokens - 16` (required so the 16-row MMA fragment stays in bounds) but
published every row with `token >= tok_base`. For partial 64-token groups,
adjacent tail tiles therefore overlapped and republished the same tokens.
That is harmless for plain projections (same bits rewritten), but production
residual blocks pass `aux == output == hidden` (in-place residual): an
overlapping republish read the already-updated hidden as aux and added the
residual a second time, corrupting the last tokens of any clip whose `T1`
was not aligned to the 64-token tile group. CPU (`linear_vec_dynamic`) was
unaffected, which made this a GPU-only transcript tail corruption that only
showed up above `T1 > 32` (when `MTiles=4` selects instead of `MTiles=1`).

Fix: each tile publishes against its intended lower token bound
`want = tok_base + {0, 16, 32, 48}` (still requiring `want < tokens`), so
overlapping fragment starts write each token interval exactly once. A
regression case in `encoder_kernels_test.loom` passes the same tensor for
`aux` and `output` on the `MTiles=4` shape (70 tokens) and compares against
one-pass expected values. `MTiles=1` was already safe because its publish
condition `token >= tok_base` excluded the backward-clamped overlap.

## Memory/compile observations

- Workspace for `granite_encode` is ~80 MiB transient (tables 1.1 MiB;
  power 3.1 MiB; mel/log/delta buffers ~3 MiB; hidden/q/k/v/normed/attn
  buffers ~19 MiB; wide FF1/conv buffer 12.3 MiB; GLU/dw buffers ~12.3 MiB;
  mid/CTC logits+probs 24.6 MiB). Weights are 946,249,728 B (902.4 MiB).
- `gfx11` WMMA projections report 72 VGPR / 36–40 SGPR / 75% occupancy with
  0 spills; elementwise/attention/softmax/argmax kernels are 100% occupancy.
- `x86:avx2` executes the vectorized fallback (`linear_vec_dynamic`,
  `BFloat8`/`Float8` loads and FMA) and is ~0.18 RTF on the dev host.
  `x86:scalar` fails `LOWERING/034` (`legalize-math` needs a target math
  policy for `x86.scalar.core` for `scalar.subf`/`vector.addf`) - same
  compiler gap accepted for the Qwen3-ASR wave-1 port; `x86:avx2` is the
  validated CPU target.
- `--sanitizer=access` passes on `amdgpu://1`; task HAL rejects sanitizer
  feature flags `0x3` (backend limitation).
