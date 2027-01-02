// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Granite Speech 5.0 470M TurboCTC acoustic front end and conformer encoder
// kernels. Portable Loom C++: AMDGPU and x86-64 targets share the same numeric
// contract; the BF16 linear template family carries a gfx11 WMMA fast path
// with a portable vector/scalar fallback. Layout patterns and the portable
// linear template family are adapted from the Qwen3-ASR-1.7B Loom package
// (Apache-2.0) with Granite-specific geometry, epilogues, convolution module,
// relative-position block attention, and self-conditioned CTC head.

#include "model_math.h"
#include "granite_fft.h"

// --- Log-mel front end ---------------------------------------------------

static loom::kernel::configuration config_tables() {
  GRANITE_LAUNCH_1024();
}

static loom::kernel::configuration config_cmd() {
  GRANITE_LAUNCH_1024();
}

static loom::kernel::configuration config_cmd_global() {
  unsigned wg = loom::target::subgroup::size();
  return {{1u, 1u, 1u}, {wg, 1u, 1u}};
}

static loom::kernel::configuration config_single() {
  unsigned wg = loom::target::subgroup::size();
  return {{1u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::kernel(config_tables), loom::symbol("granite_mel_tables")]]
void granite_mel_tables(loom::type::buffer<float> tables) {
  auto tv = loom::buffer::view<kTablesFloats>(tables, {});
  Index i = grid_index();
  Index stride = grid_stride();
  constexpr float kTwoPi = 6.28318530717958647693f;
  constexpr float kTwoPiOver400 = kTwoPi / 400.0f;
  constexpr float kTwoPiOver512 = kTwoPi / 512.0f;
  constexpr float kMelMax =
      2840.023046708319f;  // 2595 * log10(1 + 8000/700)
  constexpr float kMelLogStep = 0.0008873160281287268f;  // ln(10) / 2595
  for (; i < Index{kTablesFloats}; i = i + stride) {
    int idx = loom::index::cast<int>(i);
    if (idx < kFilterOffsetFloats) {
      int u = idx;
      float angle = static_cast<float>(u) * kTwoPiOver400;
      float w = 0.5f - 0.5f * loom::scalar::approximate::cosf(angle);
      loom::view::store(w, tv, i);
    } else if (idx < kCosOffsetFloats) {
      int j = idx - static_cast<int>(kFilterOffsetFloats);
      int m = j / static_cast<int>(kFftBins);
      int k = j - m * static_cast<int>(kFftBins);
      float m0 = kMelMax * static_cast<float>(m) / 81.0f;
      float m1 = kMelMax * static_cast<float>(m + 1) / 81.0f;
      float m2 = kMelMax * static_cast<float>(m + 2) / 81.0f;
      float f0 = 700.0f * (loom::scalar::approximate::expf(
                               m0 * kMelLogStep) -
                           1.0f);
      float f1 = 700.0f * (loom::scalar::approximate::expf(
                               m1 * kMelLogStep) -
                           1.0f);
      float f2 = 700.0f * (loom::scalar::approximate::expf(
                               m2 * kMelLogStep) -
                           1.0f);
      float freq = static_cast<float>(k) * 31.25f;
      float down = (freq - f0) / (f1 - f0);
      float up = (f2 - freq) / (f2 - f1);
      float lower = down < up ? down : up;
      float positive = lower > 0.0f ? lower : 0.0f;
      loom::view::store(positive, tv, i);
    } else if (idx < kSinOffsetFloats) {
      int t = idx - static_cast<int>(kCosOffsetFloats);
      int k = t / static_cast<int>(kFftSize);
      int n = t - k * static_cast<int>(kFftSize);
      int rem = (k * n) & static_cast<int>(kFftSize - 1);
      float angle = static_cast<float>(rem) * kTwoPiOver512;
      loom::view::store(loom::scalar::approximate::cosf(angle), tv, i);
    } else {
      int t = idx - static_cast<int>(kSinOffsetFloats);
      int k = t / static_cast<int>(kFftSize);
      int n = t - k * static_cast<int>(kFftSize);
      int rem = (k * n) & static_cast<int>(kFftSize - 1);
      float angle = static_cast<float>(rem) * kTwoPiOver512;
      loom::view::store(loom::scalar::approximate::sinf(angle), tv, i);
    }
  }
}

static loom::kernel::configuration config_fbank(Index count) {
  (void)count;
  GRANITE_LAUNCH_1024();
}

[[loom::inline]] void fbank_power_direct_body(
    loom::type::buffer<const float> pcm_source, Offset pcm_offset,
    loom::type::buffer<const float> tables, loom::type::buffer<float> power,
    int sample_count, int eff_samples, int padded_frames) {
  Index n_samples = loom::index::cast(sample_count);
  Index eff = loom::index::cast(eff_samples);
  Index frames = loom::index::cast(padded_frames);
  loom::assume(loom::predicate::range(eff, kMinSamples, kMaxSamples));
  loom::assume(loom::predicate::range(frames, 8, kMaxPaddedMel));
  loom::assume(loom::predicate::range(n_samples, 0, kMaxSamples));
  Index needed = (frames - Index{1}) * Index{kHopLength} + Index{1};
  Index w = loom::index::max(eff, needed);
  Index pcm_extent = loom::index::max(n_samples, Index{1});
  auto pcm = loom::buffer::view<loom::type::dynamic>(
      pcm_source, pcm_offset, loom::type::indices{pcm_extent});
  auto tv = loom::buffer::view<kTablesFloats>(
      loom::buffer::cast<const float>(tables), {});
  auto pv = loom::buffer::view<loom::type::dynamic, kFftBins>(
      power, loom::type::indices{frames});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index total = frames * Index{kFftBins};
  for (Index tt = task; tt < total; tt = tt + stride) {
    loom::assume(loom::predicate::lt(tt, total));
    Index f = tt / Index{kFftBins};
    Index k = tt - f * Index{kFftBins};
    loom::assume(loom::predicate::lt(f, frames));
    loom::assume(loom::predicate::range(k, 0, kFftBins - 1));
    float re = 0.0f;
    float im = 0.0f;
    for (Index u = lane; u < Index{kWinLength}; u = u + lanes) {
      loom::assume(loom::predicate::range(u, 0, kWinLength - 1));
      Index n = u + Index{kWindowOffset};
      loom::assume(loom::predicate::range(n, 0, kFftSize - 1));
      Index j = f * Index{kHopLength} + n - Index{kFftSize / 2};
      Index mapped = j;
      if (j < Index{0}) {
        mapped = Index{0} - j;
      } else if (j >= w) {
        mapped = w * Index{2} - Index{2} - j;
      }
      float sample = 0.0f;
      if (mapped >= Index{0} && mapped < n_samples) {
        loom::assume(loom::predicate::range(mapped, 0, kMaxSamples - 1));
        loom::assume(loom::predicate::lt(mapped, pcm_extent));
        sample = loom::view::load(pcm, mapped);
      }
      float window = loom::view::load(tv, u);
      Index c_index = Index{kCosOffsetFloats} + k * Index{kFftSize} + n;
      Index s_index = Index{kSinOffsetFloats} + k * Index{kFftSize} + n;
      float c = loom::view::load(tv, c_index);
      float s = loom::view::load(tv, s_index);
      float x = sample * window;
      re = re + x * c;
      im = im - x * s;
    }
    float re_sum = loom::kernel::workgroup::reduce::addf(re);
    float im_sum = loom::kernel::workgroup::reduce::addf(im);
    if (lane == Index{0}) {
      float mag = re_sum * re_sum + im_sum * im_sum;
      loom::view::store(mag, pv, f, k);
    }
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DECL("granite.fbank_power")
void granite_fbank_power_impl(
    loom::type::buffer<const float> pcm_source, Offset pcm_offset,
    loom::type::buffer<const float> tables, loom::type::buffer<float> power,
    int sample_count, int eff_samples, int padded_frames);

LOOM_DEVICE LOOM_TEMPLATE_DEF(granite_fbank_power_impl)
[[loom::priority(1)]]
void granite_fbank_power_fallback(
    loom::type::buffer<const float> pcm_source, Offset pcm_offset,
    loom::type::buffer<const float> tables, loom::type::buffer<float> power,
    int sample_count, int eff_samples, int padded_frames) {
  fbank_power_direct_body(pcm_source, pcm_offset, tables, power, sample_count,
                          eff_samples, padded_frames);
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(granite_fbank_power_impl)
[[loom::target(granite_gfx11_target), loom::priority(20)]]
void granite_fbank_power_wave32(
    loom::type::buffer<const float> pcm_source, Offset pcm_offset,
    loom::type::buffer<const float> tables, loom::type::buffer<float> power,
    int sample_count, int eff_samples, int padded_frames)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  Index n_samples = loom::index::cast(sample_count);
  Index eff = loom::index::cast(eff_samples);
  Index frames = loom::index::cast(padded_frames);
  loom::assume(loom::predicate::range(eff, kMinSamples, kMaxSamples));
  loom::assume(loom::predicate::range(frames, 8, kMaxPaddedMel));
  loom::assume(loom::predicate::range(n_samples, 0, kMaxSamples));
  Index needed = (frames - Index{1}) * Index{kHopLength} + Index{1};
  Index w = loom::index::max(eff, needed);
  Index pcm_extent = loom::index::max(n_samples, Index{1});
  auto pcm = loom::buffer::view<loom::type::dynamic>(
      pcm_source, pcm_offset, loom::type::indices{pcm_extent});
  auto tv = loom::buffer::view<kTablesFloats>(
      loom::buffer::cast<const float>(tables), {});
  auto pv = loom::buffer::view<loom::type::dynamic, kFftBins>(
      power, loom::type::indices{frames});
  LOOM_WORKGROUP float frame_samples[512];
  LOOM_WORKGROUP float
      fft_workspace[granite_fft::workgroup::workspace_elements<512>()];
  LOOM_WORKGROUP float local_power[257];
  const unsigned lane = loom::kernel::workitem::id.x;
  const unsigned lanes = loom::kernel::workgroup::size.x;
  const unsigned group = loom::kernel::workgroup::id.x;
  const unsigned groups = loom::kernel::workgroup::count.x;
  const unsigned frame_count = static_cast<unsigned>(padded_frames);
  for (unsigned frame = group; frame < frame_count; frame = frame + groups) {
    const Index f = Index{frame};
    loom::assume(loom::predicate::lt(f, frames));
    for (unsigned n = lane; n < 512u; n = n + lanes) {
      float x = 0.0f;
      if (n >= 56u && n < 456u) {
        Index ni = Index{n};
        Index j = f * Index{kHopLength} + ni - Index{kFftSize / 2};
        Index mapped = j;
        if (j < Index{0}) {
          mapped = Index{0} - j;
        } else if (j >= w) {
          mapped = w * Index{2} - Index{2} - j;
        }
        if (mapped >= Index{0} && mapped < n_samples) {
          loom::assume(loom::predicate::range(mapped, 0, kMaxSamples - 1));
          loom::assume(loom::predicate::lt(mapped, pcm_extent));
          Index u = ni - Index{kWindowOffset};
          loom::assume(loom::predicate::range(u, 0, kWinLength - 1));
          x = loom::view::load(pcm, mapped) * loom::view::load(tv, u);
        }
      }
      frame_samples[n] = x;
    }
    loom::kernel::barrier<loom::memory_space::workgroup,
                          loom::atomic::scope::workgroup,
                          loom::atomic::ordering::acq_rel>();
    granite_fft::workgroup::forward<512>(
        granite_fft::workgroup::RealInput<float>{frame_samples},
        granite_fft::workgroup::PowerOutput<float>{local_power},
        fft_workspace);
    loom::kernel::barrier<loom::memory_space::workgroup,
                          loom::atomic::scope::workgroup,
                          loom::atomic::ordering::acq_rel>();
    for (unsigned k = lane; k < 257u; k = k + lanes) {
      const Index ki = Index{k};
      loom::assume(loom::predicate::range(ki, 0, kFftBins - 1));
      loom::view::store(local_power[k], pv, f, ki);
    }
    loom::kernel::barrier<loom::memory_space::workgroup,
                          loom::atomic::scope::workgroup,
                          loom::atomic::ordering::acq_rel>();
  }
}

[[loom::inline]] void fbank_power_stage_body(
    loom::type::buffer<const float> pcm_source, Offset pcm_offset,
    loom::type::buffer<const float> tables, loom::type::buffer<float> power,
    int sample_count, int eff_samples, int padded_frames) {
  loom::template_apply<granite_fbank_power_impl>(
      pcm_source, pcm_offset, tables, power, sample_count, eff_samples,
      padded_frames);
}

static loom::kernel::configuration config_fbank_power_kernel(Index count) {
  (void)count;
  unsigned wg = loom::target::subgroup::size();
  unsigned width = (wg == 1u) ? 1u : (wg < 64u ? 64u : wg);
  return {{1024u, 1u, 1u}, {width, 1u, 1u}};
}

[[loom::kernel(config_fbank_power_kernel),
  loom::symbol("granite_fbank_power")]]
void granite_fbank_power(loom::type::buffer<const float> pcm,
                         loom::type::buffer<const float> tables,
                         loom::type::buffer<float> power, int sample_count,
                         int eff_samples, int padded_frames) {
  fbank_power_stage_body(pcm, Offset{0}, tables, power, sample_count,
                         eff_samples, padded_frames);
}

[[loom::inline]] void fbank_mel_body(
    loom::type::buffer<const float> tables, loom::type::buffer<const float> power,
    loom::type::buffer<float> mel_log, loom::type::buffer<float> frame_max,
    int padded_frames) {
  Index frames = loom::index::cast(padded_frames);
  loom::assume(loom::predicate::range(frames, 8, kMaxPaddedMel));
  auto tv = loom::buffer::view<kTablesFloats>(
      loom::buffer::cast<const float>(tables), {});
  auto pv = loom::buffer::view<loom::type::dynamic, kFftBins>(
      loom::buffer::cast<const float>(power), loom::type::indices{frames});
  auto mv = loom::buffer::view<loom::type::dynamic, kMelBins>(
      mel_log, loom::type::indices{frames});
  auto fmv = loom::buffer::view<loom::type::dynamic>(
      frame_max, loom::type::indices{frames});
  Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index frame = task; frame < frames; frame = frame + task_stride) {
    loom::assume(loom::predicate::lt(frame, frames));
    float local_max = -1.0e30f;
    for (Index m = lane; m < Index{kMelBins}; m = m + lanes) {
      loom::assume(loom::predicate::range(m, 0, kMelBins - 1));
      float acc = 0.0f;
      for (Index k = Index{0}; k < Index{kFftBins}; k = k + Index{1}) {
        loom::assume(loom::predicate::range(k, 0, kFftBins - 1));
        Index f_index = Index{kFilterOffsetFloats} + m * Index{kFftBins} + k;
        float filter = loom::view::load(tv, f_index);
        float mag = loom::view::load(pv, frame, k);
        acc = acc + filter * mag;
      }
      float clamped = acc > 1.0e-10f ? acc : 1.0e-10f;
      float logv = log10_approx(clamped);
      loom::view::store(logv, mv, frame, m);
      local_max = logv > local_max ? logv : local_max;
    }
    float peak = loom::kernel::workgroup::reduce::maxnumf(local_max);
    if (lane == Index{0}) {
      loom::view::store(peak, fmv, frame);
    }
  }
}

[[loom::kernel(config_fbank), loom::symbol("granite_fbank_mel")]]
void granite_fbank_mel(loom::type::buffer<const float> tables,
                       loom::type::buffer<const float> power,
                       loom::type::buffer<float> mel_log,
                       loom::type::buffer<float> frame_max,
                       int padded_frames) {
  fbank_mel_body(tables, power, mel_log, frame_max, padded_frames);
}

static loom::kernel::configuration config_fbank_global() {
  unsigned wg = loom::target::subgroup::size();
  return {{1u, 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::inline]] void fbank_global_body(
    loom::type::buffer<const float> frame_max,
    loom::type::buffer<float> stats_out, int padded_frames) {
  Index frames = loom::index::cast(padded_frames);
  loom::assume(loom::predicate::range(frames, 8, kMaxPaddedMel));
  auto fmv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const float>(frame_max), loom::type::indices{frames});
  auto sv = loom::buffer::view<8>(stats_out, {});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  float local_max = -1.0e30f;
  for (Index f = lane; f < frames; f = f + lanes) {
    loom::assume(loom::predicate::lt(f, frames));
    float v = loom::view::load(fmv, f);
    local_max = v > local_max ? v : local_max;
  }
  float peak = loom::kernel::workgroup::reduce::maxnumf(local_max);
  if (lane == Index{0}) {
    loom::view::store(peak, sv, Index{0});
  }
}

[[loom::kernel(config_fbank_global), loom::symbol("granite_fbank_global")]]
void granite_fbank_global(loom::type::buffer<const float> frame_max,
                          loom::type::buffer<float> stats_out,
                          int padded_frames) {
  fbank_global_body(frame_max, stats_out, padded_frames);
}

[[loom::inline]] void fbank_normalize_body(
    loom::type::buffer<const float> mel_log,
    loom::type::buffer<const float> stats_in,
    loom::type::buffer<float> norm_mel, int padded_frames) {
  Index frames = loom::index::cast(padded_frames);
  loom::assume(loom::predicate::range(frames, 8, kMaxPaddedMel));
  auto sv = loom::buffer::view<8>(loom::buffer::cast<const float>(stats_in), {});
  float max_log = loom::view::load(sv, Index{0});
  float floor_log = max_log - kLogMelFloorDb;
  Index total = frames * Index{kMelBins};
  auto iv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const float>(mel_log), loom::type::indices{total});
  auto ov = loom::buffer::view<loom::type::dynamic>(
      norm_mel, loom::type::indices{total});
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    float v = loom::view::load(iv, i);
    if (v < floor_log) {
      v = floor_log;
    }
    loom::view::store(v * 0.25f + 1.0f, ov, i);
  }
}

[[loom::kernel(config_fbank), loom::symbol("granite_fbank_normalize")]]
void granite_fbank_normalize(loom::type::buffer<const float> mel_log,
                             loom::type::buffer<const float> stats_in,
                             loom::type::buffer<float> norm_mel,
                             int padded_frames) {
  fbank_normalize_body(mel_log, stats_in, norm_mel, padded_frames);
}

[[loom::inline]] void fbank_features_body(
    loom::type::buffer<const float> norm_mel,
    loom::type::buffer<BFloat> features, int padded_frames, int t_frames) {
  Index frames = loom::index::cast(padded_frames);
  Index sequence = loom::index::cast(t_frames);
  loom::assume(loom::predicate::range(frames, 8, kMaxPaddedMel));
  loom::assume(loom::predicate::range(sequence, 4, kMaxStackedFrames));
  auto nv = loom::buffer::view<loom::type::dynamic, kMelBins>(
      loom::buffer::cast<const float>(norm_mel), loom::type::indices{frames});
  auto fv = loom::buffer::view<loom::type::dynamic, kFeatureDim>(
      features, loom::type::indices{sequence});
  Index total = sequence * Index{kMelBins};
  Index last_frame = frames - Index{1};
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    Index f = i / Index{kMelBins};
    Index m = i - f * Index{kMelBins};
    loom::assume(loom::predicate::lt(f, sequence));
    loom::assume(loom::predicate::range(m, 0, kMelBins - 1));
    Index t0 = f * Index{2};
    Index t1 = t0 + Index{1};
    Index t0_prev = t0 - Index{1};
    Index t1_next = t1 + Index{1};
    loom::assume(loom::predicate::lt(t0, frames));
    loom::assume(loom::predicate::lt(t1, frames));
    float x0 = loom::view::load(nv, t0, m);
    float x1 = loom::view::load(nv, t1, m);
    float prev = x0;
    if (t0 > Index{0}) {
      loom::assume(loom::predicate::range(t0_prev, 0, last_frame));
      loom::assume(loom::predicate::lt(t0_prev, frames));
      prev = loom::view::load(nv, t0_prev, m);
    }
    float next = x1;
    if (t1_next < frames) {
      loom::assume(loom::predicate::range(t1_next, 0, last_frame));
      loom::assume(loom::predicate::lt(t1_next, frames));
      next = loom::view::load(nv, t1_next, m);
    }
    float d0 = 0.5f * (x1 - prev);
    float d1 = 0.5f * (next - x0);
    loom::view::store(static_cast<BFloat>(x0), fv, f, m);
    loom::view::store(static_cast<BFloat>(d0), fv, f, m + Index{kMelBins});
    loom::view::store(static_cast<BFloat>(x1), fv, f,
                      m + Index{2 * kMelBins});
    loom::view::store(static_cast<BFloat>(d1), fv, f,
                      m + Index{3 * kMelBins});
  }
}

[[loom::kernel(config_fbank), loom::symbol("granite_fbank_features")]]
void granite_fbank_features(loom::type::buffer<const float> norm_mel,
                            loom::type::buffer<BFloat> features,
                            int padded_frames, int t_frames) {
  fbank_features_body(norm_mel, features, padded_frames, t_frames);
}

// --- Command wrappers: front end ----------------------------------------

static loom::kernel::configuration config_cmd_fbank_power() {
  unsigned wg = loom::target::subgroup::size();
  unsigned width = (wg == 1u) ? 1u : (wg < 64u ? 64u : wg);
  return {{1024u, 1u, 1u}, {width, 1u, 1u}};
}

[[loom::kernel(config_cmd_fbank_power),
  loom::symbol("granite_cmd_fbank_power")]]
void granite_cmd_fbank_power(loom::type::buffer<unsigned char> work,
                             loom::type::buffer<const float> tables,
                             loom::type::buffer<float> power) {
  int sample_count = work_word(work, kWorkSamplesWord);
  int eff_samples = work_word(work, kWorkEffSamples);
  int padded_frames = work_word(work, kWorkPaddedMel);
  fbank_power_stage_body(
      loom::buffer::cast<const float>(work),
      Offset{static_cast<unsigned long long>(kWorkPcmOffset)}, tables, power,
      sample_count, eff_samples, padded_frames);
}

[[loom::kernel(config_cmd), loom::symbol("granite_cmd_fbank_mel")]]
void granite_cmd_fbank_mel(loom::type::buffer<unsigned char> work,
                           loom::type::buffer<const float> tables,
                           loom::type::buffer<const float> power,
                           loom::type::buffer<float> mel_log,
                           loom::type::buffer<float> frame_max) {
  int padded_frames = work_word(work, kWorkPaddedMel);
  fbank_mel_body(tables, power, mel_log, frame_max, padded_frames);
}

[[loom::kernel(config_cmd_global), loom::symbol("granite_cmd_fbank_global")]]
void granite_cmd_fbank_global(loom::type::buffer<unsigned char> work,
                              loom::type::buffer<const float> frame_max,
                              loom::type::buffer<float> stats_out) {
  int padded_frames = work_word(work, kWorkPaddedMel);
  fbank_global_body(frame_max, stats_out, padded_frames);
}

[[loom::kernel(config_cmd), loom::symbol("granite_cmd_fbank_normalize")]]
void granite_cmd_fbank_normalize(loom::type::buffer<unsigned char> work,
                                 loom::type::buffer<const float> mel_log,
                                 loom::type::buffer<const float> stats_in,
                                 loom::type::buffer<float> norm_mel) {
  int padded_frames = work_word(work, kWorkPaddedMel);
  fbank_normalize_body(mel_log, stats_in, norm_mel, padded_frames);
}

[[loom::kernel(config_cmd), loom::symbol("granite_cmd_fbank_features")]]
void granite_cmd_fbank_features(loom::type::buffer<unsigned char> work,
                                loom::type::buffer<const float> norm_mel,
                                loom::type::buffer<BFloat> features) {
  int padded_frames = work_word(work, kWorkPaddedMel);
  int t_frames = work_word(work, kWorkSeqT);
  fbank_features_body(norm_mel, features, padded_frames, t_frames);
}

// --- Portable BF16 linear projection family ------------------------------

[[loom::inline]] void lds_wg_barrier() {
  loom::kernel::barrier<loom::memory_space::workgroup,
                        loom::atomic::scope::workgroup,
                        loom::atomic::ordering::acq_rel>();
}

[[loom::inline]] void lds_wave_fence() {
  loom::kernel::barrier<loom::memory_space::workgroup,
                        loom::atomic::scope::subgroup,
                        loom::atomic::ordering::acq_rel>();
}

// Load-time weight packer: [N, K] row-major BF16 -> [N/16, K/16, 16, 16] BF16.
// Exact same byte count; each 16x16 WMMA RHS tile is 512 contiguous bytes on
// gfx11 and preserves contiguous 8-wide BF16 loads for x86 AVX2 fallback.
//
// Alignment & shape contract for pack_nk16x16_body:
// - src and dst must be distinct, non-aliasing buffers of exact byte length
//   rows * cols * sizeof(BFloat) (production wrappers instantiate compile-time
//   RowsN/ColsN matching weights.loom's checked expected_bytes, so rows == RowsN
//   && cols == ColsN with rows >= 16, cols >= 16, both divisible by 16).
// - weights.loom stages both the input parameter slice and the packed output
//   buffer with 64-byte alignment (prepare.stage + weights.input alignment 64),
//   satisfying the 16-byte alignment requirement of BFloat8 vector loads/stores
//   (every load/store occurs at an 8-BF16 / 16-byte aligned offset).
template <loom::type::size_type RowsN, loom::type::size_type ColsN>
static loom::kernel::configuration config_pack_weight() {
  unsigned wg = loom::target::subgroup::size();
  unsigned width = (wg == 32u) ? 128u : wg;
  return {{1024u, 1u, 1u}, {width, 1u, 1u}};
}

[[loom::inline]] void pack_nk16x16_body(loom::type::buffer<const BFloat> src,
                                        loom::type::buffer<BFloat> dst,
                                        Index rows, Index cols) {
  loom::assume(loom::predicate::range(rows, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(rows, 16));
  loom::assume(loom::predicate::range(cols, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(cols, 16));
  Index n_tiles = rows / Index{16};
  Index k_tiles = cols / Index{16};
  auto sv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      src, loom::type::indices{rows, cols});
  Index dst_rows = n_tiles * k_tiles * Index{16};
  auto dv = loom::buffer::view<loom::type::dynamic, 16>(
      dst, loom::type::indices{dst_rows});
  Index total_halves = dst_rows * Index{2};
  Index col_vec_max = cols - Index{8};
  for (Index h = grid_index(); h < total_halves; h = h + grid_stride()) {
    loom::assume(loom::predicate::lt(h, total_halves));
    Index dr = h / Index{2};
    Index k_half = (h % Index{2}) * Index{8};
    Index n_in = dr % Index{16};
    Index tile_idx = dr / Index{16};
    Index nt = tile_idx / k_tiles;
    Index kt = tile_idx % k_tiles;
    Index r = nt * Index{16} + n_in;
    Index c = kt * Index{16} + k_half;
    loom::assume(loom::predicate::lt(r, rows));
    loom::assume(loom::predicate::range(c, 0, col_vec_max));
    loom::assume(loom::predicate::lt(dr, dst_rows));
    loom::assume(loom::predicate::range(k_half, 0, 8));
    BFloat8 v = loom::vector::load<BFloat8>(sv, loom::type::indices{r, c});
    loom::vector::store(v, dv, loom::type::indices{dr, k_half});
  }
}

#define GRANITE_DEFINE_PACK_KERNEL(NAME, SYM, ROWS, COLS)                     \
  [[loom::kernel(config_pack_weight<ROWS, COLS>), loom::symbol(SYM)]]         \
  void NAME(loom::type::buffer<BFloat> output,                                \
            loom::type::buffer<const BFloat> input) {                         \
    pack_nk16x16_body(input, output, Index{ROWS}, Index{COLS});               \
  }

GRANITE_DEFINE_PACK_KERNEL(granite_pack_kernel_1024x320,
                           "granite_pack_kernel_1024x320", 1024, 320)
GRANITE_DEFINE_PACK_KERNEL(granite_pack_kernel_4096x1024,
                           "granite_pack_kernel_4096x1024", 4096, 1024)
GRANITE_DEFINE_PACK_KERNEL(granite_pack_kernel_1024x4096,
                           "granite_pack_kernel_1024x4096", 1024, 4096)
GRANITE_DEFINE_PACK_KERNEL(granite_pack_kernel_1024x1024,
                           "granite_pack_kernel_1024x1024", 1024, 1024)
GRANITE_DEFINE_PACK_KERNEL(granite_pack_kernel_1024x2048,
                           "granite_pack_kernel_1024x2048", 1024, 2048)
GRANITE_DEFINE_PACK_KERNEL(granite_pack_kernel_16384x1024,
                           "granite_pack_kernel_16384x1024", 16384, 1024)
GRANITE_DEFINE_PACK_KERNEL(granite_pack_kernel_1024x16384,
                           "granite_pack_kernel_1024x16384", 1024, 16384)

LOOM_DEVICE LOOM_TEMPLATE_DECL("granite.linear")
void granite_linear_tile(Index rows, Index cols, Index has_bias,
                         Index epilogue, Index wmma_ok, int packed_select,
                         loom::type::buffer<const BFloat> input,
                         loom::type::buffer<const BFloat> weight,
                         loom::type::buffer<const BFloat> bias,
                         loom::type::buffer<const BFloat> aux,
                         loom::type::buffer<BFloat> output, Index tokens);

// Epilogue codes:
//   0 = bias -> BF16
//   1 = bias -> BF16 -> SiLU -> BF16
//   2 = bias -> BF16, then BF16(aux + v)
//   3 = bias -> BF16, then BF16(aux + 0.5*v)
[[loom::inline]] BFloat linear_epilogue_dynamic(Index has_bias, Index epilogue,
                                               float acc, float bias_value,
                                               float aux_value) {
  float v = acc;
  if (has_bias != Index{0}) {
    v = v + bias_value;
  }
  v = bf16_round(v);
  if (epilogue == Index{1}) {
    v = bf16_silu(v);
  }
  if (epilogue == Index{2}) {
    v = bf16_round(aux_value + v);
  }
  if (epilogue == Index{3}) {
    v = bf16_round(aux_value + 0.5f * v);
  }
  return static_cast<BFloat>(v);
}

[[loom::inline]] float linear_load_aux(Index epilogue, Index token, Index row,
                                       loom::type::view<
                                           loom::type::shape<loom::type::dynamic,
                                                             loom::type::dynamic>,
                                           const BFloat>
                                           rv) {
  if (epilogue == Index{2} || epilogue == Index{3}) {
    return static_cast<float>(loom::view::load(rv, token, row));
  }
  return 0.0f;
}

// Portable vectorized fallback: one workgroup computes one (row, token) dot
// product using 8-wide BF16 vector loads and F32 FMA accumulation. Fast on
// x86 AVX2; also handles any col count divisible by 8.
[[loom::inline]] void linear_vec_dynamic(
    Index rows, Index cols, Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  loom::assume(loom::predicate::range(rows, 1, 1048576));
  loom::assume(loom::predicate::range(cols, 8, 1048576));
  loom::assume(loom::predicate::multiple_of(cols, 8));
  loom::assume(loom::predicate::range(tokens, 1, 65536));
  auto iv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input, loom::type::indices{tokens, cols});
  auto wv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight, loom::type::indices{rows, cols});
  auto ov = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      output, loom::type::indices{tokens, rows});
  auto bv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(bias), loom::type::indices{rows});
  auto rv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(aux), loom::type::indices{tokens, rows});
  Index total = tokens * rows;
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index vec_step = lanes * Index{8};
  Index col_vec_max = cols - Index{8};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  Index total_last = total - Index{1};
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::range(task, 0, total_last));
    Index token = task / rows;
    Index row = task - token * rows;
    loom::assume(loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::lt(row, rows));
    Float8 sum = zero;
    for (Index channel = lane * Index{8}; channel < cols;
         channel = channel + vec_step) {
      loom::assume(loom::predicate::range(channel, 0, col_vec_max));
      BFloat8 xv = loom::vector::load<BFloat8>(
          iv, loom::type::indices{token, channel});
      BFloat8 wraw = loom::vector::load<BFloat8>(
          wv, loom::type::indices{row, channel});
      Float8 xf = loom::convert<Float8>(xv);
      Float8 wf = loom::convert<Float8>(wraw);
      sum = loom::vector::fmaf(wf, xf, sum);
    }
    float partial = loom::vector::reduce::addf(sum, 0.0f);
    float acc = loom::kernel::workgroup::reduce::addf(partial);
    if (lane == Index{0}) {
      float b = 0.0f;
      if (has_bias != Index{0}) {
        b = static_cast<float>(loom::view::load(bv, row));
      }
      float a = linear_load_aux(epilogue, token, row, rv);
      loom::view::store(
          linear_epilogue_dynamic(has_bias, epilogue, acc, b, a), ov, token,
          row);
    }
  }
}

[[loom::inline]] void linear_scalar_dynamic(
    Index rows, Index cols, Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  loom::assume(loom::predicate::range(rows, 1, 1048576));
  loom::assume(loom::predicate::range(cols, 1, 1048576));
  loom::assume(loom::predicate::range(tokens, 1, 65536));
  auto iv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input, loom::type::indices{tokens, cols});
  auto wv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight, loom::type::indices{rows, cols});
  auto ov = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      output, loom::type::indices{tokens, rows});
  auto bv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(bias), loom::type::indices{rows});
  auto rv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(aux), loom::type::indices{tokens, rows});
  Index row_max = rows - Index{1};
  Index col_max = cols - Index{1};
  Index token_max = tokens - Index{1};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index total = tokens * rows;
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index row = task % rows;
    Index token = task / rows;
    loom::assume(loom::predicate::range(row, 0, row_max));
    loom::assume(loom::predicate::range(token, 0, token_max));
    float acc = 0.0f;
    for (Index k = lane; k < cols; k = k + lanes) {
      loom::assume(loom::predicate::range(k, 0, col_max));
      float w = static_cast<float>(loom::view::load(wv, row, k));
      float x = static_cast<float>(loom::view::load(iv, token, k));
      acc = acc + w * x;
    }
    float total_acc = loom::kernel::workgroup::reduce::addf(acc);
    if (lane == Index{0}) {
      float b = 0.0f;
      if (has_bias != Index{0}) {
        b = static_cast<float>(loom::view::load(bv, row));
      }
      float a = linear_load_aux(epilogue, token, row, rv);
      loom::view::store(
          linear_epilogue_dynamic(has_bias, epilogue, total_acc, b, a), ov,
          token, row);
    }
  }
}

// Portable vectorized fallback for load-time packed [N/16, K/16, 16, 16] BF16
// weights: preserves contiguous 8-wide BF16 vector loads on x86 AVX2 and
// handles single-token linear calls on all targets.
[[loom::inline]] void linear_vec_packed_dynamic(
    Index rows, Index cols, Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> packed_weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  loom::assume(loom::predicate::range(rows, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(rows, 16));
  loom::assume(loom::predicate::range(cols, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(cols, 16));
  loom::assume(loom::predicate::range(tokens, 1, 65536));
  Index n_tiles = rows / Index{16};
  Index k_tiles = cols / Index{16};
  Index w_rows = n_tiles * k_tiles * Index{16};
  auto iv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input, loom::type::indices{tokens, cols});
  auto wv = loom::buffer::view<loom::type::dynamic, 16>(
      packed_weight, loom::type::indices{w_rows});
  auto ov = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      output, loom::type::indices{tokens, rows});
  auto bv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(bias), loom::type::indices{rows});
  auto rv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(aux), loom::type::indices{tokens, rows});
  Index total = tokens * rows;
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index vec_step = lanes * Index{8};
  Index col_vec_max = cols - Index{8};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  Index total_last = total - Index{1};
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::range(task, 0, total_last));
    Index token = task / rows;
    Index row = task - token * rows;
    loom::assume(loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::lt(row, rows));
    Index nt = row / Index{16};
    Index n_in = row % Index{16};
    Index nt_base = nt * k_tiles;
    Float8 sum = zero;
    for (Index channel = lane * Index{8}; channel < cols;
         channel = channel + vec_step) {
      loom::assume(loom::predicate::range(channel, 0, col_vec_max));
      Index kt = channel / Index{16};
      Index k_in = channel % Index{16};
      Index w_r = (nt_base + kt) * Index{16} + n_in;
      loom::assume(loom::predicate::lt(w_r, w_rows));
      loom::assume(loom::predicate::range(k_in, 0, 8));
      BFloat8 xv = loom::vector::load<BFloat8>(
          iv, loom::type::indices{token, channel});
      BFloat8 wraw = loom::vector::load<BFloat8>(
          wv, loom::type::indices{w_r, k_in});
      Float8 xf = loom::convert<Float8>(xv);
      Float8 wf = loom::convert<Float8>(wraw);
      sum = loom::vector::fmaf(wf, xf, sum);
    }
    float partial = loom::vector::reduce::addf(sum, 0.0f);
    float acc = loom::kernel::workgroup::reduce::addf(partial);
    if (lane == Index{0}) {
      float b = 0.0f;
      if (has_bias != Index{0}) {
        b = static_cast<float>(loom::view::load(bv, row));
      }
      float a = linear_load_aux(epilogue, token, row, rv);
      loom::view::store(
          linear_epilogue_dynamic(has_bias, epilogue, acc, b, a), ov, token,
          row);
    }
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(granite_linear_tile)
[[loom::priority(1)]]
void granite_linear_tile_fallback(
    Index rows, Index cols, Index has_bias, Index epilogue, Index wmma_ok,
    int packed_select,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  (void)wmma_ok;
  if (packed_select != 0) {
    // Packed [N/16, K/16, 16, 16] layout precondition: rows and cols are
    // positive multiples of 16.
    loom::assume(loom::predicate::range(rows, 16, 1048576));
    loom::assume(loom::predicate::multiple_of(rows, 16));
    loom::assume(loom::predicate::range(cols, 16, 1048576));
    loom::assume(loom::predicate::multiple_of(cols, 16));
    linear_vec_packed_dynamic(rows, cols, has_bias, epilogue, input, weight,
                              bias, aux, output, tokens);
  } else if ((cols % Index{8}) == Index{0}) {
    linear_vec_dynamic(rows, cols, has_bias, epilogue, input, weight, bias,
                       aux, output, tokens);
  } else {
    linear_scalar_dynamic(rows, cols, has_bias, epilogue, input, weight, bias,
                          aux, output, tokens);
  }
}

[[loom::inline]] void publish_subtile_4w(
    Float8 acc, Index tokens, Index rows, Index has_bias, Index epilogue,
    Index t_start, Index r_start, Index w_row_off, Index lane,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::view<loom::type::shape<64, 16>, float> scratch,
    loom::type::view<loom::type::shape<loom::type::dynamic,
                                       loom::type::dynamic>, BFloat> ov) {
  if (t_start < tokens) {
    Index shape16 = Index{16};
    auto tile_shape =
        loom::vector::fragment::shape<Index, Index>{shape16, shape16};
    auto bv = loom::buffer::view<loom::type::dynamic>(
        loom::buffer::cast<const BFloat>(bias), loom::type::indices{rows});
    auto rv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
        loom::buffer::cast<const BFloat>(aux),
        loom::type::indices{tokens, rows});
    loom::vector::fragment::store<loom::vector::fragment::role::result>(
        acc, scratch, loom::type::indices{w_row_off, Index{0}}, tile_shape);
    lds_wave_fence();
    for (Index idx = lane; idx < Index{256}; idx = idx + Index{32}) {
      Index r = idx / Index{16};
      Index c = idx % Index{16};
      Index token = t_start + r;
      if (token < tokens) {
        loom::assume(loom::predicate::lt(token, tokens));
        Index col = r_start + c;
        loom::assume(loom::predicate::lt(col, rows));
        Index sr = w_row_off + r;
        loom::assume(loom::predicate::range(sr, 0, 63));
        loom::assume(loom::predicate::range(c, 0, 15));
        float val = loom::view::load(scratch, sr, c);
        float bval = (has_bias != Index{0})
                         ? static_cast<float>(loom::view::load(bv, col))
                         : 0.0f;
        float aval = linear_load_aux(epilogue, token, col, rv);
        loom::view::store(
            linear_epilogue_dynamic(has_bias, epilogue, val, bval, aval), ov,
            token, col);
      }
    }
    lds_wave_fence();
  }
}

// 4-wave (128-thread) coalesced LDS-tiled WMMA GEMM for unpacked [N, K] BF16
// weights: stages both A and B via 128-bit BFloat8 global loads into
// bank-conflict-free LDS (stride 72), aliases the 4 KiB float epilogue
// scratch, uses explicit LDS-only workgroup barriers (zero L0/L1 invalidations),
// and traverses tiles N-major so concurrent M-tiles share weights in L2/MALL.
template <long long kBM, long long kBN, bool kNMajor>
[[loom::inline]] void wmma_lds_wg128(
    Index rows, Index cols, Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  loom::assume(loom::predicate::range(rows, kBN, 1048576));
  loom::assume(loom::predicate::multiple_of(rows, kBN));
  loom::assume(loom::predicate::range(cols, 64, 1048576));
  loom::assume(loom::predicate::multiple_of(cols, 64));
  loom::assume(loom::predicate::range(tokens, 1, 65536));

  constexpr long long kBK = 64;
  constexpr long long kStride = 72;
  constexpr long long kAElems = kBM * kStride;
  constexpr long long kBElems = kBN * kStride;
  constexpr long long kRawBF16 = kAElems + kBElems;
  constexpr long long kLdsBF16 = (kRawBF16 > 2048) ? kRawBF16 : 2048;
  constexpr int kALoads = static_cast<int>(kBM / 16);
  constexpr int kBLoads = static_cast<int>(kBN / 16);
  constexpr long long kWavesM = (kBM == 16) ? 1 : ((kBN == 16) ? 4 : 2);
  constexpr long long kWavesN = 4 / kWavesM;
  constexpr long long kWaveM = kBM / kWavesM;
  constexpr long long kWaveN = kBN / kWavesN;

  auto iv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input, loom::type::indices{tokens, cols});
  auto wv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      weight, loom::type::indices{rows, cols});
  auto ov = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      output, loom::type::indices{tokens, rows});

  auto* lds_ptr =
      loom::buffer::alloca<BFloat, loom::memory_space::workgroup, 16>(
          Index{kLdsBF16});
  auto lds_buf = loom::buffer::root(lds_ptr);
  auto a_store = loom::buffer::view<kBM, kStride>(lds_buf, Offset{0}, {});
  auto b_store = loom::buffer::view<kBN, kStride>(
      lds_buf, Offset{static_cast<unsigned long long>(kAElems * 2)}, {});
  auto a_frag_layout =
      loom::encoding::layout::strided(static_cast<unsigned>(kStride), 1u);
  auto a_frag_view =
      loom::buffer::view<kBM, kBK>(lds_buf, Offset{0}, {}, a_frag_layout);
  auto b_frag_layout =
      loom::encoding::layout::strided(1u, static_cast<unsigned>(kStride));
  auto b_frag_view = loom::buffer::view<kBK, kBN>(
      lds_buf, Offset{static_cast<unsigned long long>(kAElems * 2)}, {},
      b_frag_layout);
  auto scratch = loom::buffer::view<64, 16>(
      loom::buffer::cast<float>(lds_buf), Offset{0}, {});

  Index tid = static_cast<Index>(loom::kernel::workitem::id.x);
  Index wave = static_cast<Index>(loom::kernel::subgroup::id());
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index w_row_off = wave * Index{16};
  Index wm = (wave / Index{kWavesN}) * Index{kWaveM};
  Index wn = (wave % Index{kWavesN}) * Index{kWaveN};
  loom::assume(loom::predicate::range(wave, 0, 3));
  loom::assume(loom::predicate::range(lane, 0, 31));
  loom::assume(loom::predicate::range(w_row_off, 0, 48));
  loom::assume(loom::predicate::range(wm, 0, kBM - 16));
  loom::assume(loom::predicate::range(wn, 0, kBN - 16));

  Index load_r = tid / Index{8};
  Index load_c = (tid % Index{8}) * Index{8};
  loom::assume(loom::predicate::range(load_r, 0, 15));
  loom::assume(loom::predicate::range(load_c, 0, 56));

  Index m_tiles = (tokens + Index{kBM - 1}) / Index{kBM};
  Index n_tiles = rows / Index{kBN};
  Index total = m_tiles * n_tiles;
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index shape16 = Index{16};
  Index tok_last = tokens - Index{1};
  Index col_vec_max = cols - Index{8};
  Index row_last_bn = rows - Index{kBN};
  auto tile_shape =
      loom::vector::fragment::shape<Index, Index>{shape16, shape16};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  Index k_steps = cols / Index{kBK};

  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index n_tile = Index{0};
    Index m_tile = Index{0};
    if constexpr (kNMajor) {
      m_tile = task % m_tiles;
      n_tile = task / m_tiles;
    } else {
      n_tile = task % n_tiles;
      m_tile = task / n_tiles;
    }
    Index row_base = n_tile * Index{kBN};
    Index tok_base = m_tile * Index{kBM};
    loom::assume(loom::predicate::range(row_base, 0, row_last_bn));

    auto acc00 = loom::vector::fragment::attach<
        loom::vector::fragment::role::init>(zero, tile_shape);
    auto acc01 = loom::vector::fragment::attach<
        loom::vector::fragment::role::init>(zero, tile_shape);
    auto acc10 = loom::vector::fragment::attach<
        loom::vector::fragment::role::init>(zero, tile_shape);
    auto acc11 = loom::vector::fragment::attach<
        loom::vector::fragment::role::init>(zero, tile_shape);

    int k_n = loom::index::cast<int>(k_steps);
    for (int ks = 0; ks < k_n; ++ks) {
      Index k = loom::index::cast(ks) * Index{kBK};
      Index kc = k + load_c;
      loom::assume(loom::predicate::range(kc, 0, col_vec_max));

      [[loom::unroll]] for (int s = 0; s < kALoads; ++s) {
        Index r_loc = Index{s * 16} + load_r;
        Index m_glb = loom::index::min(tok_base + r_loc, tok_last);
        loom::assume(loom::predicate::lt(m_glb, tokens));
        loom::assume(loom::predicate::range(r_loc, 0, kBM - 1));
        loom::vector::store(
            loom::vector::load<BFloat8>(iv, loom::type::indices{m_glb, kc}),
            a_store, loom::type::indices{r_loc, load_c});
      }
      [[loom::unroll]] for (int s = 0; s < kBLoads; ++s) {
        Index r_loc = Index{s * 16} + load_r;
        Index n_glb = row_base + r_loc;
        loom::assume(loom::predicate::lt(n_glb, rows));
        loom::assume(loom::predicate::range(r_loc, 0, kBN - 1));
        loom::vector::store(
            loom::vector::load<BFloat8>(wv, loom::type::indices{n_glb, kc}),
            b_store, loom::type::indices{r_loc, load_c});
      }
      lds_wg_barrier();

      [[loom::unroll]] for (int kk_i = 0; kk_i < 4; ++kk_i) {
        Index kk = Index{kk_i * 16};
        auto lhs0 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            a_frag_view, loom::type::indices{wm, kk}, tile_shape);
        auto rhs0 = loom::vector::fragment::load<
            loom::vector::fragment::role::rhs, BFloat16>(
            b_frag_view, loom::type::indices{kk, wn}, tile_shape);
        acc00 = loom::vector::mma(lhs0, rhs0, acc00);
        if constexpr (kWaveN >= 32) {
          auto rhs1 = loom::vector::fragment::load<
              loom::vector::fragment::role::rhs, BFloat16>(
              b_frag_view, loom::type::indices{kk, wn + shape16}, tile_shape);
          acc01 = loom::vector::mma(lhs0, rhs1, acc01);
        }
        if constexpr (kWaveM >= 32) {
          auto lhs1 = loom::vector::fragment::load<
              loom::vector::fragment::role::lhs, BFloat16>(
              a_frag_view, loom::type::indices{wm + shape16, kk}, tile_shape);
          acc10 = loom::vector::mma(lhs1, rhs0, acc10);
          if constexpr (kWaveN >= 32) {
            auto rhs1 = loom::vector::fragment::load<
                loom::vector::fragment::role::rhs, BFloat16>(
                b_frag_view, loom::type::indices{kk, wn + shape16},
                tile_shape);
            acc11 = loom::vector::mma(lhs1, rhs1, acc11);
          }
        }
      }
      lds_wg_barrier();
    }

    publish_subtile_4w(acc00, tokens, rows, has_bias, epilogue, tok_base + wm,
                       row_base + wn, w_row_off, lane, bias, aux, scratch, ov);
    if constexpr (kWaveM >= 32) {
      publish_subtile_4w(acc10, tokens, rows, has_bias, epilogue,
                         tok_base + wm + shape16, row_base + wn, w_row_off,
                         lane, bias, aux, scratch, ov);
    }
    if constexpr (kWaveN >= 32) {
      publish_subtile_4w(acc01, tokens, rows, has_bias, epilogue,
                         tok_base + wm, row_base + wn + shape16, w_row_off,
                         lane, bias, aux, scratch, ov);
      if constexpr (kWaveM >= 32) {
        publish_subtile_4w(acc11, tokens, rows, has_bias, epilogue,
                           tok_base + wm + shape16, row_base + wn + shape16,
                           w_row_off, lane, bias, aux, scratch, ov);
      }
    }
    lds_wg_barrier();
  }
}

// 4-wave workgroup split-K WMMA GEMM over load-time packed [N/16, K/16, 16, 16]
// BF16 weights: zero LDS and zero barriers inside the K-loop; each wave streams
// contiguous 512-byte RHS weight tiles, then reduces once in 4 KiB LDS scratch.
template <int KSplit>
[[loom::inline]] void publish_splitk_tile(
    Float8 acc, Index tokens, Index rows, Index has_bias, Index epilogue,
    Index t_begin, Index origin, Index row_base, Index wid, Index tid,
    Index wg_size,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::view<loom::type::shape<KSplit * 16, 16>, float> scratch_2d,
    loom::type::view<loom::type::shape<loom::type::dynamic,
                                       loom::type::dynamic>, BFloat> ov) {
  Index shape16 = Index{16};
  auto tile_shape =
      loom::vector::fragment::shape<Index, Index>{shape16, shape16};
  auto bv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(bias), loom::type::indices{rows});
  auto rv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      loom::buffer::cast<const BFloat>(aux), loom::type::indices{tokens, rows});
  loom::vector::fragment::store<loom::vector::fragment::role::result>(
      acc, scratch_2d, loom::type::indices{wid * shape16, Index{0}},
      tile_shape);
  if constexpr (KSplit == 1) {
    lds_wave_fence();
  } else {
    lds_wg_barrier();
  }
  for (Index idx = tid; idx < Index{256}; idx = idx + wg_size) {
    Index r = idx / shape16;
    Index c = idx % shape16;
    Index token = origin + r;
    if (token < tokens && token >= t_begin) {
      loom::assume(loom::predicate::lt(token, tokens));
      Index row = row_base + c;
      loom::assume(loom::predicate::lt(row, rows));
      float val = loom::view::load(scratch_2d, r, c);
      if constexpr (KSplit >= 2) {
        val = val + loom::view::load(scratch_2d, Index{16} + r, c);
      }
      if constexpr (KSplit >= 4) {
        val = val + loom::view::load(scratch_2d, Index{32} + r, c);
        val = val + loom::view::load(scratch_2d, Index{48} + r, c);
      }
      float b = (has_bias != Index{0})
                    ? static_cast<float>(loom::view::load(bv, row))
                    : 0.0f;
      float a = linear_load_aux(epilogue, token, row, rv);
      loom::view::store(
          linear_epilogue_dynamic(has_bias, epilogue, val, b, a), ov, token,
          row);
    }
  }
  if constexpr (KSplit == 1) {
    lds_wave_fence();
  } else {
    lds_wg_barrier();
  }
}

// 4-wave packed split-K WMMA GEMM: zero LDS and zero barriers inside the K-loop.
// Precondition: when 2 <= tokens < 16, callers must provide at least 16 allocated
// input rows (padded = max(tokens, 16) rows, >= 16 * cols * sizeof(BFloat) bytes)
// because the 16-row LHS WMMA fragment load reads rows 0..15. Output writes and
// aux reads are masked to token < tokens so padded rows are never published.
template <int MTiles, int KSplit>
[[loom::inline]] void wmma_packed_splitk(
    Index rows, Index cols, Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> packed_weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  static_assert(MTiles >= 1 && MTiles <= 4);
  static_assert(KSplit == 1 || KSplit == 2 || KSplit == 4);
  loom::assume(loom::predicate::range(rows, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(rows, 16));
  loom::assume(loom::predicate::range(cols, 16 * KSplit, 1048576));
  loom::assume(loom::predicate::multiple_of(cols, 16 * KSplit));
  loom::assume(loom::predicate::range(tokens, 1, 65536));

  Index padded = loom::index::max(tokens, Index{16});
  Index n_tiles = rows / Index{16};
  Index k_tiles = cols / Index{16};
  Index m_tiles = (tokens + Index{MTiles * 16 - 1}) / Index{MTiles * 16};
  Index total = m_tiles * n_tiles;

  auto iv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input, loom::type::indices{padded, cols});
  Index total_w_rows = n_tiles * k_tiles * Index{16};
  auto w_layout = loom::encoding::layout::strided(1u, 16u);
  auto wv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      packed_weight, loom::type::indices{Index{16}, total_w_rows}, w_layout);
  auto ov = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      output, loom::type::indices{tokens, rows});

  auto* scratch_ptr =
      loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(
          Index{KSplit * 256});
  auto scratch_2d = loom::buffer::view<KSplit * 16, 16>(scratch_ptr, {});

  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  Index tid = static_cast<Index>(loom::kernel::workitem::id.x);
  Index wg_size = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index shape16 = Index{16};
  auto tile_shape =
      loom::vector::fragment::shape<Index, Index>{shape16, shape16};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  Index last_start = padded - Index{16};
  Index w_row_last = total_w_rows - shape16;
  Index k_last = cols - shape16;
  Index k_step_tiles = Index{KSplit};

  Index total_last = total - Index{1};
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::range(task, 0, total_last));
    Index m_group = task % m_tiles;
    Index n_tile = task / m_tiles;
    Index row_base = n_tile * shape16;
    Index tok_base = m_group * Index{MTiles * 16};
    Index w_n_base = n_tile * k_tiles * shape16;

    Index o0 = loom::index::min(tok_base, last_start);
    Index o1 = loom::index::min(tok_base + Index{16}, last_start);
    Index o2 = loom::index::min(tok_base + Index{32}, last_start);
    Index o3 = loom::index::min(tok_base + Index{48}, last_start);
    loom::assume(loom::predicate::range(o0, 0, last_start));
    loom::assume(loom::predicate::range(o1, 0, last_start));
    loom::assume(loom::predicate::range(o2, 0, last_start));
    loom::assume(loom::predicate::range(o3, 0, last_start));

    auto acc0 = loom::vector::fragment::attach<
        loom::vector::fragment::role::init>(zero, tile_shape);
    auto acc1 = loom::vector::fragment::attach<
        loom::vector::fragment::role::init>(zero, tile_shape);
    auto acc2 = loom::vector::fragment::attach<
        loom::vector::fragment::role::init>(zero, tile_shape);
    auto acc3 = loom::vector::fragment::attach<
        loom::vector::fragment::role::init>(zero, tile_shape);

    for (Index kt = wid; kt < k_tiles; kt = kt + k_step_tiles) {
      Index k = kt * shape16;
      Index w_row_off = w_n_base + kt * shape16;
      loom::assume(loom::predicate::range(k, 0, k_last));
      loom::assume(loom::predicate::range(w_row_off, 0, w_row_last));
      auto rhs = loom::vector::fragment::load<
          loom::vector::fragment::role::rhs, BFloat16>(
          wv, loom::type::indices{Index{0}, w_row_off}, tile_shape);
      auto lhs0 = loom::vector::fragment::load<
          loom::vector::fragment::role::lhs, BFloat16>(
          iv, loom::type::indices{o0, k}, tile_shape);
      acc0 = loom::vector::mma(lhs0, rhs, acc0);
      if constexpr (MTiles >= 2) {
        auto lhs1 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{o1, k}, tile_shape);
        acc1 = loom::vector::mma(lhs1, rhs, acc1);
      }
      if constexpr (MTiles >= 3) {
        auto lhs2 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{o2, k}, tile_shape);
        acc2 = loom::vector::mma(lhs2, rhs, acc2);
      }
      if constexpr (MTiles >= 4) {
        auto lhs3 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            iv, loom::type::indices{o3, k}, tile_shape);
        acc3 = loom::vector::mma(lhs3, rhs, acc3);
      }
    }

    publish_splitk_tile<KSplit>(acc0, tokens, rows, has_bias, epilogue,
                                tok_base, o0, row_base, wid, tid, wg_size, bias,
                                aux, scratch_2d, ov);
    if constexpr (MTiles >= 2) {
      Index w1 = tok_base + Index{16};
      if (w1 < tokens) {
        publish_splitk_tile<KSplit>(acc1, tokens, rows, has_bias, epilogue, w1,
                                    o1, row_base, wid, tid, wg_size, bias, aux,
                                    scratch_2d, ov);
      }
    }
    if constexpr (MTiles >= 3) {
      Index w2 = tok_base + Index{32};
      if (w2 < tokens) {
        publish_splitk_tile<KSplit>(acc2, tokens, rows, has_bias, epilogue, w2,
                                    o2, row_base, wid, tid, wg_size, bias, aux,
                                    scratch_2d, ov);
      }
    }
    if constexpr (MTiles >= 4) {
      Index w3 = tok_base + Index{48};
      if (w3 < tokens) {
        publish_splitk_tile<KSplit>(acc3, tokens, rows, has_bias, epilogue, w3,
                                    o3, row_base, wid, tid, wg_size, bias, aux,
                                    scratch_2d, ov);
      }
    }
  }
}

// 4-wave hybrid packed WMMA GEMM for longer sequences (M > 64): stages A
// (64x64 BF16, 9 KiB LDS, bank-conflict-free stride 72) and streams packed B
// directly from global/L2 without staging B in LDS.
template <int kBN>
[[loom::inline]] void wmma_packed_ldsA(
    Index rows, Index cols, Index has_bias, Index epilogue,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> packed_weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  static_assert(kBN == 32 || kBN == 64);
  constexpr int kBM = 64;
  constexpr int kBK = 64;
  constexpr int kStride = 72;
  constexpr int kWaveN = (kBN == 32) ? 16 : 32;
  loom::assume(loom::predicate::range(rows, kBN, 1048576));
  loom::assume(loom::predicate::multiple_of(rows, kBN));
  loom::assume(loom::predicate::range(cols, 64, 1048576));
  loom::assume(loom::predicate::multiple_of(cols, 64));
  loom::assume(loom::predicate::range(tokens, 1, 65536));

  Index n_tiles_16 = rows / Index{16};
  Index k_tiles_16 = cols / Index{16};
  Index m_blocks = (tokens + Index{kBM - 1}) / Index{kBM};
  Index n_blocks = rows / Index{kBN};
  Index total = m_blocks * n_blocks;

  auto iv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      input, loom::type::indices{tokens, cols});
  Index total_w_rows = n_tiles_16 * k_tiles_16 * Index{16};
  auto w_layout = loom::encoding::layout::strided(1u, 16u);
  auto wv = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      packed_weight, loom::type::indices{Index{16}, total_w_rows}, w_layout);
  auto ov = loom::buffer::view<loom::type::dynamic, loom::type::dynamic>(
      output, loom::type::indices{tokens, rows});

  auto* lds_raw =
      loom::buffer::alloca<BFloat, loom::memory_space::workgroup, 16>(
          Index{kBM * kStride});
  auto lds_buf = loom::buffer::root(lds_raw);
  auto a_store = loom::buffer::view<kBM, kStride>(lds_buf, Offset{0}, {});
  auto a_frag_layout =
      loom::encoding::layout::strided(static_cast<unsigned>(kStride), 1u);
  auto a_frag =
      loom::buffer::view<kBM, kBK>(lds_buf, Offset{0}, {}, a_frag_layout);
  auto scratch = loom::buffer::view<64, 16>(
      loom::buffer::cast<float>(lds_buf), Offset{0}, {});

  Index tid = static_cast<Index>(loom::kernel::workitem::id.x);
  Index wid = static_cast<Index>(loom::kernel::subgroup::id());
  Index lane = static_cast<Index>(loom::kernel::subgroup::lane_id());
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index shape16 = Index{16};
  auto tile_shape =
      loom::vector::fragment::shape<Index, Index>{shape16, shape16};
  Float8 zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  Index wm = (wid / Index{2}) * Index{32};
  Index wn_16 = (wid % Index{2}) * Index{kWaveN / 16};
  Index w_row_off = wid * shape16;
  Index a_c = (tid % Index{8}) * Index{8};
  Index a_r0 = tid / Index{8};
  Index tok_last = tokens - Index{1};
  Index col_vec_max = cols - Index{8};
  Index w_row_last = total_w_rows - shape16;
  loom::assume(loom::predicate::range(wid, 0, 3));
  loom::assume(loom::predicate::range(lane, 0, 31));
  loom::assume(loom::predicate::range(w_row_off, 0, 48));
  loom::assume(loom::predicate::range(a_r0, 0, 15));
  loom::assume(loom::predicate::range(a_c, 0, 56));

  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index m_blk = task % m_blocks;
    Index n_blk = task / m_blocks;
    Index tok_base = m_blk * Index{kBM};
    Index n_tile_base = n_blk * Index{kBN / 16} + wn_16;
    Index row_base = n_tile_base * shape16;

    auto acc00 = loom::vector::fragment::attach<
        loom::vector::fragment::role::init>(zero, tile_shape);
    auto acc10 = loom::vector::fragment::attach<
        loom::vector::fragment::role::init>(zero, tile_shape);
    auto acc01 = loom::vector::fragment::attach<
        loom::vector::fragment::role::init>(zero, tile_shape);
    auto acc11 = loom::vector::fragment::attach<
        loom::vector::fragment::role::init>(zero, tile_shape);

    int k_steps = loom::index::cast<int>(cols / Index{kBK});
    for (int ki = 0; ki < k_steps; ++ki) {
      Index k = loom::index::cast(ki) * Index{kBK};
      Index kc = k + a_c;
      loom::assume(loom::predicate::range(kc, 0, col_vec_max));
      [[loom::unroll]] for (int p = 0; p < 4; ++p) {
        Index r = a_r0 + Index{p * 16};
        Index tok = loom::index::min(tok_base + r, tok_last);
        loom::assume(loom::predicate::lt(tok, tokens));
        loom::assume(loom::predicate::range(r, 0, kBM - 1));
        BFloat8 v =
            loom::vector::load<BFloat8>(iv, loom::type::indices{tok, kc});
        loom::vector::store(v, a_store, loom::type::indices{r, a_c});
      }
      lds_wg_barrier();

      Index kt0 = k / shape16;
      [[loom::unroll]] for (int ks = 0; ks < 4; ++ks) {
        Index kk = Index{ks * 16};
        Index kt = kt0 + Index{ks};
        auto lhs0 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            a_frag, loom::type::indices{wm, kk}, tile_shape);
        auto lhs1 = loom::vector::fragment::load<
            loom::vector::fragment::role::lhs, BFloat16>(
            a_frag, loom::type::indices{wm + shape16, kk}, tile_shape);
        Index w_off0 = (n_tile_base * k_tiles_16 + kt) * shape16;
        loom::assume(loom::predicate::range(w_off0, 0, w_row_last));
        auto rhs0 = loom::vector::fragment::load<
            loom::vector::fragment::role::rhs, BFloat16>(
            wv, loom::type::indices{Index{0}, w_off0}, tile_shape);
        acc00 = loom::vector::mma(lhs0, rhs0, acc00);
        acc10 = loom::vector::mma(lhs1, rhs0, acc10);
        if constexpr (kWaveN == 32) {
          Index w_off1 = ((n_tile_base + Index{1}) * k_tiles_16 + kt) * shape16;
          loom::assume(loom::predicate::range(w_off1, 0, w_row_last));
          auto rhs1 = loom::vector::fragment::load<
              loom::vector::fragment::role::rhs, BFloat16>(
              wv, loom::type::indices{Index{0}, w_off1}, tile_shape);
          acc01 = loom::vector::mma(lhs0, rhs1, acc01);
          acc11 = loom::vector::mma(lhs1, rhs1, acc11);
        }
      }
      lds_wg_barrier();
    }

    publish_subtile_4w(acc00, tokens, rows, has_bias, epilogue, tok_base + wm,
                       row_base, w_row_off, lane, bias, aux, scratch, ov);
    publish_subtile_4w(acc10, tokens, rows, has_bias, epilogue,
                       tok_base + wm + shape16, row_base, w_row_off, lane, bias,
                       aux, scratch, ov);
    if constexpr (kWaveN == 32) {
      publish_subtile_4w(acc01, tokens, rows, has_bias, epilogue,
                         tok_base + wm, row_base + shape16, w_row_off, lane,
                         bias, aux, scratch, ov);
      publish_subtile_4w(acc11, tokens, rows, has_bias, epilogue,
                         tok_base + wm + shape16, row_base + shape16,
                         w_row_off, lane, bias, aux, scratch, ov);
    }
    lds_wg_barrier();
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(granite_linear_tile)
[[loom::target(granite_gfx11_target), loom::priority(20)]]
void granite_linear_tile_wave32_unpacked(
    Index rows, Index cols, Index has_bias, Index epilogue, Index wmma_ok,
    int packed_select,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens)
    [[loom::where(loom::target::subgroup::size() == 32u &&
                  packed_select == 0)]] {
  loom::assume(loom::predicate::range(cols, 1, 1048576));
  if (wmma_ok == Index{0}) {
    if (cols >= Index{8} && (cols % Index{8}) == Index{0}) {
      linear_vec_dynamic(rows, cols, has_bias, epilogue, input, weight, bias,
                         aux, output, tokens);
    } else {
      linear_scalar_dynamic(rows, cols, has_bias, epilogue, input, weight, bias,
                            aux, output, tokens);
    }
  } else {
    wmma_lds_wg128<64, 16, true>(rows, cols, has_bias, epilogue, input, weight,
                                 bias, aux, output, tokens);
  }
}

// Packed [N/16, K/16, 16, 16] gfx11 providers:
// Layout invariant: packed weights structurally require rows >= 16, cols >= 16,
// and both divisible by 16 (enforced by static_assert in linear_body and
// pack_nk16x16_body). wmma_ok therefore gates only on cols >= 64 &&
// (cols % 64) == 0; non-WMMA packed shapes (e.g. cols == 32) route cleanly to
// linear_vec_packed_dynamic, and rows not divisible by 32/64 fall back to
// wmma_packed_splitk<4, 4>.
LOOM_DEVICE LOOM_TEMPLATE_DEF(granite_linear_tile)
[[loom::target(granite_gfx11_target), loom::priority(20)]]
void granite_linear_tile_wave32_packed_sk(
    Index rows, Index cols, Index has_bias, Index epilogue, Index wmma_ok,
    int packed_select,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens)
    [[loom::where(loom::target::subgroup::size() == 32u &&
                  packed_select == 1)]] {
  loom::assume(loom::predicate::range(rows, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(rows, 16));
  loom::assume(loom::predicate::range(cols, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(cols, 16));
  if (wmma_ok == Index{0}) {
    linear_vec_packed_dynamic(rows, cols, has_bias, epilogue, input, weight,
                              bias, aux, output, tokens);
    return;
  }
  if (tokens <= Index{16}) {
    wmma_packed_splitk<1, 4>(rows, cols, has_bias, epilogue, input, weight,
                             bias, aux, output, tokens);
  } else if (tokens <= Index{32}) {
    wmma_packed_splitk<2, 4>(rows, cols, has_bias, epilogue, input, weight,
                             bias, aux, output, tokens);
  } else if (tokens <= Index{48}) {
    wmma_packed_splitk<3, 4>(rows, cols, has_bias, epilogue, input, weight,
                             bias, aux, output, tokens);
  } else {
    wmma_packed_splitk<4, 4>(rows, cols, has_bias, epilogue, input, weight,
                             bias, aux, output, tokens);
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(granite_linear_tile)
[[loom::target(granite_gfx11_target), loom::priority(20)]]
void granite_linear_tile_wave32_packed_lds32(
    Index rows, Index cols, Index has_bias, Index epilogue, Index wmma_ok,
    int packed_select,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens)
    [[loom::where(loom::target::subgroup::size() == 32u &&
                  packed_select == 2)]] {
  loom::assume(loom::predicate::range(rows, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(rows, 16));
  loom::assume(loom::predicate::range(cols, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(cols, 16));
  if (wmma_ok == Index{0}) {
    linear_vec_packed_dynamic(rows, cols, has_bias, epilogue, input, weight,
                              bias, aux, output, tokens);
    return;
  }
  if (tokens <= Index{16}) {
    wmma_packed_splitk<1, 4>(rows, cols, has_bias, epilogue, input, weight,
                             bias, aux, output, tokens);
  } else if (tokens <= Index{32}) {
    wmma_packed_splitk<2, 4>(rows, cols, has_bias, epilogue, input, weight,
                             bias, aux, output, tokens);
  } else if (tokens <= Index{48}) {
    wmma_packed_splitk<3, 4>(rows, cols, has_bias, epilogue, input, weight,
                             bias, aux, output, tokens);
  } else if (tokens <= Index{64}) {
    wmma_packed_splitk<4, 4>(rows, cols, has_bias, epilogue, input, weight,
                             bias, aux, output, tokens);
  } else if ((rows % Index{32}) != Index{0}) {
    wmma_packed_splitk<4, 4>(rows, cols, has_bias, epilogue, input, weight,
                             bias, aux, output, tokens);
  } else {
    wmma_packed_ldsA<32>(rows, cols, has_bias, epilogue, input, weight, bias,
                         aux, output, tokens);
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(granite_linear_tile)
[[loom::target(granite_gfx11_target), loom::priority(20)]]
void granite_linear_tile_wave32_packed_lds64(
    Index rows, Index cols, Index has_bias, Index epilogue, Index wmma_ok,
    int packed_select,
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens)
    [[loom::where(loom::target::subgroup::size() == 32u &&
                  packed_select == 3)]] {
  loom::assume(loom::predicate::range(rows, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(rows, 16));
  loom::assume(loom::predicate::range(cols, 16, 1048576));
  loom::assume(loom::predicate::multiple_of(cols, 16));
  if (wmma_ok == Index{0}) {
    linear_vec_packed_dynamic(rows, cols, has_bias, epilogue, input, weight,
                              bias, aux, output, tokens);
    return;
  }
  if (tokens <= Index{16}) {
    wmma_packed_splitk<1, 4>(rows, cols, has_bias, epilogue, input, weight,
                             bias, aux, output, tokens);
  } else if (tokens <= Index{32}) {
    wmma_packed_splitk<2, 4>(rows, cols, has_bias, epilogue, input, weight,
                             bias, aux, output, tokens);
  } else if (tokens <= Index{48}) {
    wmma_packed_splitk<3, 4>(rows, cols, has_bias, epilogue, input, weight,
                             bias, aux, output, tokens);
  } else if (tokens <= Index{64}) {
    wmma_packed_splitk<4, 4>(rows, cols, has_bias, epilogue, input, weight,
                             bias, aux, output, tokens);
  } else if ((rows % Index{64}) != Index{0}) {
    wmma_packed_splitk<4, 4>(rows, cols, has_bias, epilogue, input, weight,
                             bias, aux, output, tokens);
  } else {
    wmma_packed_ldsA<64>(rows, cols, has_bias, epilogue, input, weight, bias,
                         aux, output, tokens);
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue, bool Packed = false>
[[loom::inline]] void linear_body(loom::type::buffer<const BFloat> input,
                                  loom::type::buffer<const BFloat> weight,
                                  loom::type::buffer<const BFloat> bias,
                                  loom::type::buffer<const BFloat> aux,
                                  loom::type::buffer<BFloat> output,
                                  Index tokens) {
  static_assert(!Packed || ((static_cast<long long>(RowsN) >= 16) &&
                            ((static_cast<long long>(RowsN) % 16) == 0) &&
                            (static_cast<long long>(ColsN) >= 16) &&
                            ((static_cast<long long>(ColsN) % 16) == 0)),
                "Packed [N/16, K/16, 16, 16] linear requires RowsN and ColsN "
                "to be positive multiples of 16");
  constexpr Index kRows = Index{static_cast<long long>(RowsN)};
  constexpr Index kCols = Index{static_cast<long long>(ColsN)};
  // Packed entrypoints structurally satisfy rows,cols % 16 == 0, so wmma_ok
  // only gates on cols >= 64 && cols % 64 == 0. Unpacked entrypoints keep the
  // rows % 16 == 0 gate so odd-row shapes (e.g. rows=17) route to
  // linear_vec_dynamic (when cols % 8 == 0) or linear_scalar_dynamic.
  constexpr bool kWmmaOk =
      Packed ? ((static_cast<long long>(ColsN) >= 64) &&
                ((static_cast<long long>(ColsN) % 64) == 0))
             : ((static_cast<long long>(RowsN) >= 16) &&
                (static_cast<long long>(ColsN) >= 64) &&
                ((static_cast<long long>(RowsN) % 16) == 0) &&
                ((static_cast<long long>(ColsN) % 64) == 0));
  if constexpr (Packed) {
    loom::assume(loom::predicate::range(kRows, 16, 1048576));
    loom::assume(loom::predicate::multiple_of(kRows, 16));
    loom::assume(loom::predicate::range(kCols, 16, 1048576));
    loom::assume(loom::predicate::multiple_of(kCols, 16));
  }
  loom::assume(loom::predicate::range(tokens, 1, 65536));
  Index num_tokens = tokens;
  if ((ColsN % 8) == 0 && num_tokens == Index{1}) {
    if constexpr (Packed) {
      linear_vec_packed_dynamic(kRows, kCols, HasBias ? Index{1} : Index{0},
                                Index{Epilogue}, input, weight, bias, aux,
                                output, num_tokens);
    } else {
      linear_vec_dynamic(kRows, kCols, HasBias ? Index{1} : Index{0},
                         Index{Epilogue}, input, weight, bias, aux, output,
                         num_tokens);
    }
  } else {
    constexpr int kPackedSelect =
        !Packed ? 0
        : ((RowsN == 16384 || (RowsN == 1024 && ColsN == 1024)) ? 3
           : ((RowsN == 4096) ? 2 : 1));
    loom::template_apply<granite_linear_tile>(
        kRows, kCols, HasBias ? Index{1} : Index{0}, Index{Epilogue},
        kWmmaOk ? Index{1} : Index{0}, kPackedSelect, input, weight, bias, aux,
        output, num_tokens);
  }
}

// --- Layer normalization -------------------------------------------------

template <loom::type::size_type DimN>
static loom::kernel::configuration config_layernorm(Index tokens) {
  (void)tokens;
  GRANITE_LAUNCH_1024();
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue>
static loom::kernel::configuration config_cmd_linear() {
  unsigned wg = loom::target::subgroup::size();
  constexpr bool kUseWg128 =
      (static_cast<long long>(RowsN) >= 16) &&
      ((static_cast<long long>(RowsN) % 16) == 0) &&
      (static_cast<long long>(ColsN) >= 64) &&
      ((static_cast<long long>(ColsN) % 64) == 0);
  unsigned width = (kUseWg128 && wg == 32u) ? 128u : wg;
  return {{1024u, 1u, 1u}, {width, 1u, 1u}};
}

template <loom::type::size_type DimN>
static loom::kernel::configuration config_cmd_layernorm() {
  GRANITE_LAUNCH_1024();
}

template <loom::type::size_type DimN>
[[loom::inline]] void layernorm_body(loom::type::buffer<const BFloat> input,
                                     loom::type::buffer<const BFloat> weight,
                                     loom::type::buffer<const BFloat> bias,
                                     loom::type::buffer<BFloat> output,
                                     Index tokens) {
  constexpr Index kDim = Index{static_cast<long long>(DimN)};
  constexpr long long kDimMax = static_cast<long long>(DimN) - 1;
  loom::assume(loom::predicate::range(tokens, 1, kMaxStackedFrames));
  auto iv = loom::buffer::view<loom::type::dynamic, DimN>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, DimN>(
      output, loom::type::indices{tokens});
  auto wv =
      loom::buffer::view<DimN>(loom::buffer::cast<const BFloat>(weight), {});
  auto bv =
      loom::buffer::view<DimN>(loom::buffer::cast<const BFloat>(bias), {});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  if constexpr ((static_cast<long long>(DimN) % 256) == 0) {
    constexpr long long kDimVecMax = static_cast<long long>(DimN) - 8;
    Index vec_step = lanes * Index{8};
    for (Index token = static_cast<Index>(loom::kernel::workgroup::id.x);
         token < tokens; token = token + task_stride) {
      loom::assume(loom::predicate::lt(token, tokens));
      Float8 sum8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (Index channel = lane * Index{8}; channel < kDim;
           channel = channel + vec_step) {
        loom::assume(loom::predicate::range(channel, 0, kDimVecMax));
        BFloat8 xv = loom::vector::load<BFloat8>(
            iv, loom::type::indices{token, channel});
        Float8 xf = loom::convert<Float8>(xv);
        sum8 = sum8 + xf;
      }
      float partial = loom::vector::reduce::addf(sum8, 0.0f);
      float total = loom::kernel::workgroup::reduce::addf(partial);
      float mean = total / static_cast<float>(DimN);
      Float8 mean_vec = mean;
      Float8 var8 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (Index channel = lane * Index{8}; channel < kDim;
           channel = channel + vec_step) {
        loom::assume(loom::predicate::range(channel, 0, kDimVecMax));
        BFloat8 xv = loom::vector::load<BFloat8>(
            iv, loom::type::indices{token, channel});
        Float8 diff = loom::convert<Float8>(xv) - mean_vec;
        var8 = loom::vector::fmaf(diff, diff, var8);
      }
      float var_partial = loom::vector::reduce::addf(var8, 0.0f);
      float var_sum = loom::kernel::workgroup::reduce::addf(var_partial);
      float var = var_sum / static_cast<float>(DimN);
      float inv =
          loom::scalar::approximate::rsqrtf(var + kLayerNormEps);
      Float8 inv_vec = inv;
      for (Index channel = lane * Index{8}; channel < kDim;
           channel = channel + vec_step) {
        loom::assume(loom::predicate::range(channel, 0, kDimVecMax));
        BFloat8 xv = loom::vector::load<BFloat8>(
            iv, loom::type::indices{token, channel});
        BFloat8 wraw =
            loom::vector::load<BFloat8>(wv, loom::type::indices{channel});
        BFloat8 braw =
            loom::vector::load<BFloat8>(bv, loom::type::indices{channel});
        Float8 centered = loom::convert<Float8>(xv) - mean_vec;
        Float8 scaled = centered * inv_vec;
        Float8 wf = loom::convert<Float8>(wraw);
        Float8 bf = loom::convert<Float8>(braw);
        Float8 y = loom::vector::fmaf(scaled, wf, bf);
        BFloat8 packed = loom::convert<BFloat8>(y);
        loom::vector::store(packed, ov, loom::type::indices{token, channel});
      }
    }
  } else {
    for (Index token = static_cast<Index>(loom::kernel::workgroup::id.x);
         token < tokens; token = token + task_stride) {
      loom::assume(loom::predicate::lt(token, tokens));
      float local_sum = 0.0f;
      for (Index d = lane; d < kDim; d = d + lanes) {
        loom::assume(loom::predicate::range(d, 0, kDimMax));
        local_sum = local_sum + static_cast<float>(loom::view::load(iv, token, d));
      }
      float total = loom::kernel::workgroup::reduce::addf(local_sum);
      float mean = total / static_cast<float>(DimN);
      float local_var = 0.0f;
      for (Index d = lane; d < kDim; d = d + lanes) {
        loom::assume(loom::predicate::range(d, 0, kDimMax));
        float x = static_cast<float>(loom::view::load(iv, token, d));
        float diff = x - mean;
        local_var = local_var + diff * diff;
      }
      float var_sum = loom::kernel::workgroup::reduce::addf(local_var);
      float var = var_sum / static_cast<float>(DimN);
      float inv = loom::scalar::approximate::rsqrtf(var + kLayerNormEps);
      for (Index d = lane; d < kDim; d = d + lanes) {
        loom::assume(loom::predicate::range(d, 0, kDimMax));
        float x = static_cast<float>(loom::view::load(iv, token, d));
        float w = static_cast<float>(loom::view::load(wv, d));
        float b = static_cast<float>(loom::view::load(bv, d));
        float y = (x - mean) * inv * w + b;
        loom::view::store(static_cast<BFloat>(y), ov, token, d);
      }
    }
  }
}

[[loom::kernel(config_layernorm<kHidden>),
  loom::symbol("granite_layernorm")]]
void granite_layernorm(loom::type::buffer<const BFloat> input,
                       loom::type::buffer<const BFloat> weight,
                       loom::type::buffer<const BFloat> bias,
                       loom::type::buffer<BFloat> output, Index tokens) {
  layernorm_body<kHidden>(input, weight, bias, output, tokens);
}

// --- Block relative-position attention ----------------------------------

[[loom::inline]] void attn_weights_body(
    loom::type::buffer<const BFloat> q, loom::type::buffer<const BFloat> k,
    loom::type::buffer<const BFloat> rel, loom::type::buffer<float> weights,
    Index tokens) {
  loom::assume(loom::predicate::range(tokens, 1, kMaxStackedFrames));
  auto qv = loom::buffer::view<loom::type::dynamic, kHidden>(
      q, loom::type::indices{tokens});
  auto kv = loom::buffer::view<loom::type::dynamic, kHidden>(
      k, loom::type::indices{tokens});
  auto rv = loom::buffer::view<kRelPosRows, kHeadDim>(rel, {});
  auto wv = loom::buffer::view<loom::type::dynamic, kHeads, kContextSize>(
      weights, loom::type::indices{tokens});
  Index total = tokens * Index{kHeads};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index token = task / Index{kHeads};
    Index head = task - token * Index{kHeads};
    loom::assume(loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::range(head, 0, kHeads - 1));
    Index block_start =
        (token / Index{kContextSize}) * Index{kContextSize};
    Index block_end = loom::index::min(
        block_start + Index{kContextSize}, tokens);
    Index len = block_end - block_start;
    Index local = token - block_start;
    loom::assume(loom::predicate::range(len, 1, kContextSize));
    Index head_base = head * Index{kHeadDim};
    for (Index idx = Index{0}; idx < len; idx = idx + Index{1}) {
      loom::assume(loom::predicate::range(idx, 0, kContextSize - 1));
      Index key = block_start + idx;
      loom::assume(loom::predicate::lt(key, tokens));
      Index rel_row = Index{kMaxPositionEmbeddings} + local - idx;
      loom::assume(loom::predicate::range(rel_row, 0, kRelPosRows - 1));
      float dot_k = 0.0f;
      float dot_r = 0.0f;
      for (Index d = lane; d < Index{kHeadDim}; d = d + lanes) {
        loom::assume(loom::predicate::range(d, 0, kHeadDim - 1));
        Index channel = head_base + d;
        float qval = static_cast<float>(loom::view::load(qv, token, channel));
        float kval = static_cast<float>(loom::view::load(kv, key, channel));
        float rval = static_cast<float>(loom::view::load(rv, rel_row, d));
        dot_k = dot_k + qval * kval;
        dot_r = dot_r + qval * rval;
      }
      float sum_k = loom::kernel::workgroup::reduce::addf(dot_k);
      float sum_r = loom::kernel::workgroup::reduce::addf(dot_r);
      if (lane == Index{0}) {
        loom::view::store((sum_k + sum_r) * kHeadScale, wv, token, head, idx);
      }
    }
    float local_max = -1.0e30f;
    for (Index idx = lane; idx < len; idx = idx + lanes) {
      loom::assume(loom::predicate::range(idx, 0, kContextSize - 1));
      float s = loom::view::load(wv, token, head, idx);
      local_max = s > local_max ? s : local_max;
    }
    float max_score = loom::kernel::workgroup::reduce::maxnumf(local_max);
    float local_sum = 0.0f;
    for (Index idx = lane; idx < len; idx = idx + lanes) {
      loom::assume(loom::predicate::range(idx, 0, kContextSize - 1));
      float s = loom::view::load(wv, token, head, idx);
      float e = loom::scalar::approximate::expf(s - max_score);
      loom::view::store(e, wv, token, head, idx);
      local_sum = local_sum + e;
    }
    float sum_exp = loom::kernel::workgroup::reduce::addf(local_sum);
    float inv_sum = 1.0f / sum_exp;
    for (Index idx = lane; idx < len; idx = idx + lanes) {
      loom::assume(loom::predicate::range(idx, 0, kContextSize - 1));
      float e = loom::view::load(wv, token, head, idx);
      loom::view::store(bf16_round(e * inv_sum), wv, token, head, idx);
    }
  }
}

[[loom::kernel(config_fbank), loom::symbol("granite_attn_weights")]]
void granite_attn_weights(loom::type::buffer<const BFloat> q,
                          loom::type::buffer<const BFloat> k,
                          loom::type::buffer<const BFloat> rel,
                          loom::type::buffer<float> weights, Index tokens) {
  attn_weights_body(q, k, rel, weights, tokens);
}

[[loom::inline]] void attn_values_body(
    loom::type::buffer<const float> weights,
    loom::type::buffer<const BFloat> v, loom::type::buffer<BFloat> output,
    Index tokens) {
  loom::assume(loom::predicate::range(tokens, 1, kMaxStackedFrames));
  auto wv = loom::buffer::view<loom::type::dynamic, kHeads, kContextSize>(
      loom::buffer::cast<const float>(weights), loom::type::indices{tokens});
  auto vv = loom::buffer::view<loom::type::dynamic, kHidden>(
      v, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, kHidden>(
      output, loom::type::indices{tokens});
  Index total = tokens * Index{kHeads};
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + task_stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index token = task / Index{kHeads};
    Index head = task - token * Index{kHeads};
    loom::assume(loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::range(head, 0, kHeads - 1));
    Index block_start =
        (token / Index{kContextSize}) * Index{kContextSize};
    Index block_end = loom::index::min(
        block_start + Index{kContextSize}, tokens);
    Index len = block_end - block_start;
    loom::assume(loom::predicate::range(len, 1, kContextSize));
    Index head_base = head * Index{kHeadDim};
    for (Index d = lane; d < Index{kHeadDim}; d = d + lanes) {
      loom::assume(loom::predicate::range(d, 0, kHeadDim - 1));
      Index channel = head_base + d;
      float acc = 0.0f;
      for (Index idx = Index{0}; idx < len; idx = idx + Index{1}) {
        loom::assume(loom::predicate::range(idx, 0, kContextSize - 1));
        Index key = block_start + idx;
        loom::assume(loom::predicate::lt(key, tokens));
        float p = loom::view::load(wv, token, head, idx);
        float vval = static_cast<float>(loom::view::load(vv, key, channel));
        acc = acc + p * vval;
      }
      loom::view::store(static_cast<BFloat>(bf16_round(acc)), ov, token,
                        channel);
    }
  }
}

[[loom::kernel(config_fbank), loom::symbol("granite_attn_values")]]
void granite_attn_values(loom::type::buffer<const float> weights,
                         loom::type::buffer<const BFloat> v,
                         loom::type::buffer<BFloat> output, Index tokens) {
  attn_values_body(weights, v, output, tokens);
}

// --- gfx11 fused block relative-position attention ----------------------
//
// A workgroup handles up to 4 query tokens of one head in the same 128-token
// block. Q stays in registers, probabilities live in a 2 KiB workgroup bank,
// and K/V are shared across the query tile; the global weights buffer is only
// used by the portable fallback oracle path.

[[loom::inline]] void attn_softmax_slice(
    loom::type::view<loom::type::shape<loom::type::dynamic>, float> probs,
    Index qt, Index len) {
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  float local_max = -1.0e30f;
  for (Index idx = lane; idx < len; idx = idx + lanes) {
    loom::assume(loom::predicate::range(idx, 0, 127));
    Index si = qt * Index{128} + idx;
    loom::assume(loom::predicate::range(si, 0, 511));
    float s = loom::view::load(probs, si);
    local_max = s > local_max ? s : local_max;
  }
  float max_score = loom::kernel::workgroup::reduce::maxnumf(local_max);
  float local_sum = 0.0f;
  for (Index idx = lane; idx < len; idx = idx + lanes) {
    loom::assume(loom::predicate::range(idx, 0, 127));
    Index si = qt * Index{128} + idx;
    loom::assume(loom::predicate::range(si, 0, 511));
    float s = loom::view::load(probs, si);
    float e = loom::scalar::approximate::expf(s - max_score);
    loom::view::store(e, probs, si);
    local_sum = local_sum + e;
  }
  float sum_exp = loom::kernel::workgroup::reduce::addf(local_sum);
  float inv_sum = 1.0f / sum_exp;
  for (Index idx = lane; idx < len; idx = idx + lanes) {
    loom::assume(loom::predicate::range(idx, 0, 127));
    Index si = qt * Index{128} + idx;
    loom::assume(loom::predicate::range(si, 0, 511));
    float e = loom::view::load(probs, si);
    loom::view::store(bf16_round(e * inv_sum), probs, si);
  }
}

[[loom::inline]] void attn_fused_body(
    loom::type::buffer<const BFloat> q,
    loom::type::buffer<const BFloat> k,
    loom::type::buffer<const BFloat> rel,
    loom::type::buffer<const BFloat> v,
    loom::type::buffer<BFloat> output, Index tokens) {
  loom::assume(loom::predicate::range(tokens, 1, kMaxStackedFrames));
  auto qv = loom::buffer::view<loom::type::dynamic, kHidden>(
      q, loom::type::indices{tokens});
  auto kv = loom::buffer::view<loom::type::dynamic, kHidden>(
      k, loom::type::indices{tokens});
  auto vv = loom::buffer::view<loom::type::dynamic, kHidden>(
      v, loom::type::indices{tokens});
  auto rv = loom::buffer::view<kRelPosRows, kHeadDim>(rel, {});
  auto ov = loom::buffer::view<loom::type::dynamic, kHidden>(
      output, loom::type::indices{tokens});
  auto* probs_ptr =
      loom::buffer::alloca<float, loom::memory_space::workgroup, 16>(
          Index{512});
  auto probs = loom::buffer::view<loom::type::dynamic>(
      probs_ptr, loom::type::indices{Index{512}});
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  Index grid_groups = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index full_blocks = tokens / Index{128};
  Index tail_len = tokens - full_blocks * Index{128};
  Index tail_tiles = (tail_len + Index{3}) / Index{4};
  Index full_tasks = full_blocks * Index{256};
  Index total = full_tasks + tail_tiles * Index{kHeads};
  Index d_off = lane * Index{4};
  loom::assume(loom::predicate::range(d_off, 0, 124));
  for (Index task = static_cast<Index>(loom::kernel::workgroup::id.x);
       task < total; task = task + grid_groups) {
    loom::assume(loom::predicate::lt(task, total));
    Index block_start = Index{0};
    Index len = Index{0};
    Index q_tile = Index{0};
    Index head = Index{0};
    if (task < full_tasks) {
      Index block_index = task / Index{256};
      Index rem = task - block_index * Index{256};
      q_tile = rem / Index{8};
      head = rem - q_tile * Index{8};
      block_start = block_index * Index{128};
      len = Index{128};
    } else {
      Index rem = task - full_tasks;
      q_tile = rem / Index{8};
      head = rem - q_tile * Index{8};
      block_start = full_blocks * Index{128};
      len = tail_len;
    }
    loom::assume(loom::predicate::range(len, 1, 128));
    loom::assume(loom::predicate::range(q_tile, 0, 31));
    loom::assume(loom::predicate::range(head, 0, 7));
    Index channel = head * Index{kHeadDim} + d_off;
    loom::assume(loom::predicate::range(channel, 0, 1020));
    Index tok_start = block_start + q_tile * Index{4};
    Index block_end = block_start + len;
    Index last_tok = block_end - Index{1};
    Index t0 = loom::index::min(tok_start, last_tok);
    Index t1 = loom::index::min(tok_start + Index{1}, last_tok);
    Index t2 = loom::index::min(tok_start + Index{2}, last_tok);
    Index t3 = loom::index::min(tok_start + Index{3}, last_tok);
    loom::assume(loom::predicate::lt(t0, tokens));
    loom::assume(loom::predicate::lt(t1, tokens));
    loom::assume(loom::predicate::lt(t2, tokens));
    loom::assume(loom::predicate::lt(t3, tokens));
    Float4 q0 = loom::convert<Float4>(loom::vector::load<BFloat4>(
        qv, loom::type::indices{t0, channel}));
    Float4 q1 = loom::convert<Float4>(loom::vector::load<BFloat4>(
        qv, loom::type::indices{t1, channel}));
    Float4 q2 = loom::convert<Float4>(loom::vector::load<BFloat4>(
        qv, loom::type::indices{t2, channel}));
    Float4 q3 = loom::convert<Float4>(loom::vector::load<BFloat4>(
        qv, loom::type::indices{t3, channel}));
    Index local0 = t0 - block_start;
    Index local1 = t1 - block_start;
    Index local2 = t2 - block_start;
    Index local3 = t3 - block_start;
    for (Index idx = Index{0}; idx < len; idx = idx + Index{1}) {
      loom::assume(loom::predicate::range(idx, 0, 127));
      Index key = block_start + idx;
      loom::assume(loom::predicate::lt(key, tokens));
      Float4 kf = loom::convert<Float4>(loom::vector::load<BFloat4>(
          kv, loom::type::indices{key, channel}));
      Index rrow0 = Index{kMaxPositionEmbeddings} + local0 - idx;
      Index rrow1 = Index{kMaxPositionEmbeddings} + local1 - idx;
      Index rrow2 = Index{kMaxPositionEmbeddings} + local2 - idx;
      Index rrow3 = Index{kMaxPositionEmbeddings} + local3 - idx;
      loom::assume(loom::predicate::range(rrow0, 0, kRelPosRows - 1));
      loom::assume(loom::predicate::range(rrow1, 0, kRelPosRows - 1));
      loom::assume(loom::predicate::range(rrow2, 0, kRelPosRows - 1));
      loom::assume(loom::predicate::range(rrow3, 0, kRelPosRows - 1));
      Float4 rf0 = loom::convert<Float4>(loom::vector::load<BFloat4>(
          rv, loom::type::indices{rrow0, d_off}));
      Float4 rf1 = loom::convert<Float4>(loom::vector::load<BFloat4>(
          rv, loom::type::indices{rrow1, d_off}));
      Float4 rf2 = loom::convert<Float4>(loom::vector::load<BFloat4>(
          rv, loom::type::indices{rrow2, d_off}));
      Float4 rf3 = loom::convert<Float4>(loom::vector::load<BFloat4>(
          rv, loom::type::indices{rrow3, d_off}));
      float p0 = loom::vector::reduce::addf(q0 * (kf + rf0), 0.0f);
      float p1 = loom::vector::reduce::addf(q1 * (kf + rf1), 0.0f);
      float p2 = loom::vector::reduce::addf(q2 * (kf + rf2), 0.0f);
      float p3 = loom::vector::reduce::addf(q3 * (kf + rf3), 0.0f);
      float s0 = loom::kernel::workgroup::reduce::addf(p0) * kHeadScale;
      float s1 = loom::kernel::workgroup::reduce::addf(p1) * kHeadScale;
      float s2 = loom::kernel::workgroup::reduce::addf(p2) * kHeadScale;
      float s3 = loom::kernel::workgroup::reduce::addf(p3) * kHeadScale;
      if (lane == Index{0}) {
        loom::view::store(s0, probs, idx);
        loom::view::store(s1, probs, Index{128} + idx);
        loom::view::store(s2, probs, Index{256} + idx);
        loom::view::store(s3, probs, Index{384} + idx);
      }
    }
    lds_wg_barrier();
    attn_softmax_slice(probs, Index{0}, len);
    attn_softmax_slice(probs, Index{1}, len);
    attn_softmax_slice(probs, Index{2}, len);
    attn_softmax_slice(probs, Index{3}, len);
    lds_wg_barrier();
    Float4 acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
    Float4 acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
    Float4 acc2 = {0.0f, 0.0f, 0.0f, 0.0f};
    Float4 acc3 = {0.0f, 0.0f, 0.0f, 0.0f};
    for (Index idx = Index{0}; idx < len; idx = idx + Index{1}) {
      loom::assume(loom::predicate::range(idx, 0, 127));
      Index key = block_start + idx;
      loom::assume(loom::predicate::lt(key, tokens));
      Float4 vf = loom::convert<Float4>(loom::vector::load<BFloat4>(
          vv, loom::type::indices{key, channel}));
      float w0 = loom::view::load(probs, idx);
      float w1 = loom::view::load(probs, Index{128} + idx);
      float w2 = loom::view::load(probs, Index{256} + idx);
      float w3 = loom::view::load(probs, Index{384} + idx);
      Float4 wv0 = w0;
      Float4 wv1 = w1;
      Float4 wv2 = w2;
      Float4 wv3 = w3;
      acc0 = loom::vector::fmaf(wv0, vf, acc0);
      acc1 = loom::vector::fmaf(wv1, vf, acc1);
      acc2 = loom::vector::fmaf(wv2, vf, acc2);
      acc3 = loom::vector::fmaf(wv3, vf, acc3);
    }
    loom::assume(loom::predicate::lt(tok_start, tokens));
    loom::vector::store(loom::convert<BFloat4>(acc0), ov,
                        loom::type::indices{tok_start, channel});
    Index ts1 = tok_start + Index{1};
    Index ts2 = tok_start + Index{2};
    Index ts3 = tok_start + Index{3};
    if (ts1 < block_end) {
      loom::assume(loom::predicate::lt(ts1, tokens));
      loom::vector::store(loom::convert<BFloat4>(acc1), ov,
                          loom::type::indices{ts1, channel});
    }
    if (ts2 < block_end) {
      loom::assume(loom::predicate::lt(ts2, tokens));
      loom::vector::store(loom::convert<BFloat4>(acc2), ov,
                          loom::type::indices{ts2, channel});
    }
    if (ts3 < block_end) {
      loom::assume(loom::predicate::lt(ts3, tokens));
      loom::vector::store(loom::convert<BFloat4>(acc3), ov,
                          loom::type::indices{ts3, channel});
    }
    lds_wg_barrier();
  }
}

[[loom::inline]] void attn_portable_fused_body(
    loom::type::buffer<const BFloat> q,
    loom::type::buffer<const BFloat> k,
    loom::type::buffer<const BFloat> rel,
    loom::type::buffer<float> weights,
    loom::type::buffer<const BFloat> v,
    loom::type::buffer<BFloat> output, Index tokens) {
  loom::assume(loom::predicate::range(tokens, 1, kMaxStackedFrames));
  auto qv = loom::buffer::view<loom::type::dynamic, kHidden>(
      q, loom::type::indices{tokens});
  auto kv = loom::buffer::view<loom::type::dynamic, kHidden>(
      k, loom::type::indices{tokens});
  auto rv = loom::buffer::view<kRelPosRows, kHeadDim>(rel, {});
  auto vv = loom::buffer::view<loom::type::dynamic, kHidden>(
      v, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, kHidden>(
      output, loom::type::indices{tokens});
  auto wv = loom::buffer::view<loom::type::dynamic, kHeads, kContextSize>(
      weights, loom::type::indices{tokens});
  Index total = tokens * Index{kHeads};
  Index stride = grid_stride();
  for (Index task = grid_index(); task < total; task = task + stride) {
    loom::assume(loom::predicate::lt(task, total));
    Index token = task / Index{kHeads};
    Index head = task - token * Index{kHeads};
    loom::assume(loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::range(head, 0, kHeads - 1));
    Index block_start =
        (token / Index{kContextSize}) * Index{kContextSize};
    Index block_end =
        loom::index::min(block_start + Index{kContextSize}, tokens);
    Index len = block_end - block_start;
    Index local = token - block_start;
    loom::assume(loom::predicate::range(len, 1, kContextSize));
    Index head_base = head * Index{kHeadDim};
    for (Index idx = Index{0}; idx < len; idx = idx + Index{1}) {
      loom::assume(loom::predicate::range(idx, 0, kContextSize - 1));
      Index key = block_start + idx;
      loom::assume(loom::predicate::lt(key, tokens));
      Index rel_row = Index{kMaxPositionEmbeddings} + local - idx;
      loom::assume(loom::predicate::range(rel_row, 0, kRelPosRows - 1));
      float dot_k = 0.0f;
      float dot_r = 0.0f;
      for (Index d = Index{0}; d < Index{kHeadDim}; d = d + Index{1}) {
        loom::assume(loom::predicate::range(d, 0, kHeadDim - 1));
        Index channel = head_base + d;
        loom::assume(loom::predicate::range(channel, 0, kHidden - 1));
        float qval = static_cast<float>(loom::view::load(qv, token, channel));
        float kval = static_cast<float>(loom::view::load(kv, key, channel));
        float rval = static_cast<float>(loom::view::load(rv, rel_row, d));
        dot_k = dot_k + qval * kval;
        dot_r = dot_r + qval * rval;
      }
      loom::view::store((dot_k + dot_r) * kHeadScale, wv, token, head, idx);
    }
    float max_score = -1.0e30f;
    for (Index idx = Index{0}; idx < len; idx = idx + Index{1}) {
      loom::assume(loom::predicate::range(idx, 0, kContextSize - 1));
      float s = loom::view::load(wv, token, head, idx);
      max_score = s > max_score ? s : max_score;
    }
    float sum_exp = 0.0f;
    for (Index idx = Index{0}; idx < len; idx = idx + Index{1}) {
      loom::assume(loom::predicate::range(idx, 0, kContextSize - 1));
      float s = loom::view::load(wv, token, head, idx);
      float e = loom::scalar::approximate::expf(s - max_score);
      loom::view::store(e, wv, token, head, idx);
      sum_exp = sum_exp + e;
    }
    float inv_sum = 1.0f / sum_exp;
    for (Index idx = Index{0}; idx < len; idx = idx + Index{1}) {
      loom::assume(loom::predicate::range(idx, 0, kContextSize - 1));
      float e = loom::view::load(wv, token, head, idx);
      loom::view::store(bf16_round(e * inv_sum), wv, token, head, idx);
    }
    for (Index d = Index{0}; d < Index{kHeadDim}; d = d + Index{1}) {
      loom::assume(loom::predicate::range(d, 0, kHeadDim - 1));
      Index channel = head_base + d;
      loom::assume(loom::predicate::range(channel, 0, kHidden - 1));
      float acc = 0.0f;
      for (Index idx = Index{0}; idx < len; idx = idx + Index{1}) {
        loom::assume(loom::predicate::range(idx, 0, kContextSize - 1));
        Index key = block_start + idx;
        loom::assume(loom::predicate::lt(key, tokens));
        float p = loom::view::load(wv, token, head, idx);
        float vval = static_cast<float>(loom::view::load(vv, key, channel));
        acc = acc + p * vval;
      }
      loom::view::store(static_cast<BFloat>(bf16_round(acc)), ov, token,
                        channel);
    }
  }
}

LOOM_DEVICE LOOM_TEMPLATE_DECL("granite.attn")
void granite_attn_impl(loom::type::buffer<const BFloat> q,
                       loom::type::buffer<const BFloat> k,
                       loom::type::buffer<const BFloat> rel,
                       loom::type::buffer<float> weights,
                       loom::type::buffer<const BFloat> v,
                       loom::type::buffer<BFloat> output, Index tokens);

LOOM_DEVICE LOOM_TEMPLATE_DEF(granite_attn_impl)
[[loom::priority(1)]]
void granite_attn_fallback(loom::type::buffer<const BFloat> q,
                           loom::type::buffer<const BFloat> k,
                           loom::type::buffer<const BFloat> rel,
                           loom::type::buffer<float> weights,
                           loom::type::buffer<const BFloat> v,
                           loom::type::buffer<BFloat> output, Index tokens) {
  attn_portable_fused_body(q, k, rel, weights, v, output, tokens);
}

LOOM_DEVICE LOOM_TEMPLATE_DEF(granite_attn_impl)
[[loom::target(granite_gfx11_target), loom::priority(20)]]
void granite_attn_wave32(loom::type::buffer<const BFloat> q,
                         loom::type::buffer<const BFloat> k,
                         loom::type::buffer<const BFloat> rel,
                         loom::type::buffer<float> weights,
                         loom::type::buffer<const BFloat> v,
                         loom::type::buffer<BFloat> output, Index tokens)
    [[loom::where(loom::target::subgroup::size() == 32u)]] {
  (void)weights;
  attn_fused_body(q, k, rel, v, output, tokens);
}

[[loom::inline]] void attn_stage_body(
    loom::type::buffer<const BFloat> q,
    loom::type::buffer<const BFloat> k,
    loom::type::buffer<const BFloat> rel,
    loom::type::buffer<float> weights,
    loom::type::buffer<const BFloat> v,
    loom::type::buffer<BFloat> output, Index tokens) {
  loom::template_apply<granite_attn_impl>(q, k, rel, weights, v, output,
                                          tokens);
}

[[loom::kernel(config_fbank), loom::symbol("granite_attn_fused")]]
void granite_attn_fused(loom::type::buffer<const BFloat> q,
                        loom::type::buffer<const BFloat> k,
                        loom::type::buffer<const BFloat> rel,
                        loom::type::buffer<float> weights,
                        loom::type::buffer<const BFloat> v,
                        loom::type::buffer<BFloat> output, Index tokens) {
  attn_stage_body(q, k, rel, weights, v, output, tokens);
}

// --- Convolution module kernels -----------------------------------------

[[loom::inline]] void glu_body(loom::type::buffer<const BFloat> input,
                               loom::type::buffer<BFloat> output, Index tokens) {
  loom::assume(loom::predicate::range(tokens, 1, kMaxStackedFrames));
  auto iv = loom::buffer::view<loom::type::dynamic, kFfn>(
      input, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, kConvInner>(
      output, loom::type::indices{tokens});
  Index total = tokens * Index{kConvInner};
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    Index token = i / Index{kConvInner};
    Index m = i - token * Index{kConvInner};
    loom::assume(loom::predicate::lt(token, tokens));
    loom::assume(loom::predicate::range(m, 0, kConvInner - 1));
    float a = static_cast<float>(
        loom::view::load(iv, token, m));
    float b = static_cast<float>(
        loom::view::load(iv, token, m + Index{kConvInner}));
    loom::view::store(static_cast<BFloat>(bf16_glu(a, b)), ov, token, m);
  }
}

[[loom::kernel(config_fbank), loom::symbol("granite_glu")]]
void granite_glu(loom::type::buffer<const BFloat> input,
                 loom::type::buffer<BFloat> output, Index tokens) {
  glu_body(input, output, tokens);
}

[[loom::inline]] void pool_body(loom::type::buffer<const BFloat> input,
                                loom::type::buffer<BFloat> output,
                                Index tokens_out) {
  Index tokens_in = tokens_out * Index{2};
  loom::assume(loom::predicate::range(tokens_out, 1, kMaxSeq0));
  loom::assume(loom::predicate::range(tokens_in, 2, kMaxStackedFrames));
  auto iv = loom::buffer::view<loom::type::dynamic, kHidden>(
      input, loom::type::indices{tokens_in});
  auto ov = loom::buffer::view<loom::type::dynamic, kHidden>(
      output, loom::type::indices{tokens_out});
  Index total = tokens_out * Index{kHidden};
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < total; i = i + stride) {
    loom::assume(loom::predicate::lt(i, total));
    Index t = i / Index{kHidden};
    Index c = i - t * Index{kHidden};
    loom::assume(loom::predicate::lt(t, tokens_out));
    loom::assume(loom::predicate::range(c, 0, kHidden - 1));
    Index i0 = t * Index{2};
    Index i1 = i0 + Index{1};
    loom::assume(loom::predicate::lt(i0, tokens_in));
    loom::assume(loom::predicate::lt(i1, tokens_in));
    float a = static_cast<float>(loom::view::load(iv, i0, c));
    float b = static_cast<float>(loom::view::load(iv, i1, c));
    loom::view::store(static_cast<BFloat>(bf16_round((a + b) * 0.5f)), ov, t,
                      c);
  }
}

[[loom::kernel(config_fbank), loom::symbol("granite_pool")]]
void granite_pool(loom::type::buffer<const BFloat> input,
                  loom::type::buffer<BFloat> output, Index tokens_out) {
  pool_body(input, output, tokens_out);
}

[[loom::inline]] void dwconv_body(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const float> bn_weight,
    loom::type::buffer<const float> bn_bias,
    loom::type::buffer<const float> bn_mean,
    loom::type::buffer<const float> bn_var,
    loom::type::buffer<BFloat> output, Index tokens_in, Index tokens_out,
    int stride_value) {
  loom::assume(loom::predicate::range(tokens_in, 1, kMaxStackedFrames));
  loom::assume(loom::predicate::range(tokens_out, 1, kMaxStackedFrames));
  loom::assume(loom::predicate::range(tokens_out, 1, tokens_in));
  auto iv = loom::buffer::view<loom::type::dynamic, kConvInner>(
      input, loom::type::indices{tokens_in});
  auto wv = loom::buffer::view<kConvInner, kConvKernel>(
      loom::buffer::cast<const BFloat>(weight), {});
  auto bnv = loom::buffer::view<kConvInner>(
      loom::buffer::cast<const float>(bn_weight), {});
  auto bnb = loom::buffer::view<kConvInner>(
      loom::buffer::cast<const float>(bn_bias), {});
  auto bnm = loom::buffer::view<kConvInner>(
      loom::buffer::cast<const float>(bn_mean), {});
  auto bnv2 = loom::buffer::view<kConvInner>(
      loom::buffer::cast<const float>(bn_var), {});
  auto ov = loom::buffer::view<loom::type::dynamic, kConvInner>(
      output, loom::type::indices{tokens_out});
  Index stride_i = loom::index::cast(stride_value);
  loom::assume(loom::predicate::range(stride_i, 1, 2));
  Index total = tokens_out * Index{kConvInner};
  Index i = grid_index();
  Index step = grid_stride();
  for (; i < total; i = i + step) {
    loom::assume(loom::predicate::lt(i, total));
    Index t = i / Index{kConvInner};
    Index c = i - t * Index{kConvInner};
    loom::assume(loom::predicate::lt(t, tokens_out));
    loom::assume(loom::predicate::range(c, 0, kConvInner - 1));
    float acc = 0.0f;
    for (Index k = Index{0}; k < Index{kConvKernel}; k = k + Index{1}) {
      loom::assume(loom::predicate::range(k, 0, kConvKernel - 1));
      Index pos = t * stride_i + k;
      if (pos >= Index{3}) {
        Index input_t = pos - Index{3};
        if (input_t < tokens_in) {
          loom::assume(loom::predicate::lt(input_t, tokens_in));
          float xv = static_cast<float>(loom::view::load(iv, input_t, c));
          float wv_val = static_cast<float>(loom::view::load(wv, c, k));
          acc = acc + xv * wv_val;
        }
      }
    }
    float conv = bf16_round(acc);
    float mean = loom::view::load(bnm, c);
    float var = loom::view::load(bnv2, c);
    float inv = loom::scalar::approximate::rsqrtf(var + kBatchNormEps);
    float y = (conv - mean) * inv * loom::view::load(bnv, c) +
              loom::view::load(bnb, c);
    float normed = bf16_round(y);
    float out = bf16_round(silu(normed));
    loom::view::store(static_cast<BFloat>(out), ov, t, c);
  }
}

[[loom::kernel(config_fbank), loom::symbol("granite_dwconv")]]
void granite_dwconv(loom::type::buffer<const BFloat> input,
                    loom::type::buffer<const BFloat> weight,
                    loom::type::buffer<const float> bn_weight,
                    loom::type::buffer<const float> bn_bias,
                    loom::type::buffer<const float> bn_mean,
                    loom::type::buffer<const float> bn_var,
                    loom::type::buffer<BFloat> output, Index tokens_in,
                    Index tokens_out, int stride_value) {
  dwconv_body(input, weight, bn_weight, bn_bias, bn_mean, bn_var, output,
              tokens_in, tokens_out, stride_value);
}

// --- Vocabulary softmax and CTC argmax ----------------------------------

[[loom::inline]] void softmax_vocab_body(
    loom::type::buffer<const BFloat> logits, loom::type::buffer<BFloat> probs,
    Index tokens) {
  loom::assume(loom::predicate::range(tokens, 1, kMaxSeq1));
  auto iv = loom::buffer::view<loom::type::dynamic, kVocabSize>(
      logits, loom::type::indices{tokens});
  auto ov = loom::buffer::view<loom::type::dynamic, kVocabSize>(
      probs, loom::type::indices{tokens});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index token = static_cast<Index>(loom::kernel::workgroup::id.x);
       token < tokens; token = token + task_stride) {
    loom::assume(loom::predicate::lt(token, tokens));
    float local_max = -1.0e30f;
    for (Index v = lane; v < Index{kVocabSize}; v = v + lanes) {
      loom::assume(loom::predicate::range(v, 0, kVocabSize - 1));
      float x = static_cast<float>(loom::view::load(iv, token, v));
      local_max = x > local_max ? x : local_max;
    }
    float maxv = loom::kernel::workgroup::reduce::maxnumf(local_max);
    float local_sum = 0.0f;
    for (Index v = lane; v < Index{kVocabSize}; v = v + lanes) {
      loom::assume(loom::predicate::range(v, 0, kVocabSize - 1));
      float x = static_cast<float>(loom::view::load(iv, token, v));
      local_sum = local_sum +
                  loom::scalar::approximate::expf(x - maxv);
    }
    float sum = loom::kernel::workgroup::reduce::addf(local_sum);
    float inv = 1.0f / sum;
    for (Index v = lane; v < Index{kVocabSize}; v = v + lanes) {
      loom::assume(loom::predicate::range(v, 0, kVocabSize - 1));
      float x = static_cast<float>(loom::view::load(iv, token, v));
      float p =
          loom::scalar::approximate::expf(x - maxv) * inv;
      loom::view::store(static_cast<BFloat>(bf16_round(p)), ov, token, v);
    }
  }
}

[[loom::kernel(config_fbank), loom::symbol("granite_softmax_vocab")]]
void granite_softmax_vocab(loom::type::buffer<const BFloat> logits,
                           loom::type::buffer<BFloat> probs, Index tokens) {
  softmax_vocab_body(logits, probs, tokens);
}

[[loom::inline]] void ctc_argmax_body(
    loom::type::buffer<const BFloat> logits,
    loom::type::buffer<int> output_words, Index tokens) {
  loom::assume(loom::predicate::range(tokens, 1, kMaxSeq1));
  auto iv = loom::buffer::view<loom::type::dynamic, kVocabSize>(
      logits, loom::type::indices{tokens});
  auto ov = loom::buffer::view<kOutputWords>(output_words, {});
  Index task_stride = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index lanes = static_cast<Index>(loom::kernel::workgroup::size.x);
  for (Index token = static_cast<Index>(loom::kernel::workgroup::id.x);
       token < tokens; token = token + task_stride) {
    loom::assume(loom::predicate::lt(token, tokens));
    float local_max = -1.0e30f;
    for (Index v = lane; v < Index{kVocabSize}; v = v + lanes) {
      loom::assume(loom::predicate::range(v, 0, kVocabSize - 1));
      float x = static_cast<float>(loom::view::load(iv, token, v));
      local_max = x > local_max ? x : local_max;
    }
    float maxv = loom::kernel::workgroup::reduce::maxnumf(local_max);
    float local_best = 1.0e30f;
    for (Index v = lane; v < Index{kVocabSize}; v = v + lanes) {
      loom::assume(loom::predicate::range(v, 0, kVocabSize - 1));
      float x = static_cast<float>(loom::view::load(iv, token, v));
      float vf = static_cast<float>(loom::index::cast<int>(v));
      if (x == maxv && vf < local_best) {
        local_best = vf;
      }
    }
    float best_neg =
        loom::kernel::workgroup::reduce::maxnumf(-local_best);
    if (lane == Index{0}) {
      int index = static_cast<int>(-best_neg);
      Index word = Index{1} + token;
      loom::assume(loom::predicate::range(word, 1, kOutputWords - 1));
      loom::view::store(index, ov, word);
      if (token == Index{0}) {
        loom::view::store(loom::index::cast<int>(tokens), ov, Index{0});
      }
    }
  }
}

[[loom::kernel(config_fbank), loom::symbol("granite_ctc_argmax")]]
void granite_ctc_argmax(loom::type::buffer<const BFloat> logits,
                        loom::type::buffer<int> output_words, Index tokens) {
  ctc_argmax_body(logits, output_words, tokens);
}

// --- Command wrappers: linear / attention / conv / head ------------------

#define GRANITE_DEFINE_CMD_LINEAR(NAME, SYM, ROWS, COLS, HBIAS, EPI, WORD)  \
  [[loom::kernel(config_cmd_linear<ROWS, COLS, HBIAS, EPI>),                \
    loom::symbol(SYM)]]                                                     \
  void NAME(loom::type::buffer<unsigned char> work,                         \
            loom::type::buffer<const BFloat> input,                         \
            loom::type::buffer<const BFloat> weight,                        \
            loom::type::buffer<const BFloat> bias,                          \
            loom::type::buffer<const BFloat> aux,                           \
            loom::type::buffer<BFloat> output) {                            \
    linear_body<ROWS, COLS, HBIAS, EPI, true>(                              \
        input, weight, bias, aux, output,                                   \
        loom::index::cast(work_word(work, WORD)));                          \
  }

#define GRANITE_DEFINE_CMD_LN(NAME, SYM, WORD)                              \
  [[loom::kernel(config_cmd_layernorm<kHidden>), loom::symbol(SYM)]]        \
  void NAME(loom::type::buffer<unsigned char> work,                         \
            loom::type::buffer<const BFloat> input,                         \
            loom::type::buffer<const BFloat> weight,                        \
            loom::type::buffer<const BFloat> bias,                          \
            loom::type::buffer<BFloat> output) {                            \
    layernorm_body<kHidden>(input, weight, bias, output,                    \
                            loom::index::cast(work_word(work, WORD)));      \
  }

// input_linear: 1024 x 320, bias, plain, T
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_input_linear,
                          "granite_cmd_input_linear", 1024, 320, true, 0,
                          kWorkSeqT)
// ff linear1: 4096 x 1024, bias, SiLU
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_ff_lin1_t0,
                          "granite_cmd_ff_lin1_t0", 4096, 1024, true, 1,
                          kWorkSeqT)
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_ff_lin1_t1,
                          "granite_cmd_ff_lin1_t1", 4096, 1024, true, 1,
                          kWorkSeqT0)
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_ff_lin1_t2,
                          "granite_cmd_ff_lin1_t2", 4096, 1024, true, 1,
                          kWorkSeqT1)
// ff linear2: 1024 x 4096, bias, scaled residual
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_ff_lin2_t0,
                          "granite_cmd_ff_lin2_t0", 1024, 4096, true, 3,
                          kWorkSeqT)
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_ff_lin2_t1,
                          "granite_cmd_ff_lin2_t1", 1024, 4096, true, 3,
                          kWorkSeqT0)
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_ff_lin2_t2,
                          "granite_cmd_ff_lin2_t2", 1024, 4096, true, 3,
                          kWorkSeqT1)
// q/k/v: 1024 x 1024, no bias, plain
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_qkv_t0, "granite_cmd_qkv_t0", 1024,
                          1024, false, 0, kWorkSeqT)
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_qkv_t1, "granite_cmd_qkv_t1", 1024,
                          1024, false, 0, kWorkSeqT0)
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_qkv_t2, "granite_cmd_qkv_t2", 1024,
                          1024, false, 0, kWorkSeqT1)
// o_proj: 1024 x 1024, bias, residual
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_oproj_t0, "granite_cmd_oproj_t0", 1024,
                          1024, true, 2, kWorkSeqT)
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_oproj_t1, "granite_cmd_oproj_t1", 1024,
                          1024, true, 2, kWorkSeqT0)
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_oproj_t2, "granite_cmd_oproj_t2", 1024,
                          1024, true, 2, kWorkSeqT1)
// conv pointwise_lin1: 4096 x 1024, bias, plain
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_conv_lin1_t0,
                          "granite_cmd_conv_lin1_t0", 4096, 1024, true, 0,
                          kWorkSeqT)
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_conv_lin1_t1,
                          "granite_cmd_conv_lin1_t1", 4096, 1024, true, 0,
                          kWorkSeqT0)
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_conv_lin1_t2,
                          "granite_cmd_conv_lin1_t2", 4096, 1024, true, 0,
                          kWorkSeqT1)
// conv pointwise_lin2: 1024 x 2048, bias, residual
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_conv_lin2_t0,
                          "granite_cmd_conv_lin2_t0", 1024, 2048, true, 2,
                          kWorkSeqT0)
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_conv_lin2_t1,
                          "granite_cmd_conv_lin2_t1", 1024, 2048, true, 2,
                          kWorkSeqT1)
// self-conditioning and CTC heads (all at T1 length)
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_mid_out,
                          "granite_cmd_mid_out", 16384, 1024, true, 0,
                          kWorkSeqT1)
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_mid_in,
                          "granite_cmd_mid_in", 1024, 16384, true, 2,
                          kWorkSeqT1)
GRANITE_DEFINE_CMD_LINEAR(granite_cmd_ctc_out,
                          "granite_cmd_ctc_out", 16384, 1024, true, 0,
                          kWorkSeqT1)

GRANITE_DEFINE_CMD_LN(granite_cmd_ln_t0, "granite_cmd_ln_t0", kWorkSeqT)
GRANITE_DEFINE_CMD_LN(granite_cmd_ln_t1, "granite_cmd_ln_t1", kWorkSeqT0)
GRANITE_DEFINE_CMD_LN(granite_cmd_ln_t2, "granite_cmd_ln_t2", kWorkSeqT1)

#define GRANITE_DEFINE_CMD_ATTN(NAME, SYM, WORD)                            \
  [[loom::kernel(config_cmd), loom::symbol(SYM)]]                           \
  void NAME(loom::type::buffer<unsigned char> work,                         \
            loom::type::buffer<const BFloat> q,                             \
            loom::type::buffer<const BFloat> k,                             \
            loom::type::buffer<const BFloat> rel,                           \
            loom::type::buffer<float> weights,                              \
            loom::type::buffer<const BFloat> v,                             \
            loom::type::buffer<BFloat> output) {                            \
    attn_stage_body(q, k, rel, weights, v, output,                          \
                    loom::index::cast(work_word(work, WORD)));              \
  }

GRANITE_DEFINE_CMD_ATTN(granite_cmd_attn_t0, "granite_cmd_attn_t0", kWorkSeqT)
GRANITE_DEFINE_CMD_ATTN(granite_cmd_attn_t1, "granite_cmd_attn_t1", kWorkSeqT0)
GRANITE_DEFINE_CMD_ATTN(granite_cmd_attn_t2, "granite_cmd_attn_t2", kWorkSeqT1)

#define GRANITE_DEFINE_CMD_GLU(NAME, SYM, WORD)                              \
  [[loom::kernel(config_cmd), loom::symbol(SYM)]]                           \
  void NAME(loom::type::buffer<unsigned char> work,                         \
            loom::type::buffer<const BFloat> input,                         \
            loom::type::buffer<BFloat> output) {                            \
    glu_body(input, output, loom::index::cast(work_word(work, WORD)));      \
  }

GRANITE_DEFINE_CMD_GLU(granite_cmd_glu_t0, "granite_cmd_glu_t0", kWorkSeqT)
GRANITE_DEFINE_CMD_GLU(granite_cmd_glu_t1, "granite_cmd_glu_t1", kWorkSeqT0)
GRANITE_DEFINE_CMD_GLU(granite_cmd_glu_t2, "granite_cmd_glu_t2", kWorkSeqT1)

[[loom::kernel(config_cmd), loom::symbol("granite_cmd_pool_t0")]]
void granite_cmd_pool_t0(loom::type::buffer<unsigned char> work,
                         loom::type::buffer<const BFloat> input,
                         loom::type::buffer<BFloat> output) {
  pool_body(input, output,
            loom::index::cast(work_word(work, kWorkSeqT0)));
}

[[loom::kernel(config_cmd), loom::symbol("granite_cmd_pool_t1")]]
void granite_cmd_pool_t1(loom::type::buffer<unsigned char> work,
                         loom::type::buffer<const BFloat> input,
                         loom::type::buffer<BFloat> output) {
  pool_body(input, output,
            loom::index::cast(work_word(work, kWorkSeqT1)));
}

#define GRANITE_DEFINE_CMD_DWCONV(NAME, SYM, INWORD, OUTWORD, STRIDE)        \
  [[loom::kernel(config_cmd), loom::symbol(SYM)]]                           \
  void NAME(loom::type::buffer<unsigned char> work,                         \
            loom::type::buffer<const BFloat> input,                         \
            loom::type::buffer<const BFloat> weight,                        \
            loom::type::buffer<const float> bn_weight,                      \
            loom::type::buffer<const float> bn_bias,                        \
            loom::type::buffer<const float> bn_mean,                        \
            loom::type::buffer<const float> bn_var,                         \
            loom::type::buffer<BFloat> output) {                            \
    dwconv_body(input, weight, bn_weight, bn_bias, bn_mean, bn_var, output, \
                loom::index::cast(work_word(work, INWORD)),                 \
                loom::index::cast(work_word(work, OUTWORD)), STRIDE);       \
  }

GRANITE_DEFINE_CMD_DWCONV(granite_cmd_dw_sub_t0, "granite_cmd_dw_sub_t0",
                          kWorkSeqT, kWorkSeqT0, 2)
GRANITE_DEFINE_CMD_DWCONV(granite_cmd_dw_sub_t1, "granite_cmd_dw_sub_t1",
                          kWorkSeqT0, kWorkSeqT1, 2)
GRANITE_DEFINE_CMD_DWCONV(granite_cmd_dw_norm, "granite_cmd_dw_norm",
                          kWorkSeqT1, kWorkSeqT1, 1)

[[loom::kernel(config_cmd), loom::symbol("granite_cmd_softmax")]]
void granite_cmd_softmax(loom::type::buffer<unsigned char> work,
                         loom::type::buffer<const BFloat> logits,
                         loom::type::buffer<BFloat> probs) {
  softmax_vocab_body(logits, probs,
                     loom::index::cast(work_word(work, kWorkSeqT1)));
}

[[loom::kernel(config_cmd), loom::symbol("granite_cmd_ctc_argmax")]]
void granite_cmd_ctc_argmax(loom::type::buffer<unsigned char> work,
                            loom::type::buffer<const BFloat> logits,
                            loom::type::buffer<int> output_words) {
  ctc_argmax_body(logits, output_words,
                  loom::index::cast(work_word(work, kWorkSeqT1)));
}

// Half-streaming finalize stage marker: reports zero new CTC frame tokens so
// complete() builds the final transcript from accumulated request state. The
// bound checkpoint parameter keeps the standard weighted recognition stage
// ABI while doing no model math.
[[loom::inline]] void finalize_marker_body(
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<const BFloat> marker_weight,
    loom::type::buffer<int> output_words) {
  (void)work;
  Index i = grid_index();
  if (i == Index{0}) {
    auto ov = loom::buffer::view<loom::type::dynamic>(
        output_words, loom::type::indices{Index{2}});
    loom::view::store(0, ov, Index{0});
    auto wv = loom::buffer::view<loom::type::dynamic>(
        marker_weight, loom::type::indices{Index{1}});
    float marker = static_cast<float>(loom::view::load(wv, Index{0}));
    int marker_word = marker == marker ? 1 : 0;
    loom::view::store(marker_word, ov, Index{1});
  }
}

[[loom::kernel(config_single), loom::symbol("granite_cmd_finalize_marker")]]
void granite_cmd_finalize_marker(loom::type::buffer<unsigned char> work,
                                 loom::type::buffer<const BFloat> marker_weight,
                                 loom::type::buffer<int> output_words) {
  finalize_marker_body(work, marker_weight, output_words);
}
