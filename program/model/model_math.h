// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared numeric carriers and portable kernel/layout helpers for Granite
// Speech 5.0 470M TurboCTC. Adapted from the Qwen3-ASR-1.7B Loom package
// (Apache-2.0) with Granite-specific epilogues and geometry.

#ifndef GRANITE_SPEECH_LOOM_MODEL_MATH_H_
#define GRANITE_SPEECH_LOOM_MODEL_MATH_H_

#include "model.h"

#include <loomcxx/buffer.h>
#include <loomcxx/fragment.h>
#include <loomcxx/index.h>
#include <loomcxx/kernel.h>
#include <loomcxx/numeric.h>
#include <loomcxx/scalar.h>
#include <loomcxx/target.h>
#include <loomcxx/target/amdgpu.h>
#include <loomcxx/vector.h>
#include <loomcxx/view.h>

#include <stdfloat>

using BFloat = std::bfloat16_t;
using Float4 = float __attribute__((ext_vector_type(4)));
using Float8 = float __attribute__((ext_vector_type(8)));
using BFloat4 = std::bfloat16_t __attribute__((ext_vector_type(4)));
using BFloat8 = std::bfloat16_t __attribute__((ext_vector_type(8)));
using BFloat16 = std::bfloat16_t __attribute__((ext_vector_type(16)));

// Native wave32 matrix/flash paths select only on the validated AMDGPU target;
// other targets (x86 CPU, experimental Vulkan) use portable fallbacks.
constexpr loom::amdgpu::target granite_gfx11_target{.kind = "gfx11-generic"};

// Config helpers expand directly inside each kernel configuration function.
// Command-program preparation requires exact constant workgroup counts;
// kernels grid-stride over their dynamic task domains.
#define GRANITE_LAUNCH_1024() \
  unsigned wg = loom::target::subgroup::size(); \
  return {{1024u, 1u, 1u}, {wg, 1u, 1u}};

[[loom::inline]] loom::kernel::configuration portable_grid(Index total) {
  unsigned wg = loom::target::subgroup::size();
  Index width = loom::index::cast(wg);
  Index count = total;
  Index groups = (count + width - Index{1}) / width;
  Index bounded = loom::index::max(groups, Index{1});
  return {{loom::index::cast<unsigned>(bounded), 1u, 1u}, {wg, 1u, 1u}};
}

[[loom::inline]] int work_word(loom::type::buffer<unsigned char> work, int word) {
  auto header = loom::buffer::view<kWorkHeaderWords>(
      loom::buffer::cast<int>(work), Offset{kWorkHeaderOffset}, {});
  return loom::view::load(header, Index{word});
}

[[loom::inline]] Index grid_index() {
  Index group = static_cast<Index>(loom::kernel::workgroup::id.x);
  Index lane = static_cast<Index>(loom::kernel::workitem::id.x);
  Index size = static_cast<Index>(loom::kernel::workgroup::size.x);
  return group * size + lane;
}

[[loom::inline]] Index grid_stride() {
  Index groups = static_cast<Index>(loom::kernel::workgroup::count.x);
  Index size = static_cast<Index>(loom::kernel::workgroup::size.x);
  return groups * size;
}

[[loom::inline]] float bf16_round(float value) {
  return static_cast<float>(static_cast<BFloat>(value));
}

[[loom::inline]] float silu(float x) {
  return x / (1.0f + loom::scalar::approximate::expf(-x));
}

// Reference computes SiLU on the BF16 linear output and returns BF16.
[[loom::inline]] float bf16_silu(float x) {
  float rounded = bf16_round(x);
  return bf16_round(silu(rounded));
}

[[loom::inline]] float sigmoid(float x) {
  return 1.0f / (1.0f + loom::scalar::approximate::expf(-x));
}

[[loom::inline]] float bf16_glu(float a, float b) {
  float ar = bf16_round(a);
  float br = bf16_round(b);
  return bf16_round(ar * sigmoid(br));
}

[[loom::inline]] float bf16_add(float a, float b) {
  return bf16_round(bf16_round(a) + bf16_round(b));
}

[[loom::inline]] float log10_approx(float x) {
  // log10(x) = ln(x) / ln(10)
  return loom::scalar::approximate::logf(x) * 0.4342944819032518f;
}

#endif  // GRANITE_SPEECH_LOOM_MODEL_MATH_H_
