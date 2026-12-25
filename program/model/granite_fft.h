// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Adapted for the Granite Speech Loom package from the experimental
// composable real FFT helpers on upstream/users/benvanik/loom/fft-hardening
// (experimental/fft/: geometry.h, complex_stages.h, workgroup_geometry.h,
// workgroup.h, workgroup_edges.h). Kept as a single self-contained header for
// model-card packaging; only the real forward workgroup FFT and real/power
// edges used by the log-mel front end are retained. Numeric formulas are
// unchanged; pointer pair loads/stores use scalar accesses for portability.

#ifndef GRANITE_SPEECH_LOOM_GRANITE_FFT_H_
#define GRANITE_SPEECH_LOOM_GRANITE_FFT_H_

#include <loomcxx/buffer.h>
#include <loomcxx/kernel.h>
#include <loomcxx/scalar.h>
#include <loomcxx/vector.h>

namespace granite_fft {

template <class T>
struct Complex {
  // Real component, or independent real lanes.
  T real;
  // Imaginary component, or matching independent imaginary lanes.
  T imag;
};

template <class T>
[[loom::force_inline, loom::fastmath("contract")]] static Complex<T> add(
    Complex<T> a, Complex<T> b) {
  return {a.real + b.real, a.imag + b.imag};
}
template <class T>
[[loom::force_inline, loom::fastmath("contract")]] static Complex<T> sub(
    Complex<T> a, Complex<T> b) {
  return {a.real - b.real, a.imag - b.imag};
}
template <class T, class U>
[[loom::force_inline, loom::fastmath("contract")]] static Complex<T> multiply(
    Complex<T> a, Complex<U> b) {
  return {a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real};
}
template <class T>
[[loom::force_inline, loom::fastmath("contract")]] static Complex<T> scale(
    Complex<T> a, float factor) {
  return {a.real * factor, a.imag * factor};
}
template <class T>
[[loom::force_inline, loom::fastmath("contract")]] static Complex<T> minus_i(
    Complex<T> a) {
  return {a.imag, -a.real};
}

template <class T>
struct Pair {
  // Frequency zero.
  Complex<T> frequency0;
  // Frequency one.
  Complex<T> frequency1;
};
template <class T>
struct Quad {
  // Frequency zero.
  Complex<T> frequency0;
  // Frequency one.
  Complex<T> frequency1;
  // Frequency two.
  Complex<T> frequency2;
  // Frequency three.
  Complex<T> frequency3;
};
template <class T>
struct Quint {
  // Frequency zero.
  Complex<T> frequency0;
  // Frequency one.
  Complex<T> frequency1;
  // Frequency two.
  Complex<T> frequency2;
  // Frequency three.
  Complex<T> frequency3;
  // Frequency four.
  Complex<T> frequency4;
};

template <class T>
[[loom::force_inline, loom::fastmath("contract")]] static Pair<T> butterfly(
    Complex<T> first, Complex<T> second) {
  return {add(first, second), sub(first, second)};
}

template <class T>
[[loom::force_inline, loom::fastmath("contract")]] static Quad<T> butterfly(
    Complex<T> first, Complex<T> second, Complex<T> third, Complex<T> fourth) {
  const auto even = add(first, third);
  const auto odd = add(second, fourth);
  const auto even_difference = sub(first, third);
  const auto odd_difference = minus_i(sub(second, fourth));
  return {add(even, odd), add(even_difference, odd_difference), sub(even, odd),
          sub(even_difference, odd_difference)};
}

template <class T>
[[loom::force_inline, loom::fastmath("contract")]] static Quint<T> butterfly(
    Complex<T> first, Complex<T> second, Complex<T> third, Complex<T> fourth,
    Complex<T> fifth) {
  const auto first_sum = add(second, fifth);
  const auto second_sum = add(third, fourth);
  const auto first_difference = sub(second, fifth);
  const auto second_difference = sub(third, fourth);
  const auto first_base =
      add(first, add(scale(first_sum, 0.30901699437494745f),
                     scale(second_sum, -0.80901699437494745f)));
  const auto second_base =
      add(first, add(scale(first_sum, -0.80901699437494745f),
                     scale(second_sum, 0.30901699437494745f)));
  const auto first_rotation =
      minus_i(add(scale(first_difference, 0.95105651629515353f),
                  scale(second_difference, 0.58778525229247314f)));
  const auto second_rotation =
      minus_i(sub(scale(first_difference, 0.58778525229247314f),
                  scale(second_difference, 0.95105651629515353f)));
  return {add(first, add(first_sum, second_sum)),
          add(first_base, first_rotation), add(second_base, second_rotation),
          sub(second_base, second_rotation), sub(first_base, first_rotation)};
}

// Real FFT length must be positive, even, and contain only factors 2 and 5.
static constexpr bool supported_real_length(unsigned length) {
  if (length == 0 || length % 2 != 0) {
    return false;
  }
  while (length % 2 == 0) {
    length /= 2;
  }
  while (length % 5 == 0) {
    length /= 5;
  }
  return length == 1;
}

namespace workgroup {

static constexpr unsigned stage_radix(unsigned remaining) {
  return remaining % 8 == 0   ? 8
         : remaining % 5 == 0 ? 5
         : remaining % 4 == 0 ? 4
                              : 2;
}

// One workitem owns one radix job; later stages may have more jobs than the
// first. Target launch validation admits the resulting width and LDS extent.
template <unsigned Length>
static constexpr unsigned minimum_workgroup_width() {
  static_assert(supported_real_length(Length),
                "workgroup real FFT length must be positive, even, and have "
                "only factors two and five");
  unsigned width = 1;
  for (unsigned previous = 1; previous < Length / 2;) {
    const unsigned radix = stage_radix(Length / 2 / previous);
    const unsigned jobs = Length / 2 / radix;
    if (jobs > width) {
      width = jobs;
    }
    previous *= radix;
  }
  return width;
}

// Interleaved FP32 scratch, with one complex padding slot per eight values.
template <unsigned Length>
static constexpr unsigned workspace_elements() {
  static_assert(supported_real_length(Length),
                "workgroup real FFT length must be positive, even, and have "
                "only factors two and five");
  static_assert(
      Length <= (~0u / 9) * 8,
      "workgroup FFT scratch extent exceeds the index representation");
  return 2 * (Length / 2 + Length / 16);
}

using granite_fft::add;
using granite_fft::butterfly;
using granite_fft::Complex;
using granite_fft::minus_i;
using granite_fft::multiply;
using granite_fft::scale;
using granite_fft::sub;

struct Octet {
  // Frequency zero.
  Complex<float> frequency0;
  // Frequency one.
  Complex<float> frequency1;
  // Frequency two.
  Complex<float> frequency2;
  // Frequency three.
  Complex<float> frequency3;
  // Frequency four.
  Complex<float> frequency4;
  // Frequency five.
  Complex<float> frequency5;
  // Frequency six.
  Complex<float> frequency6;
  // Frequency seven.
  Complex<float> frequency7;
};

[[loom::force_inline, loom::fastmath("contract")]] static Octet butterfly8(
    Complex<float> a, Complex<float> b, Complex<float> c, Complex<float> d,
    Complex<float> e, Complex<float> f, Complex<float> g, Complex<float> h) {
  const auto even = butterfly(a, c, e, g);
  const auto odd = butterfly(b, d, f, h);
  const auto first =
      multiply(odd.frequency1,
               Complex<float>{0.7071067811865475f, -0.7071067811865475f});
  const auto second = minus_i(odd.frequency2);
  const auto third =
      multiply(odd.frequency3,
               Complex<float>{-0.7071067811865475f, -0.7071067811865475f});
  return {add(even.frequency0, odd.frequency0), add(even.frequency1, first),
          add(even.frequency2, second),         add(even.frequency3, third),
          sub(even.frequency0, odd.frequency0), sub(even.frequency1, first),
          sub(even.frequency2, second),         sub(even.frequency3, third)};
}

[[loom::force_inline]] static Complex<float> load(const float* buffer,
                                                  unsigned position) {
  const float* values =
      loom::buffer::assume::memory_space<loom::memory_space::workgroup>(
          buffer);
  return {values[2 * position], values[2 * position + 1]};
}
[[loom::force_inline]] static void store(float* buffer, unsigned position,
                                         Complex<float> value) {
  float* values =
      loom::buffer::assume::memory_space<loom::memory_space::workgroup>(
          buffer);
  values[2 * position] = value.real;
  values[2 * position + 1] = value.imag;
}

[[loom::force_inline]] static unsigned local_position(unsigned position) {
  // One complex padding slot per eight values separates LDS bank accesses.
  return position + position / 8;
}
[[loom::force_inline]] static Complex<float> load_local(const float* buffer,
                                                        unsigned position) {
  return load(buffer, local_position(position));
}
[[loom::force_inline]] static void store_local(float* buffer, unsigned position,
                                               Complex<float> value) {
  store(buffer, local_position(position), value);
}

// Cardinal twiddle zero signs do not affect the FFT's numerical contract.
[[loom::force_inline, loom::fastmath("nsz")]] static Complex<float>
twiddle_turns(float turns) {
  return {loom::scalar::approximate::costurnsf(turns),
          loom::scalar::approximate::sinturnsf(turns)};
}

template <unsigned Previous, class Input>
[[loom::force_inline]] static Complex<float> read_stage(Input input,
                                                        unsigned index) {
  if constexpr (Previous == 1) {
    return load(input, index);
  } else {
    return load_local(input, index);
  }
}

template <unsigned Length, unsigned Previous, unsigned Radix,
          unsigned Component, class Input>
[[loom::force_inline, loom::fastmath("contract")]] static Complex<float>
component(Input input, unsigned group, unsigned position) {
  const unsigned index =
      group * Previous + position + Component * (Length / Radix);
  const auto value = read_stage<Previous>(input, index);
  if constexpr (Previous == 1 || Component == 0) {
    return value;
  } else {
    return multiply(value,
                    twiddle_turns((-1.0f * Component / (Previous * Radix)) *
                                  static_cast<float>(position)));
  }
}

template <unsigned Previous, unsigned Radix, unsigned Component>
[[loom::force_inline]] static void output_component(float* output,
                                                    unsigned group,
                                                    unsigned position,
                                                    Complex<float> value) {
  store_local(output,
              group * Previous * Radix + position + Component * Previous,
              value);
}

template <unsigned Previous, unsigned Radix, class Result>
[[loom::force_inline]] static void output_result(float* output, unsigned group,
                                                 unsigned position,
                                                 Result value) {
  output_component<Previous, Radix, 0>(output, group, position,
                                       value.frequency0);
  output_component<Previous, Radix, 1>(output, group, position,
                                       value.frequency1);
  if constexpr (Radix >= 4) {
    output_component<Previous, Radix, 2>(output, group, position,
                                         value.frequency2);
    output_component<Previous, Radix, 3>(output, group, position,
                                         value.frequency3);
  }
  if constexpr (Radix >= 5) {
    output_component<Previous, Radix, 4>(output, group, position,
                                         value.frequency4);
  }
  if constexpr (Radix == 8) {
    output_component<Previous, Radix, 5>(output, group, position,
                                         value.frequency5);
    output_component<Previous, Radix, 6>(output, group, position,
                                         value.frequency6);
    output_component<Previous, Radix, 7>(output, group, position,
                                         value.frequency7);
  }
}

// Three native sin/cos pairs supply W, W^2, and W^4 to the radix-2 factors.
[[loom::force_inline, loom::fastmath("contract")]] static Octet twiddled8(
    Complex<float> x0, Complex<float> x1, Complex<float> x2, Complex<float> x3,
    Complex<float> x4, Complex<float> x5, Complex<float> x6, Complex<float> x7,
    float turns) {
  const auto w4 = twiddle_turns(4.0f * turns);
  const auto w2 = twiddle_turns(2.0f * turns);
  const auto w1 = twiddle_turns(turns);
  const auto a0 = butterfly(x0, multiply(x4, w4));
  const auto a1 = butterfly(x1, multiply(x5, w4));
  const auto a2 = butterfly(x2, multiply(x6, w4));
  const auto a3 = butterfly(x3, multiply(x7, w4));
  const auto b0 = butterfly(a0.frequency0, multiply(a2.frequency0, w2));
  const auto b1 = butterfly(a1.frequency0, multiply(a3.frequency0, w2));
  const auto b2 =
      butterfly(a0.frequency1, multiply(a2.frequency1, minus_i(w2)));
  const auto b3 =
      butterfly(a1.frequency1, multiply(a3.frequency1, minus_i(w2)));
  const auto w1_rotated =
      multiply(w1, Complex<float>{0.7071067811865475f, -0.7071067811865475f});
  const auto c0 = butterfly(b0.frequency0, multiply(b1.frequency0, w1));
  const auto c2 =
      butterfly(b0.frequency1, multiply(b1.frequency1, minus_i(w1)));
  const auto c1 = butterfly(b2.frequency0, multiply(b3.frequency0, w1_rotated));
  const auto c3 =
      butterfly(b2.frequency1, multiply(b3.frequency1, minus_i(w1_rotated)));
  return {c0.frequency0, c1.frequency0, c2.frequency0, c3.frequency0,
          c0.frequency1, c1.frequency1, c2.frequency1, c3.frequency1};
}

template <unsigned Length, unsigned Previous, unsigned Radix, class Input>
[[loom::force_inline, loom::fastmath("contract")]] static auto compute(
    Input input, unsigned job) {
  const unsigned group = job / Previous;
  const unsigned position = job % Previous;
  if constexpr (Radix == 8 && Previous > 1) {
    const unsigned base = group * Previous + position;
    return twiddled8(
        load_local(input, base), load_local(input, base + Length / 8),
        load_local(input, base + 2 * Length / 8),
        load_local(input, base + 3 * Length / 8),
        load_local(input, base + 4 * Length / 8),
        load_local(input, base + 5 * Length / 8),
        load_local(input, base + 6 * Length / 8),
        load_local(input, base + 7 * Length / 8),
        (-1.0f / (Previous * Radix)) * static_cast<float>(position));
  } else {
    const auto a =
        component<Length, Previous, Radix, 0>(input, group, position);
    const auto b =
        component<Length, Previous, Radix, 1>(input, group, position);
    if constexpr (Radix == 2) {
      return butterfly(a, b);
    } else {
      const auto c =
          component<Length, Previous, Radix, 2>(input, group, position);
      const auto d =
          component<Length, Previous, Radix, 3>(input, group, position);
      if constexpr (Radix == 4) {
        return butterfly(a, b, c, d);
      } else {
        const auto e =
            component<Length, Previous, Radix, 4>(input, group, position);
        if constexpr (Radix == 5) {
          return butterfly(a, b, c, d, e);
        } else {
          const auto f =
              component<Length, Previous, Radix, 5>(input, group, position);
          const auto g =
              component<Length, Previous, Radix, 6>(input, group, position);
          const auto h =
              component<Length, Previous, Radix, 7>(input, group, position);
          return butterfly8(a, b, c, d, e, f, g, h);
        }
      }
    }
  }
}

template <unsigned Length, unsigned Previous, class Input>
[[loom::force_inline, loom::fastmath("contract")]] static float* stages(
    Input input, float* workspace) {
  constexpr unsigned remaining = Length / Previous;
  constexpr unsigned radix = stage_radix(remaining);
  const unsigned lane = loom::kernel::workitem::id.x;
  using Result = decltype(compute<Length, Previous, radix>(input, 0));
  Result values{};
  if (lane < Length / radix) {
    values = compute<Length, Previous, radix>(input, lane);
  }
  if constexpr (Previous > 1) {
    // Every stage reads its operands before overwriting the shared bank.
    loom::kernel::barrier<loom::memory_space::workgroup,
                          loom::atomic::scope::workgroup,
                          loom::atomic::ordering::acq_rel>();
  }
  if (lane < Length / radix) {
    output_result<Previous, radix>(workspace, lane / Previous, lane % Previous,
                                   values);
  }
  loom::kernel::barrier<loom::memory_space::workgroup,
                        loom::atomic::scope::workgroup,
                        loom::atomic::ordering::acq_rel>();
  if constexpr (Previous * radix == Length) {
    return workspace;
  } else {
    return stages<Length, Previous * radix>(workspace, workspace);
  }
}

template <unsigned Length, class Output>
[[loom::force_inline, loom::fastmath("contract")]] static void reconstruct_pair(
    Output output, unsigned index, Complex<float> a, Complex<float> b) {
  b.imag = -b.imag;
  const auto even = scale(add(a, b), 0.5f);
  const auto odd = minus_i(scale(sub(a, b), 0.5f));
  const auto rotated = multiply(
      odd, twiddle_turns((-0.5f / Length) * static_cast<float>(index)));
  store(output, index, add(even, rotated));
  auto mirror = sub(even, rotated);
  mirror.imag = -mirror.imag;
  store(output, Length - index, mirror);
}

// Computes one real frame cooperatively. All x workitems participate, with
// y=z=1 and width at least minimum_workgroup_width<Length>(). The caller owns
// workspace_elements<Length>() workgroup floats and disjoint input/output
// spans. Unqualified load/store calls compose the producer and consumer.
// Scratch remains live until every workitem finishes reconstruction; callers
// synchronize workgroup memory before reusing it in another collective.
template <unsigned Length, class Input, class Output>
[[loom::force_inline, loom::fastmath("contract")]] static void forward(
    Input input, Output output, float* workspace) {
  static_assert(supported_real_length(Length),
                "workgroup real FFT length must be positive, even, and have "
                "only factors two and five");
  constexpr unsigned half = Length / 2;
  if constexpr (half == 1) {
    if (loom::kernel::workitem::id.x == 0) {
      const auto packed = load(input, 0);
      store(output, 0, {packed.real + packed.imag, 0.0f});
      store(output, 1, {packed.real - packed.imag, 0.0f});
    }
  } else {
    const auto spectrum = stages<half, 1>(input, workspace);
    const unsigned workgroup_width = loom::kernel::workgroup::size.x;
    constexpr unsigned pair_limit = (half + 1) / 2;
    const unsigned tile_count =
        (pair_limit - 1 + workgroup_width - 1) / workgroup_width;
    [[loom::unroll]]
    for (unsigned tile = 0; tile < tile_count; ++tile) {
      const unsigned frequency =
          1 + tile * workgroup_width + loom::kernel::workitem::id.x;
      if (frequency < pair_limit) {
        reconstruct_pair<half>(output, frequency,
                               load_local(spectrum, frequency),
                               load_local(spectrum, half - frequency));
      }
    }
    if (loom::kernel::workitem::id.x == 0) {
      const auto packed = load_local(spectrum, 0);
      store(output, 0, {packed.real + packed.imag, 0.0f});
      store(output, half, {packed.real - packed.imag, 0.0f});
      if constexpr (half % 2 == 0) {
        auto middle = load_local(spectrum, half / 2);
        middle.imag = -middle.imag;
        store(output, half / 2, middle);
      }
    }
  }
}
// --- Workgroup FFT edge storage ------------------------------------------

template <class Storage>
struct RealInput {
  // Borrowed frame, aligned to a pair of storage scalars.
  const Storage* values;
};

template <class Storage>
struct PowerOutput {
  // Borrowed power output with natural scalar alignment.
  Storage* values;
};

template <class Storage>
[[loom::force_inline]] static Complex<float> load(RealInput<Storage> input,
                                                  unsigned position) {
  const Storage* values = loom::buffer::assume::memory_space<
      loom::memory_space::workgroup>(input.values);
  return {static_cast<float>(values[2 * position]),
          static_cast<float>(values[2 * position + 1])};
}

template <class Storage>
[[loom::force_inline, loom::fastmath("contract")]] static void store(
    PowerOutput<Storage> output, unsigned frequency, Complex<float> value) {
  Storage* values = loom::buffer::assume::memory_space<
      loom::memory_space::workgroup>(output.values);
  values[frequency] =
      static_cast<Storage>(value.real * value.real + value.imag * value.imag);
}

}  // namespace workgroup
}  // namespace granite_fft

#endif  // GRANITE_SPEECH_LOOM_GRANITE_FFT_H_
