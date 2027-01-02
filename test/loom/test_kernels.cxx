// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Test-only small-shape instantiations of the production template families.
// The production kernels are compiled from the same source file so the unit
// checks exercise the exact template bodies used by the model package.

#include "../../program/model/granite.cxx"

static loom::kernel::configuration test_config_cast(Index count) {
  (void)count;
  GRANITE_LAUNCH_1024();
}

[[loom::kernel(test_config_cast), loom::symbol("test_cast_bf16")]]
void test_cast_bf16(loom::type::buffer<const float> input,
                    loom::type::buffer<BFloat> output, Index count) {
  loom::assume(loom::predicate::range(count, 1, 1048576));
  auto iv = loom::buffer::view<loom::type::dynamic>(
      loom::buffer::cast<const float>(input), loom::type::indices{count});
  auto ov = loom::buffer::view<loom::type::dynamic>(output,
                                                    loom::type::indices{count});
  Index i = grid_index();
  Index stride = grid_stride();
  for (; i < count; i = i + stride) {
    loom::assume(loom::predicate::lt(i, count));
    float v = loom::view::load(iv, i);
    loom::view::store(static_cast<BFloat>(v), ov, i);
  }
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue>
static loom::kernel::configuration test_config_linear(Index tokens) {
  (void)tokens;
  unsigned wg = loom::target::subgroup::size();
  constexpr bool kUseWg128 =
      (static_cast<long long>(RowsN) >= 16) &&
      ((static_cast<long long>(RowsN) % 16) == 0) &&
      (static_cast<long long>(ColsN) >= 64) &&
      ((static_cast<long long>(ColsN) % 64) == 0);
  unsigned width = (kUseWg128 && wg == 32u) ? 128u : wg;
  return {{1024u, 1u, 1u}, {width, 1u, 1u}};
}

template <loom::type::size_type RowsN, loom::type::size_type ColsN,
          bool HasBias, int Epilogue>
[[loom::inline]] void test_linear_tokens(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  linear_body<RowsN, ColsN, HasBias, Epilogue>(input, weight, bias, aux,
                                               output, tokens);
}

#define TEST_LINEAR_WRAPPER(NAME, ROWS, COLS, HBIAS, EPI)                    \
  [[loom::kernel(test_config_linear<ROWS, COLS, HBIAS, EPI>),                \
    loom::symbol(#NAME)]]                                                    \
  void NAME(loom::type::buffer<const BFloat> input,                          \
            loom::type::buffer<const BFloat> weight,                         \
            loom::type::buffer<const BFloat> bias,                           \
            loom::type::buffer<const BFloat> aux,                            \
            loom::type::buffer<BFloat> output, Index tokens) {               \
    test_linear_tokens<ROWS, COLS, HBIAS, EPI>(input, weight, bias, aux,     \
                                               output, tokens);              \
  }

TEST_LINEAR_WRAPPER(test_linear_plain, 7, 9, true, 0)
TEST_LINEAR_WRAPPER(test_linear_silu, 7, 9, true, 1)
TEST_LINEAR_WRAPPER(test_linear_resid, 7, 9, true, 2)
TEST_LINEAR_WRAPPER(test_linear_scaled, 7, 9, true, 3)
TEST_LINEAR_WRAPPER(test_linear_tile_plain, 16, 256, true, 0)
TEST_LINEAR_WRAPPER(test_linear_tile_scaled, 16, 256, true, 3)
TEST_LINEAR_WRAPPER(test_linear_one_plain, 16, 256, true, 0)
TEST_LINEAR_WRAPPER(test_linear_one_scaled, 16, 256, true, 3)

template <loom::type::size_type DimN>
static loom::kernel::configuration test_config_layernorm(Index tokens) {
  (void)tokens;
  GRANITE_LAUNCH_1024();
}

template <loom::type::size_type DimN>
[[loom::inline]] void test_layernorm_tokens(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<BFloat> output, Index tokens) {
  layernorm_body<DimN>(input, weight, bias, output, tokens);
}

[[loom::kernel(test_config_layernorm<8>),
  loom::symbol("test_layernorm_small")]]
void test_layernorm_small(loom::type::buffer<const BFloat> input,
                          loom::type::buffer<const BFloat> weight,
                          loom::type::buffer<const BFloat> bias,
                          loom::type::buffer<BFloat> output, Index tokens) {
  test_layernorm_tokens<8>(input, weight, bias, output, tokens);
}

[[loom::kernel(test_config_layernorm<1024>),
  loom::symbol("test_layernorm_wide")]]
void test_layernorm_wide(loom::type::buffer<const BFloat> input,
                         loom::type::buffer<const BFloat> weight,
                         loom::type::buffer<const BFloat> bias,
                         loom::type::buffer<BFloat> output, Index tokens) {
  test_layernorm_tokens<1024>(input, weight, bias, output, tokens);
}

// Direct N-tiled / packed WMMA path probes with small rows/cols so every
// production linear provider (unpacked 4-wave LDS, packed split-K, and packed
// LDS-A) is exercised by compact unit fixtures on gfx11 and x86:avx2.
static loom::kernel::configuration test_config_pack(Index count) {
  (void)count;
  unsigned wg = loom::target::subgroup::size();
  unsigned width = (wg == 32u) ? 128u : wg;
  return {{1024u, 1u, 1u}, {width, 1u, 1u}};
}

[[loom::kernel(test_config_pack), loom::symbol("test_pack_nk16x16")]]
void test_pack_nk16x16(loom::type::buffer<const BFloat> src,
                       loom::type::buffer<BFloat> dst, Index rows, Index cols) {
  pack_nk16x16_body(src, dst, rows, cols);
}

template <int Epilogue>
[[loom::inline]] void test_linear_nt2_tokens(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  linear_body<32, 64, true, Epilogue, false>(input, weight, bias, aux, output,
                                             tokens);
}

#define TEST_NT2_WRAPPER(NAME, EPI)                                         \
  [[loom::kernel(test_config_linear<32, 64, true, EPI>),                    \
    loom::symbol(#NAME)]]                                                    \
  void NAME(loom::type::buffer<const BFloat> input,                          \
            loom::type::buffer<const BFloat> weight,                         \
            loom::type::buffer<const BFloat> bias,                           \
            loom::type::buffer<const BFloat> aux,                            \
            loom::type::buffer<BFloat> output, Index tokens) {               \
    test_linear_nt2_tokens<EPI>(input, weight, bias, aux, output, tokens);   \
  }

TEST_NT2_WRAPPER(test_linear_nt2_plain, 0)
TEST_NT2_WRAPPER(test_linear_nt2_scaled, 3)

#define TEST_LINEAR_REF_WRAPPER(NAME, ROWS, COLS, HBIAS, EPI)                \
  [[loom::kernel(test_config_linear<ROWS, COLS, HBIAS, EPI>),                \
    loom::symbol(#NAME)]]                                                    \
  void NAME(loom::type::buffer<const BFloat> input,                          \
            loom::type::buffer<const BFloat> weight,                         \
            loom::type::buffer<const BFloat> bias,                           \
            loom::type::buffer<const BFloat> aux,                            \
            loom::type::buffer<BFloat> output, Index tokens) {               \
    linear_vec_dynamic(Index{ROWS}, Index{COLS},                             \
                       HBIAS ? Index{1} : Index{0}, Index{EPI}, input,       \
                       weight, bias, aux, output, tokens);                   \
  }

#define TEST_LINEAR_SCALAR_REF_WRAPPER(NAME, ROWS, COLS, HBIAS, EPI)         \
  [[loom::kernel(test_config_linear<ROWS, COLS, HBIAS, EPI>),                \
    loom::symbol(#NAME)]]                                                    \
  void NAME(loom::type::buffer<const BFloat> input,                          \
            loom::type::buffer<const BFloat> weight,                         \
            loom::type::buffer<const BFloat> bias,                           \
            loom::type::buffer<const BFloat> aux,                            \
            loom::type::buffer<BFloat> output, Index tokens) {               \
    linear_scalar_dynamic(Index{ROWS}, Index{COLS},                          \
                          HBIAS ? Index{1} : Index{0}, Index{EPI}, input,    \
                          weight, bias, aux, output, tokens);                \
  }

#define TEST_PACKED_WRAPPER(NAME, ROWS, COLS, HBIAS, EPI, PSEL)             \
  [[loom::kernel(test_config_linear<ROWS, COLS, HBIAS, EPI>),               \
    loom::symbol(#NAME)]]                                                    \
  void NAME(loom::type::buffer<const BFloat> input,                          \
            loom::type::buffer<const BFloat> weight,                         \
            loom::type::buffer<const BFloat> bias,                           \
            loom::type::buffer<const BFloat> aux,                            \
            loom::type::buffer<BFloat> output, Index tokens) {               \
    static_assert((static_cast<long long>(ROWS) >= 16) &&                    \
                  ((static_cast<long long>(ROWS) % 16) == 0) &&              \
                  (static_cast<long long>(COLS) >= 16) &&                    \
                  ((static_cast<long long>(COLS) % 16) == 0));               \
    constexpr bool kWmmaOk =                                                 \
        (static_cast<long long>(COLS) >= 64) &&                              \
        ((static_cast<long long>(COLS) % 64) == 0);                          \
    if (tokens == Index{1}) {                                                \
      linear_vec_packed_dynamic(Index{ROWS}, Index{COLS},                    \
                                HBIAS ? Index{1} : Index{0}, Index{EPI},     \
                                input, weight, bias, aux, output, tokens);   \
    } else {                                                                 \
      loom::template_apply<granite_linear_tile>(                             \
          Index{ROWS}, Index{COLS}, HBIAS ? Index{1} : Index{0},             \
          Index{EPI}, kWmmaOk ? Index{1} : Index{0}, PSEL, input, weight,    \
          bias, aux, output, tokens);                                        \
    }                                                                        \
  }

TEST_LINEAR_WRAPPER(test_linear_unpacked_odd_rows_scaled, 17, 64, true, 3)
TEST_LINEAR_SCALAR_REF_WRAPPER(test_linear_scalar_ref_17x64_scaled, 17, 64, true, 3)
TEST_PACKED_WRAPPER(test_linear_packed_sk_plain, 16, 256, true, 0, 1)
TEST_PACKED_WRAPPER(test_linear_packed_sk_scaled, 16, 256, true, 3, 1)
TEST_PACKED_WRAPPER(test_linear_packed_lds32_plain, 32, 64, true, 0, 2)
TEST_PACKED_WRAPPER(test_linear_packed_lds32_scaled, 32, 64, true, 3, 2)
TEST_LINEAR_REF_WRAPPER(test_linear_ref_128x128_plain, 128, 128, true, 0)
TEST_LINEAR_REF_WRAPPER(test_linear_ref_128x128_scaled, 128, 128, true, 3)
TEST_PACKED_WRAPPER(test_linear_packed_lds32_128x128_plain, 128, 128, true, 0, 2)
TEST_PACKED_WRAPPER(test_linear_packed_lds32_128x128_scaled, 128, 128, true, 3, 2)
TEST_PACKED_WRAPPER(test_linear_packed_lds64_128x128_plain, 128, 128, true, 0, 3)
TEST_PACKED_WRAPPER(test_linear_packed_lds64_128x128_scaled, 128, 128, true, 3, 3)
TEST_LINEAR_REF_WRAPPER(test_linear_ref_48x128_scaled, 48, 128, true, 3)
TEST_PACKED_WRAPPER(test_linear_packed_lds32_nondiv_scaled, 48, 128, true, 3, 2)
TEST_PACKED_WRAPPER(test_linear_packed_lds64_nondiv_scaled, 48, 128, true, 3, 3)
TEST_LINEAR_REF_WRAPPER(test_linear_ref_16x32_plain, 16, 32, true, 0)
TEST_PACKED_WRAPPER(test_linear_packed_nowmma_plain, 16, 32, true, 0, 1)

// Token-count marker kernel used by the recognition finalize stage.
[[loom::kernel(config_single), loom::symbol("test_finalize_marker")]]
void test_finalize_marker(loom::type::buffer<unsigned char> work,
                          loom::type::buffer<const BFloat> marker_weight,
                          loom::type::buffer<int> output_words) {
  finalize_marker_body(work, marker_weight, output_words);
}
