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
  GRANITE_LAUNCH_1024();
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

// Direct N-tiled MTiles=2 WMMA path probe with small rows/cols so the
// compile-time-selected production provider (only enabled for RowsN=1024) is
// also exercised by compact unit fixtures on gfx11; non-gfx11 targets take the
// portable fallback with the same numerical contract.
template <int Epilogue>
[[loom::inline]] void test_linear_nt2_tokens(
    loom::type::buffer<const BFloat> input,
    loom::type::buffer<const BFloat> weight,
    loom::type::buffer<const BFloat> bias,
    loom::type::buffer<const BFloat> aux,
    loom::type::buffer<BFloat> output, Index tokens) {
  loom::template_apply<granite_linear_tile>(
      Index{32}, Index{64}, Index{1}, Index{Epilogue}, Index{1}, 1, input,
      weight, bias, aux, output, tokens);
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
