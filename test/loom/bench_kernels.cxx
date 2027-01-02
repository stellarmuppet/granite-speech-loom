// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Production-shape direct kernel wrappers for isolated Loom benchmarks.

#include "../../program/model/granite.cxx"

static loom::kernel::configuration bench_config_linear(Index tokens) {
  (void)tokens;
  unsigned wg = loom::target::subgroup::size();
  unsigned width = (wg == 32u) ? 128u : wg;
  return {{1024u, 1u, 1u}, {width, 1u, 1u}};
}

static loom::kernel::configuration bench_config_attn(Index tokens) {
  (void)tokens;
  GRANITE_LAUNCH_1024();
}

[[loom::kernel(bench_config_linear), loom::symbol("bench_linear_ff1")]]
void bench_linear_ff1(loom::type::buffer<const BFloat> input,
                      loom::type::buffer<const BFloat> weight,
                      loom::type::buffer<const BFloat> bias,
                      loom::type::buffer<const BFloat> aux,
                      loom::type::buffer<BFloat> output, Index tokens) {
  linear_body<4096, 1024, true, 1, true>(input, weight, bias, aux, output,
                                         tokens);
}

[[loom::kernel(bench_config_linear), loom::symbol("bench_linear_q")]]
void bench_linear_q(loom::type::buffer<const BFloat> input,
                    loom::type::buffer<const BFloat> weight,
                    loom::type::buffer<const BFloat> bias,
                    loom::type::buffer<const BFloat> aux,
                    loom::type::buffer<BFloat> output, Index tokens) {
  linear_body<1024, 1024, false, 0, true>(input, weight, bias, aux, output,
                                          tokens);
}

[[loom::kernel(bench_config_linear), loom::symbol("bench_linear_mid_in")]]
void bench_linear_mid_in(loom::type::buffer<const BFloat> input,
                         loom::type::buffer<const BFloat> weight,
                         loom::type::buffer<const BFloat> bias,
                         loom::type::buffer<const BFloat> aux,
                         loom::type::buffer<BFloat> output, Index tokens) {
  linear_body<1024, 16384, true, 2, true>(input, weight, bias, aux, output,
                                          tokens);
}

[[loom::kernel(bench_config_linear), loom::symbol("bench_linear_ctc")]]
void bench_linear_ctc(loom::type::buffer<const BFloat> input,
                      loom::type::buffer<const BFloat> weight,
                      loom::type::buffer<const BFloat> bias,
                      loom::type::buffer<const BFloat> aux,
                      loom::type::buffer<BFloat> output, Index tokens) {
  linear_body<16384, 1024, true, 0, true>(input, weight, bias, aux, output,
                                          tokens);
}

[[loom::kernel(bench_config_attn), loom::symbol("bench_attn_fused")]]
void bench_attn_fused(loom::type::buffer<const BFloat> q,
                      loom::type::buffer<const BFloat> k,
                      loom::type::buffer<const BFloat> rel,
                      loom::type::buffer<float> weights,
                      loom::type::buffer<const BFloat> v,
                      loom::type::buffer<BFloat> output, Index tokens) {
  attn_stage_body(q, k, rel, weights, v, output, tokens);
}
