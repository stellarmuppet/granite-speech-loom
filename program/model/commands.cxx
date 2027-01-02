// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Granite Speech 5.0 470M TurboCTC encode command program. One command stage
// runs the log-mel front end, input projection, 16 conformer layers with
// self-conditioned CTC injection after layer 7, the tied CTC head, and greedy
// frame argmax into the bounded output token packet. All dynamic request
// extents live in the work header and are read by command-specific kernels;
// the command schedule contains only fixed launches, allocations, parameter
// views, and unrolled layer indices.

#include "granite.cxx"

#include <loomcxx/command.h>

[[loom::command_program, loom::symbol("granite_encode")]]
void granite_encode(
    [[loom::launch]] loom::type::buffer<const unsigned char> parameters,
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> requests,
    loom::type::buffer<unsigned char> conditioning,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<unsigned char> output) {
  (void)requests;
  (void)conditioning;
  (void)streams;

  // --- Front-end and encoder workspace -----------------------------------
  auto* tables_storage =
      loom::buffer::alloca<float, loom::memory_space::global, 256>(
          Index{kTablesFloats});
  auto tables = loom::buffer::root(tables_storage);
  auto* power_storage =
      loom::buffer::alloca<float, loom::memory_space::global, 256>(
          Index{kMaxPaddedMel * kFftBins});
  auto power = loom::buffer::root(power_storage);
  auto* mel_log_storage =
      loom::buffer::alloca<float, loom::memory_space::global, 256>(
          Index{kMaxPaddedMel * kMelBins});
  auto mel_log = loom::buffer::root(mel_log_storage);
  auto* norm_mel_storage =
      loom::buffer::alloca<float, loom::memory_space::global, 256>(
          Index{kMaxPaddedMel * kMelBins});
  auto norm_mel = loom::buffer::root(norm_mel_storage);
  auto* frame_max_storage =
      loom::buffer::alloca<float, loom::memory_space::global, 256>(
          Index{kMaxPaddedMel});
  auto frame_max = loom::buffer::root(frame_max_storage);
  auto* stats_storage =
      loom::buffer::alloca<float, loom::memory_space::global, 256>(Index{8});
  auto stats = loom::buffer::root(stats_storage);
  auto* features_storage =
      loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
          Index{kMaxStackedFrames * kFeatureDim});
  auto features = loom::buffer::root(features_storage);

  auto* hidden_storage =
      loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
          Index{kMaxStackedFrames * kHidden});
  auto hidden = loom::buffer::root(hidden_storage);
  auto* normed_storage =
      loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
          Index{kMaxStackedFrames * kHidden});
  auto normed = loom::buffer::root(normed_storage);
  auto* q_storage =
      loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
          Index{kMaxStackedFrames * kHidden});
  auto q_buf = loom::buffer::root(q_storage);
  auto* k_storage =
      loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
          Index{kMaxStackedFrames * kHidden});
  auto k_buf = loom::buffer::root(k_storage);
  auto* v_storage =
      loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
          Index{kMaxStackedFrames * kHidden});
  auto v_buf = loom::buffer::root(v_storage);
  auto* attn_w_storage =
      loom::buffer::alloca<float, loom::memory_space::global, 256>(
          Index{kMaxStackedFrames * kHeads * kContextSize});
  auto attn_weights = loom::buffer::root(attn_w_storage);
  auto* wide_storage =
      loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
          Index{kMaxStackedFrames * kFfn});
  auto wide = loom::buffer::root(wide_storage);
  auto* conv_glu_storage =
      loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
          Index{kMaxStackedFrames * kConvInner});
  auto conv_glu = loom::buffer::root(conv_glu_storage);
  auto* dw_storage =
      loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
          Index{kMaxStackedFrames * kConvInner});
  auto dw_out = loom::buffer::root(dw_storage);
  auto* pooled_storage =
      loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
          Index{kMaxSeq0 * kHidden});
  auto pooled = loom::buffer::root(pooled_storage);
  auto* logits_storage =
      loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
          Index{kMaxSeq1 * kVocabSize});
  auto logits = loom::buffer::root(logits_storage);
  auto* probs_storage =
      loom::buffer::alloca<BFloat, loom::memory_space::global, 256>(
          Index{kMaxSeq1 * kVocabSize});
  auto probs = loom::buffer::root(probs_storage);

  auto hidden_const = loom::buffer::cast<const BFloat>(hidden);
  auto normed_const = loom::buffer::cast<const BFloat>(normed);
  auto wide_const = loom::buffer::cast<const BFloat>(wide);
  auto conv_glu_const = loom::buffer::cast<const BFloat>(conv_glu);
  auto dw_const = loom::buffer::cast<const BFloat>(dw_out);
  auto pooled_const = loom::buffer::cast<const BFloat>(pooled);

  // --- Front end ----------------------------------------------------------
  loom::kernel::launch<granite_mel_tables>(tables);
  loom::kernel::launch<granite_cmd_fbank_power>(
      work, loom::buffer::cast<const float>(tables), power);
  loom::kernel::launch<granite_cmd_fbank_mel>(
      work, loom::buffer::cast<const float>(tables), power, mel_log,
      frame_max);
  loom::kernel::launch<granite_cmd_fbank_global>(
      work, loom::buffer::cast<const float>(frame_max), stats);
  loom::kernel::launch<granite_cmd_fbank_normalize>(
      work, loom::buffer::cast<const float>(mel_log),
      loom::buffer::cast<const float>(stats), norm_mel);
  loom::kernel::launch<granite_cmd_fbank_features>(
      work, loom::buffer::cast<const float>(norm_mel), features);

  auto input_w =
      loom::command::parameter<loom::type::shape<1024, 320>, const BFloat>(
          parameters, "encoder.input_linear.weight");
  auto input_b =
      loom::command::parameter<loom::type::shape<1024>, const BFloat>(
          parameters, "encoder.input_linear.bias");
  auto input_w_base = loom::command::base(input_w);
  auto input_b_base = loom::command::base(input_b);
  loom::kernel::launch<granite_cmd_input_linear>(
      work, loom::buffer::cast<const BFloat>(features), input_w_base,
      input_b_base, input_w_base, hidden);

  // --- Layer 0 (subsampling T -> T0) --------------------------------------
  {
    auto ln_ff1_w =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.0.norm_feed_forward1.weight");
    auto ln_ff1_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.0.norm_feed_forward1.bias");
    auto ff1_1_w =
        loom::command::parameter<loom::type::shape<4096, 1024>, const BFloat>(
            parameters, "encoder.layers.0.feed_forward1.linear1.weight");
    auto ff1_1_b =
        loom::command::parameter<loom::type::shape<4096>, const BFloat>(
            parameters, "encoder.layers.0.feed_forward1.linear1.bias");
    auto ff1_2_w =
        loom::command::parameter<loom::type::shape<1024, 4096>, const BFloat>(
            parameters, "encoder.layers.0.feed_forward1.linear2.weight");
    auto ff1_2_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.0.feed_forward1.linear2.bias");
    auto ln_att_w =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.0.norm_self_att.weight");
    auto ln_att_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.0.norm_self_att.bias");
    auto q_w =
        loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
            parameters, "encoder.layers.0.self_attn.q_proj.weight");
    auto k_w =
        loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
            parameters, "encoder.layers.0.self_attn.k_proj.weight");
    auto v_w =
        loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
            parameters, "encoder.layers.0.self_attn.v_proj.weight");
    auto rel_w =
        loom::command::parameter<loom::type::shape<1025, 128>, const BFloat>(
            parameters, "encoder.layers.0.self_attn.rel_pos_emb.weight");
    auto o_w =
        loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
            parameters, "encoder.layers.0.self_attn.o_proj.weight");
    auto o_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.0.self_attn.o_proj.bias");
    auto ln_conv_w =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.0.norm_conv.weight");
    auto ln_conv_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.0.norm_conv.bias");
    auto conv_1_w =
        loom::command::parameter<loom::type::shape<4096, 1024>, const BFloat>(
            parameters, "encoder.layers.0.conv.pointwise_lin1.weight");
    auto conv_1_b =
        loom::command::parameter<loom::type::shape<4096>, const BFloat>(
            parameters, "encoder.layers.0.conv.pointwise_lin1.bias");
    auto dw_w =
        loom::command::parameter<loom::type::shape<2048, 1, 7>, const BFloat>(
            parameters, "encoder.layers.0.conv.depthwise_conv.weight");
    auto bn_w =
        loom::command::parameter<loom::type::shape<2048>, const float>(
            parameters, "encoder.layers.0.conv.norm.weight");
    auto bn_b =
        loom::command::parameter<loom::type::shape<2048>, const float>(
            parameters, "encoder.layers.0.conv.norm.bias");
    auto bn_m =
        loom::command::parameter<loom::type::shape<2048>, const float>(
            parameters, "encoder.layers.0.conv.norm.running_mean");
    auto bn_v =
        loom::command::parameter<loom::type::shape<2048>, const float>(
            parameters, "encoder.layers.0.conv.norm.running_var");
    auto conv_2_w =
        loom::command::parameter<loom::type::shape<1024, 2048>, const BFloat>(
            parameters, "encoder.layers.0.conv.pointwise_lin2.weight");
    auto conv_2_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.0.conv.pointwise_lin2.bias");
    auto ln_ff2_w =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.0.norm_feed_forward2.weight");
    auto ln_ff2_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.0.norm_feed_forward2.bias");
    auto ff2_1_w =
        loom::command::parameter<loom::type::shape<4096, 1024>, const BFloat>(
            parameters, "encoder.layers.0.feed_forward2.linear1.weight");
    auto ff2_1_b =
        loom::command::parameter<loom::type::shape<4096>, const BFloat>(
            parameters, "encoder.layers.0.feed_forward2.linear1.bias");
    auto ff2_2_w =
        loom::command::parameter<loom::type::shape<1024, 4096>, const BFloat>(
            parameters, "encoder.layers.0.feed_forward2.linear2.weight");
    auto ff2_2_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.0.feed_forward2.linear2.bias");
    auto ln_out_w =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.0.norm_out.weight");
    auto ln_out_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.0.norm_out.bias");

    loom::kernel::launch<granite_cmd_ln_t0>(
        work, hidden_const, loom::command::base(ln_ff1_w),
        loom::command::base(ln_ff1_b), normed);
    loom::kernel::launch<granite_cmd_ff_lin1_t0>(
        work, normed_const, loom::command::base(ff1_1_w),
        loom::command::base(ff1_1_b), loom::command::base(ff1_1_w), wide);
    loom::kernel::launch<granite_cmd_ff_lin2_t0>(
        work, wide_const, loom::command::base(ff1_2_w),
        loom::command::base(ff1_2_b), hidden_const, hidden);

    loom::kernel::launch<granite_cmd_ln_t0>(
        work, hidden_const, loom::command::base(ln_att_w),
        loom::command::base(ln_att_b), normed);
    loom::kernel::launch<granite_cmd_qkv_t0>(
        work, normed_const, loom::command::base(q_w),
        loom::command::base(q_w), loom::command::base(q_w), q_buf);
    loom::kernel::launch<granite_cmd_qkv_t0>(
        work, normed_const, loom::command::base(k_w),
        loom::command::base(k_w), loom::command::base(k_w), k_buf);
    loom::kernel::launch<granite_cmd_qkv_t0>(
        work, normed_const, loom::command::base(v_w),
        loom::command::base(v_w), loom::command::base(v_w), v_buf);
    loom::kernel::launch<granite_cmd_attn_t0>(
        work, q_buf, k_buf, loom::command::base(rel_w), attn_weights, v_buf,
        q_buf);
    loom::kernel::launch<granite_cmd_oproj_t0>(
        work, loom::buffer::cast<const BFloat>(q_buf),
        loom::command::base(o_w), loom::command::base(o_b), hidden_const,
        hidden);

    loom::kernel::launch<granite_cmd_ln_t0>(
        work, hidden_const, loom::command::base(ln_conv_w),
        loom::command::base(ln_conv_b), normed);
    loom::kernel::launch<granite_cmd_conv_lin1_t0>(
        work, normed_const, loom::command::base(conv_1_w),
        loom::command::base(conv_1_b), loom::command::base(conv_1_w), wide);
    loom::kernel::launch<granite_cmd_glu_t0>(work, wide_const, conv_glu);
    loom::kernel::launch<granite_cmd_dw_sub_t0>(
        work, conv_glu_const, loom::command::base(dw_w),
        loom::command::base(bn_w), loom::command::base(bn_b),
        loom::command::base(bn_m), loom::command::base(bn_v), dw_out);
    loom::kernel::launch<granite_cmd_pool_t0>(work, hidden_const, pooled);
    loom::kernel::launch<granite_cmd_conv_lin2_t0>(
        work, dw_const, loom::command::base(conv_2_w),
        loom::command::base(conv_2_b), pooled_const, hidden);

    loom::kernel::launch<granite_cmd_ln_t1>(
        work, hidden_const, loom::command::base(ln_ff2_w),
        loom::command::base(ln_ff2_b), normed);
    loom::kernel::launch<granite_cmd_ff_lin1_t1>(
        work, normed_const, loom::command::base(ff2_1_w),
        loom::command::base(ff2_1_b), loom::command::base(ff2_1_w), wide);
    loom::kernel::launch<granite_cmd_ff_lin2_t1>(
        work, wide_const, loom::command::base(ff2_2_w),
        loom::command::base(ff2_2_b), hidden_const, hidden);
    loom::kernel::launch<granite_cmd_ln_t1>(
        work, hidden_const, loom::command::base(ln_out_w),
        loom::command::base(ln_out_b), hidden);
  }

  // --- Layer 1 (subsampling T0 -> T1) -------------------------------------
  {
    auto ln_ff1_w =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.1.norm_feed_forward1.weight");
    auto ln_ff1_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.1.norm_feed_forward1.bias");
    auto ff1_1_w =
        loom::command::parameter<loom::type::shape<4096, 1024>, const BFloat>(
            parameters, "encoder.layers.1.feed_forward1.linear1.weight");
    auto ff1_1_b =
        loom::command::parameter<loom::type::shape<4096>, const BFloat>(
            parameters, "encoder.layers.1.feed_forward1.linear1.bias");
    auto ff1_2_w =
        loom::command::parameter<loom::type::shape<1024, 4096>, const BFloat>(
            parameters, "encoder.layers.1.feed_forward1.linear2.weight");
    auto ff1_2_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.1.feed_forward1.linear2.bias");
    auto ln_att_w =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.1.norm_self_att.weight");
    auto ln_att_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.1.norm_self_att.bias");
    auto q_w =
        loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
            parameters, "encoder.layers.1.self_attn.q_proj.weight");
    auto k_w =
        loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
            parameters, "encoder.layers.1.self_attn.k_proj.weight");
    auto v_w =
        loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
            parameters, "encoder.layers.1.self_attn.v_proj.weight");
    auto rel_w =
        loom::command::parameter<loom::type::shape<1025, 128>, const BFloat>(
            parameters, "encoder.layers.1.self_attn.rel_pos_emb.weight");
    auto o_w =
        loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
            parameters, "encoder.layers.1.self_attn.o_proj.weight");
    auto o_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.1.self_attn.o_proj.bias");
    auto ln_conv_w =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.1.norm_conv.weight");
    auto ln_conv_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.1.norm_conv.bias");
    auto conv_1_w =
        loom::command::parameter<loom::type::shape<4096, 1024>, const BFloat>(
            parameters, "encoder.layers.1.conv.pointwise_lin1.weight");
    auto conv_1_b =
        loom::command::parameter<loom::type::shape<4096>, const BFloat>(
            parameters, "encoder.layers.1.conv.pointwise_lin1.bias");
    auto dw_w =
        loom::command::parameter<loom::type::shape<2048, 1, 7>, const BFloat>(
            parameters, "encoder.layers.1.conv.depthwise_conv.weight");
    auto bn_w =
        loom::command::parameter<loom::type::shape<2048>, const float>(
            parameters, "encoder.layers.1.conv.norm.weight");
    auto bn_b =
        loom::command::parameter<loom::type::shape<2048>, const float>(
            parameters, "encoder.layers.1.conv.norm.bias");
    auto bn_m =
        loom::command::parameter<loom::type::shape<2048>, const float>(
            parameters, "encoder.layers.1.conv.norm.running_mean");
    auto bn_v =
        loom::command::parameter<loom::type::shape<2048>, const float>(
            parameters, "encoder.layers.1.conv.norm.running_var");
    auto conv_2_w =
        loom::command::parameter<loom::type::shape<1024, 2048>, const BFloat>(
            parameters, "encoder.layers.1.conv.pointwise_lin2.weight");
    auto conv_2_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.1.conv.pointwise_lin2.bias");
    auto ln_ff2_w =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.1.norm_feed_forward2.weight");
    auto ln_ff2_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.1.norm_feed_forward2.bias");
    auto ff2_1_w =
        loom::command::parameter<loom::type::shape<4096, 1024>, const BFloat>(
            parameters, "encoder.layers.1.feed_forward2.linear1.weight");
    auto ff2_1_b =
        loom::command::parameter<loom::type::shape<4096>, const BFloat>(
            parameters, "encoder.layers.1.feed_forward2.linear1.bias");
    auto ff2_2_w =
        loom::command::parameter<loom::type::shape<1024, 4096>, const BFloat>(
            parameters, "encoder.layers.1.feed_forward2.linear2.weight");
    auto ff2_2_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.1.feed_forward2.linear2.bias");
    auto ln_out_w =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.1.norm_out.weight");
    auto ln_out_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.1.norm_out.bias");

    loom::kernel::launch<granite_cmd_ln_t1>(
        work, hidden_const, loom::command::base(ln_ff1_w),
        loom::command::base(ln_ff1_b), normed);
    loom::kernel::launch<granite_cmd_ff_lin1_t1>(
        work, normed_const, loom::command::base(ff1_1_w),
        loom::command::base(ff1_1_b), loom::command::base(ff1_1_w), wide);
    loom::kernel::launch<granite_cmd_ff_lin2_t1>(
        work, wide_const, loom::command::base(ff1_2_w),
        loom::command::base(ff1_2_b), hidden_const, hidden);

    loom::kernel::launch<granite_cmd_ln_t1>(
        work, hidden_const, loom::command::base(ln_att_w),
        loom::command::base(ln_att_b), normed);
    loom::kernel::launch<granite_cmd_qkv_t1>(
        work, normed_const, loom::command::base(q_w),
        loom::command::base(q_w), loom::command::base(q_w), q_buf);
    loom::kernel::launch<granite_cmd_qkv_t1>(
        work, normed_const, loom::command::base(k_w),
        loom::command::base(k_w), loom::command::base(k_w), k_buf);
    loom::kernel::launch<granite_cmd_qkv_t1>(
        work, normed_const, loom::command::base(v_w),
        loom::command::base(v_w), loom::command::base(v_w), v_buf);
    loom::kernel::launch<granite_cmd_attn_t1>(
        work, q_buf, k_buf, loom::command::base(rel_w), attn_weights, v_buf,
        q_buf);
    loom::kernel::launch<granite_cmd_oproj_t1>(
        work, loom::buffer::cast<const BFloat>(q_buf),
        loom::command::base(o_w), loom::command::base(o_b), hidden_const,
        hidden);

    loom::kernel::launch<granite_cmd_ln_t1>(
        work, hidden_const, loom::command::base(ln_conv_w),
        loom::command::base(ln_conv_b), normed);
    loom::kernel::launch<granite_cmd_conv_lin1_t1>(
        work, normed_const, loom::command::base(conv_1_w),
        loom::command::base(conv_1_b), loom::command::base(conv_1_w), wide);
    loom::kernel::launch<granite_cmd_glu_t1>(work, wide_const, conv_glu);
    loom::kernel::launch<granite_cmd_dw_sub_t1>(
        work, conv_glu_const, loom::command::base(dw_w),
        loom::command::base(bn_w), loom::command::base(bn_b),
        loom::command::base(bn_m), loom::command::base(bn_v), dw_out);
    loom::kernel::launch<granite_cmd_pool_t1>(work, hidden_const, pooled);
    loom::kernel::launch<granite_cmd_conv_lin2_t1>(
        work, dw_const, loom::command::base(conv_2_w),
        loom::command::base(conv_2_b), pooled_const, hidden);

    loom::kernel::launch<granite_cmd_ln_t2>(
        work, hidden_const, loom::command::base(ln_ff2_w),
        loom::command::base(ln_ff2_b), normed);
    loom::kernel::launch<granite_cmd_ff_lin1_t2>(
        work, normed_const, loom::command::base(ff2_1_w),
        loom::command::base(ff2_1_b), loom::command::base(ff2_1_w), wide);
    loom::kernel::launch<granite_cmd_ff_lin2_t2>(
        work, wide_const, loom::command::base(ff2_2_w),
        loom::command::base(ff2_2_b), hidden_const, hidden);
    loom::kernel::launch<granite_cmd_ln_t2>(
        work, hidden_const, loom::command::base(ln_out_w),
        loom::command::base(ln_out_b), hidden);
  }

  // --- Layers 2..15 (regular blocks at length T1) -------------------------
  [[loom::unroll]] for (Index layer = Index{2}; layer < Index{kLayers};
                        layer = layer + Index{1}) {
    auto ln_ff1_w =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.{}.norm_feed_forward1.weight", layer);
    auto ln_ff1_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.{}.norm_feed_forward1.bias", layer);
    auto ff1_1_w =
        loom::command::parameter<loom::type::shape<4096, 1024>, const BFloat>(
            parameters, "encoder.layers.{}.feed_forward1.linear1.weight",
            layer);
    auto ff1_1_b =
        loom::command::parameter<loom::type::shape<4096>, const BFloat>(
            parameters, "encoder.layers.{}.feed_forward1.linear1.bias",
            layer);
    auto ff1_2_w =
        loom::command::parameter<loom::type::shape<1024, 4096>, const BFloat>(
            parameters, "encoder.layers.{}.feed_forward1.linear2.weight",
            layer);
    auto ff1_2_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.{}.feed_forward1.linear2.bias",
            layer);
    auto ln_att_w =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.{}.norm_self_att.weight", layer);
    auto ln_att_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.{}.norm_self_att.bias", layer);
    auto q_w =
        loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
            parameters, "encoder.layers.{}.self_attn.q_proj.weight", layer);
    auto k_w =
        loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
            parameters, "encoder.layers.{}.self_attn.k_proj.weight", layer);
    auto v_w =
        loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
            parameters, "encoder.layers.{}.self_attn.v_proj.weight", layer);
    auto rel_w =
        loom::command::parameter<loom::type::shape<1025, 128>, const BFloat>(
            parameters, "encoder.layers.{}.self_attn.rel_pos_emb.weight",
            layer);
    auto o_w =
        loom::command::parameter<loom::type::shape<1024, 1024>, const BFloat>(
            parameters, "encoder.layers.{}.self_attn.o_proj.weight", layer);
    auto o_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.{}.self_attn.o_proj.bias", layer);
    auto ln_conv_w =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.{}.norm_conv.weight", layer);
    auto ln_conv_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.{}.norm_conv.bias", layer);
    auto conv_1_w =
        loom::command::parameter<loom::type::shape<4096, 1024>, const BFloat>(
            parameters, "encoder.layers.{}.conv.pointwise_lin1.weight",
            layer);
    auto conv_1_b =
        loom::command::parameter<loom::type::shape<4096>, const BFloat>(
            parameters, "encoder.layers.{}.conv.pointwise_lin1.bias", layer);
    auto dw_w =
        loom::command::parameter<loom::type::shape<2048, 1, 7>, const BFloat>(
            parameters, "encoder.layers.{}.conv.depthwise_conv.weight",
            layer);
    auto bn_w =
        loom::command::parameter<loom::type::shape<2048>, const float>(
            parameters, "encoder.layers.{}.conv.norm.weight", layer);
    auto bn_b =
        loom::command::parameter<loom::type::shape<2048>, const float>(
            parameters, "encoder.layers.{}.conv.norm.bias", layer);
    auto bn_m =
        loom::command::parameter<loom::type::shape<2048>, const float>(
            parameters, "encoder.layers.{}.conv.norm.running_mean", layer);
    auto bn_v =
        loom::command::parameter<loom::type::shape<2048>, const float>(
            parameters, "encoder.layers.{}.conv.norm.running_var", layer);
    auto conv_2_w =
        loom::command::parameter<loom::type::shape<1024, 2048>, const BFloat>(
            parameters, "encoder.layers.{}.conv.pointwise_lin2.weight",
            layer);
    auto conv_2_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.{}.conv.pointwise_lin2.bias", layer);
    auto ln_ff2_w =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.{}.norm_feed_forward2.weight",
            layer);
    auto ln_ff2_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.{}.norm_feed_forward2.bias", layer);
    auto ff2_1_w =
        loom::command::parameter<loom::type::shape<4096, 1024>, const BFloat>(
            parameters, "encoder.layers.{}.feed_forward2.linear1.weight",
            layer);
    auto ff2_1_b =
        loom::command::parameter<loom::type::shape<4096>, const BFloat>(
            parameters, "encoder.layers.{}.feed_forward2.linear1.bias",
            layer);
    auto ff2_2_w =
        loom::command::parameter<loom::type::shape<1024, 4096>, const BFloat>(
            parameters, "encoder.layers.{}.feed_forward2.linear2.weight",
            layer);
    auto ff2_2_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.{}.feed_forward2.linear2.bias",
            layer);
    auto ln_out_w =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.{}.norm_out.weight", layer);
    auto ln_out_b =
        loom::command::parameter<loom::type::shape<1024>, const BFloat>(
            parameters, "encoder.layers.{}.norm_out.bias", layer);

    loom::kernel::launch<granite_cmd_ln_t2>(
        work, hidden_const, loom::command::base(ln_ff1_w),
        loom::command::base(ln_ff1_b), normed);
    loom::kernel::launch<granite_cmd_ff_lin1_t2>(
        work, normed_const, loom::command::base(ff1_1_w),
        loom::command::base(ff1_1_b), loom::command::base(ff1_1_w), wide);
    loom::kernel::launch<granite_cmd_ff_lin2_t2>(
        work, wide_const, loom::command::base(ff1_2_w),
        loom::command::base(ff1_2_b), hidden_const, hidden);

    loom::kernel::launch<granite_cmd_ln_t2>(
        work, hidden_const, loom::command::base(ln_att_w),
        loom::command::base(ln_att_b), normed);
    loom::kernel::launch<granite_cmd_qkv_t2>(
        work, normed_const, loom::command::base(q_w),
        loom::command::base(q_w), loom::command::base(q_w), q_buf);
    loom::kernel::launch<granite_cmd_qkv_t2>(
        work, normed_const, loom::command::base(k_w),
        loom::command::base(k_w), loom::command::base(k_w), k_buf);
    loom::kernel::launch<granite_cmd_qkv_t2>(
        work, normed_const, loom::command::base(v_w),
        loom::command::base(v_w), loom::command::base(v_w), v_buf);
    loom::kernel::launch<granite_cmd_attn_t2>(
        work, q_buf, k_buf, loom::command::base(rel_w), attn_weights, v_buf,
        q_buf);
    loom::kernel::launch<granite_cmd_oproj_t2>(
        work, loom::buffer::cast<const BFloat>(q_buf),
        loom::command::base(o_w), loom::command::base(o_b), hidden_const,
        hidden);

    loom::kernel::launch<granite_cmd_ln_t2>(
        work, hidden_const, loom::command::base(ln_conv_w),
        loom::command::base(ln_conv_b), normed);
    loom::kernel::launch<granite_cmd_conv_lin1_t2>(
        work, normed_const, loom::command::base(conv_1_w),
        loom::command::base(conv_1_b), loom::command::base(conv_1_w), wide);
    loom::kernel::launch<granite_cmd_glu_t2>(work, wide_const, conv_glu);
    loom::kernel::launch<granite_cmd_dw_norm>(
        work, conv_glu_const, loom::command::base(dw_w),
        loom::command::base(bn_w), loom::command::base(bn_b),
        loom::command::base(bn_m), loom::command::base(bn_v), dw_out);
    loom::kernel::launch<granite_cmd_conv_lin2_t1>(
        work, dw_const, loom::command::base(conv_2_w),
        loom::command::base(conv_2_b), hidden_const, hidden);

    loom::kernel::launch<granite_cmd_ln_t2>(
        work, hidden_const, loom::command::base(ln_ff2_w),
        loom::command::base(ln_ff2_b), normed);
    loom::kernel::launch<granite_cmd_ff_lin1_t2>(
        work, normed_const, loom::command::base(ff2_1_w),
        loom::command::base(ff2_1_b), loom::command::base(ff2_1_w), wide);
    loom::kernel::launch<granite_cmd_ff_lin2_t2>(
        work, wide_const, loom::command::base(ff2_2_w),
        loom::command::base(ff2_2_b), hidden_const, hidden);
    loom::kernel::launch<granite_cmd_ln_t2>(
        work, hidden_const, loom::command::base(ln_out_w),
        loom::command::base(ln_out_b), hidden);

    // Self-conditioned CTC injection after layer 7 (8 of 16 layers).
    if (layer == Index{kSelfCondAfterLayer}) {
      auto out_w =
          loom::command::parameter<loom::type::shape<16384, 1024>,
                                   const BFloat>(
              parameters, "encoder.out.weight");
      auto out_b =
          loom::command::parameter<loom::type::shape<16384>, const BFloat>(
              parameters, "encoder.out.bias");
      auto out_mid_w =
          loom::command::parameter<loom::type::shape<1024, 16384>,
                                   const BFloat>(
              parameters, "encoder.out_mid.weight");
      auto out_mid_b =
          loom::command::parameter<loom::type::shape<1024>, const BFloat>(
              parameters, "encoder.out_mid.bias");
      auto out_w_base = loom::command::base(out_w);
      auto out_b_base = loom::command::base(out_b);
      loom::kernel::launch<granite_cmd_mid_out>(
          work, hidden_const, out_w_base, out_b_base, out_w_base, logits);
      loom::kernel::launch<granite_cmd_softmax>(work, logits, probs);
      auto out_mid_w_base = loom::command::base(out_mid_w);
      auto out_mid_b_base = loom::command::base(out_mid_b);
      loom::kernel::launch<granite_cmd_mid_in>(
          work, loom::buffer::cast<const BFloat>(probs), out_mid_w_base,
          out_mid_b_base, hidden_const, hidden);
    }
  }

  // --- Final tied CTC head and greedy frame argmax ------------------------
  auto ctc_w =
      loom::command::parameter<loom::type::shape<16384, 1024>, const BFloat>(
          parameters, "encoder.out.weight");
  auto ctc_b =
      loom::command::parameter<loom::type::shape<16384>, const BFloat>(
          parameters, "encoder.out.bias");
  auto ctc_w_base = loom::command::base(ctc_w);
  auto ctc_b_base = loom::command::base(ctc_b);
  loom::kernel::launch<granite_cmd_ctc_out>(
      work, hidden_const, ctc_w_base, ctc_b_base, ctc_w_base, logits);
  loom::kernel::launch<granite_cmd_ctc_argmax>(
      work, loom::buffer::cast<const BFloat>(logits),
      loom::buffer::cast<int>(output));
}

// --- Half-streaming finalize stage ---------------------------------------
//
// Tiny bookkeeping stage used when EOF arrives exactly on a block boundary
// (or with a tail too short to add a CTC frame). It emits zero new frame
// tokens; complete() collapses the previously cached frame ids from request
// state and publishes the final transcript event.

[[loom::command_program, loom::symbol("granite_finalize")]]
void granite_finalize(
    [[loom::launch]] loom::type::buffer<const unsigned char> parameters,
    loom::type::buffer<unsigned char> work,
    loom::type::buffer<unsigned char> requests,
    loom::type::buffer<unsigned char> conditioning,
    loom::type::buffer<unsigned char> streams,
    loom::type::buffer<unsigned char> output) {
  (void)requests;
  (void)conditioning;
  (void)streams;
  auto marker_b =
      loom::command::parameter<loom::type::shape<16384>, const BFloat>(
          parameters, "encoder.out.bias");
  loom::kernel::launch<granite_cmd_finalize_marker>(
      work, loom::command::base(marker_b), loom::buffer::cast<int>(output));
}

// --- Load-time BF16 weight packing command programs ----------------------
//
// Invoked once per linear weight tensor at model load time via weights.loom.
// Reorders canonical [N, K] row-major BF16 weights into [N/16, K/16, 16, 16]
// tile-major BF16 with identical byte size and zero global scratch.

#define GRANITE_DEFINE_PACK_CMD(CMD_NAME, KERNEL_NAME)                        \
  [[loom::command_program, loom::symbol(#CMD_NAME)]]                          \
  void CMD_NAME([[loom::launch]] loom::type::buffer<BFloat> output,           \
                loom::type::buffer<const BFloat> input) {                     \
    loom::kernel::launch<KERNEL_NAME>(output, input);                         \
  }

GRANITE_DEFINE_PACK_CMD(granite_pack_1024x320, granite_pack_kernel_1024x320)
GRANITE_DEFINE_PACK_CMD(granite_pack_4096x1024, granite_pack_kernel_4096x1024)
GRANITE_DEFINE_PACK_CMD(granite_pack_1024x4096, granite_pack_kernel_1024x4096)
GRANITE_DEFINE_PACK_CMD(granite_pack_1024x1024, granite_pack_kernel_1024x1024)
GRANITE_DEFINE_PACK_CMD(granite_pack_1024x2048, granite_pack_kernel_1024x2048)
GRANITE_DEFINE_PACK_CMD(granite_pack_16384x1024, granite_pack_kernel_16384x1024)
GRANITE_DEFINE_PACK_CMD(granite_pack_1024x16384, granite_pack_kernel_1024x16384)
