// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Shared Granite Speech 5.0 470M TurboCTC geometry, workspace/work-header
// contracts, and layout helpers. All model source files use these constants
// instead of repeating dimensions. Derived from the Qwen3-ASR-1.7B Loom
// package layout patterns (Apache-2.0) with Granite-specific geometry.

#ifndef GRANITE_SPEECH_LOOM_MODEL_H_
#define GRANITE_SPEECH_LOOM_MODEL_H_

#include <loomcxx/buffer.h>
#include <loomcxx/index.h>
#include <loomcxx/predicate.h>

using Index = loom::type::index;
using Offset = loom::type::offset;

// --- Audio front end -----------------------------------------------------

inline constexpr long long kSampleRate = 16000;
inline constexpr long long kMaxSamples = 480000;   // 30 s
inline constexpr long long kMinSamples = 1120;     // 70 ms minimum (T >= 4)
inline constexpr long long kHopLength = 160;
inline constexpr long long kFftSize = 512;
inline constexpr long long kFftBins = 257;         // 512 / 2 + 1
inline constexpr long long kWinLength = 400;
inline constexpr long long kWindowOffset = 56;     // (512 - 400) / 2
inline constexpr long long kMelBins = 80;
inline constexpr long long kFeatureDim = 320;      // 4 * 80

inline constexpr long long kMaxMelFrames = 3000;   // 480000 / 160
inline constexpr long long kMaxPaddedMel = 3000;   // 2 * ceil(mel_frames/2)
inline constexpr long long kMaxStackedFrames = 1500;  // padded_mel / 2
inline constexpr long long kMaxSeq0 = 750;         // layer 0 output
inline constexpr long long kMaxSeq1 = 375;         // layer 1+ output

// Mel/STFT tables in F32:
//   [0, 400)                         periodic Hann window (length 400)
//   [kFilterOffset, +80*257)         HTK mel filter bank [80][257]
//   [kCosOffset, +257*512)           cos(2*pi*k*n/512)
//   [kSinOffset, +257*512)           sin(2*pi*k*n/512)
inline constexpr long long kFilterOffsetFloats = kWinLength;
inline constexpr long long kFilterFloats = kMelBins * kFftBins;
inline constexpr long long kTwiddleFloats = kFftBins * kFftSize;
inline constexpr long long kCosOffsetFloats =
    kFilterOffsetFloats + kFilterFloats;
inline constexpr long long kSinOffsetFloats =
    kCosOffsetFloats + kTwiddleFloats;
inline constexpr long long kTablesFloats =
    kSinOffsetFloats + kTwiddleFloats;

// --- Acoustic encoder geometry ------------------------------------------

inline constexpr long long kLayers = 16;
inline constexpr long long kHidden = 1024;
inline constexpr long long kHeads = 8;
inline constexpr long long kHeadDim = 128;
inline constexpr long long kFfn = 4096;
inline constexpr long long kConvInner = kHidden * 2;  // 2048
inline constexpr long long kConvKernel = 7;
inline constexpr long long kContextSize = 128;
inline constexpr long long kMaxPositionEmbeddings = 512;
inline constexpr long long kRelPosRows = 2 * kMaxPositionEmbeddings + 1;  // 1025
inline constexpr long long kVocabSize = 16384;
inline constexpr long long kSubsampleLayer0 = 0;
inline constexpr long long kSubsampleLayer1 = 1;
inline constexpr long long kSelfCondAfterLayer = 7;  // after 8 of 16 layers
inline constexpr float kHeadScale = 0.08838834764831845f;  // 1/sqrt(128)
inline constexpr float kLayerNormEps = 1.0e-5f;
inline constexpr float kBatchNormEps = 1.0e-5f;
inline constexpr float kLogMelFloorDb = 8.0f;

// --- Work payload layout (prepared by recognition control VM) -----------

inline constexpr long long kWorkHeaderWords = 16;
inline constexpr long long kWorkHeaderBytes = kWorkHeaderWords * 4;
inline constexpr long long kWorkHeaderOffset = 0;
inline constexpr long long kWorkPcmOffset = kWorkHeaderBytes;
inline constexpr long long kWorkSamples = kMaxSamples;
inline constexpr long long kWorkPcmBytes = kWorkSamples * 4;
inline constexpr long long kWorkBytes = kWorkPcmOffset + kWorkPcmBytes;

inline constexpr int kStageEncode = 0;

// Shared work header words.
inline constexpr int kWorkStage = 0;
inline constexpr int kWorkSamplesWord = 1;      // offered/original sample count
inline constexpr int kWorkEffSamples = 2;       // max(N, kMinSamples)
inline constexpr int kWorkMelFrames = 3;        // eff / hop
inline constexpr int kWorkPaddedMel = 4;        // 2 * ceil(mel/2)
inline constexpr int kWorkSeqT = 5;             // stacked frames T
inline constexpr int kWorkSeqT0 = 6;            // T / 2
inline constexpr int kWorkSeqT1 = 7;            // T0 / 2

// --- Bounded device output token packet from the encode stage -----------

inline constexpr long long kOutputCapacityBytes = 4096;
inline constexpr long long kOutputWords = kOutputCapacityBytes / 4;
inline constexpr long long kMaxOutputTokens = kMaxSeq1;  // 375 CTC frames
inline constexpr long long kOutputPacketBytes =
    4 + kMaxOutputTokens * 4;  // count + ids
inline constexpr long long kFeedbackCapacityBytes = 4096;
inline constexpr long long kEventBytes = 16384;
inline constexpr long long kMaxTextBytes = 8192;

#endif  // GRANITE_SPEECH_LOOM_MODEL_H_
