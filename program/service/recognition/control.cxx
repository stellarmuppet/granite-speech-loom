// Copyright 2026 stellarmuppet
// SPDX-License-Identifier: Apache-2.0
//
// Granite Speech 5.0 470M TurboCTC recognition-service ABI 1 host control
// program: request validation, bounded PCM work packing, single full-context
// encode stage scheduling, greedy CTC collapse, tokenizer decode, and
// finalized transcript event publication.

#include "service.h"

[[loom::import("input")]] void require(int condition, ConstBytes diagnostic);
[[loom::import("input")]] EncodeResult encode(ConstBytes text, int flags,
                                              long long capacity);
[[loom::import("input")]] DecodeResult decode(ConstBytes ids, int flags,
                                              long long byte_capacity);
[[loom::import("runner")]] long long execute_5(
    int stage, HalBufferPtr work, HalBufferPtr requests,
    HalBufferPtr conditioning, HalBufferPtr streams, HalBufferPtr output);
[[loom::import("runner")]] long long feedback(int slot, HalBufferPtr source,
                                              long long offset,
                                              long long length);

struct RequestValue {
  Bytes state;
  Bytes payload;
};

struct WorkValue {
  Bytes work;
  long long units;
  long long tag;
};

struct BatchValue {
  Bytes payload;
  Bytes plan;
};

struct CompleteValue {
  long long consumed;
  Bytes event;
  long long event_bytes;
  int complete;
};

using ByteView = loom::type::view<loom::type::shape<loom::type::dynamic>,
                                  const unsigned char>;
using MutableByteView =
    loom::type::view<loom::type::shape<loom::type::dynamic>, unsigned char>;

static ConstBytes lit(const unsigned char* data) {
  return loom::buffer::root(data);
}

static ConstBytes as_const(Bytes value) {
  return loom::buffer::cast<const unsigned char>(value);
}

static Offset offset_from(long long value) {
  loom::assume(loom::predicate::range(value, 0, 9223372036854775807LL));
  return loom::offset::cast(value);
}

static long long byte_length(ConstBytes value) {
  return loom::offset::cast<long long>(loom::buffer::length(value));
}

static ByteView byte_view(ConstBytes value) {
  Index extent = loom::index::cast(loom::buffer::length(value));
  return loom::buffer::view<loom::type::dynamic>(
      value, loom::type::indices{extent});
}

static MutableByteView mutable_byte_view(Bytes value) {
  Index extent = loom::index::cast(loom::buffer::length(value));
  return loom::buffer::view<loom::type::dynamic>(
      value, loom::type::indices{extent});
}

static int load_byte(ByteView view, long long position) {
  loom::assume(loom::predicate::range(position, 0, 9223372036854775807LL));
  Index at = loom::index::cast(position);
  Index bound = loom::view::dim<0>(view);
  loom::assume(loom::predicate::lt(at, bound));
  return static_cast<int>(loom::view::load(view, at));
}

static void store_byte(MutableByteView view, long long position, int value) {
  loom::assume(loom::predicate::range(position, 0, 9223372036854775807LL));
  Index at = loom::index::cast(position);
  Index bound = loom::view::dim<0>(view);
  loom::assume(loom::predicate::lt(at, bound));
  loom::view::store(static_cast<unsigned char>(value), view, at);
}

static int byte_at(ConstBytes buffer, long long position) {
  return load_byte(byte_view(buffer), position);
}

static void put_byte(Bytes buffer, long long position, int value) {
  store_byte(mutable_byte_view(buffer), position, value);
}

static int read_i32(ConstBytes buffer, long long offset) {
  loom::assume(loom::predicate::range(offset, 0, 9223372036854775803LL));
  int b0 = byte_at(buffer, offset);
  int b1 = byte_at(buffer, offset + 1);
  int b2 = byte_at(buffer, offset + 2);
  int b3 = byte_at(buffer, offset + 3);
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

static long long read_i64(ConstBytes buffer, long long offset) {
  loom::assume(loom::predicate::range(offset, 0, 9223372036854775799LL));
  unsigned long long lo = 0;
  unsigned long long hi = 0;
  int shift = 0;
  for (int i = 0; i < 4; i = i + 1) {
    unsigned long long byte = static_cast<unsigned long long>(
        byte_at(buffer, offset + i));
    lo = lo | (byte << shift);
    shift = shift + 8;
  }
  shift = 0;
  for (int i = 4; i < 8; i = i + 1) {
    unsigned long long byte = static_cast<unsigned long long>(
        byte_at(buffer, offset + i));
    hi = hi | (byte << shift);
    shift = shift + 8;
  }
  unsigned long long bits = lo | (hi << 32);
  return static_cast<long long>(bits);
}

static void put_i32(Bytes buffer, long long offset, int value) {
  loom::assume(loom::predicate::range(offset, 0, 9223372036854775803LL));
  put_byte(buffer, offset, value & 255);
  put_byte(buffer, offset + 1, (value >> 8) & 255);
  put_byte(buffer, offset + 2, (value >> 16) & 255);
  put_byte(buffer, offset + 3, (value >> 24) & 255);
}

static void put_i64(Bytes buffer, long long offset, long long value) {
  loom::assume(loom::predicate::range(offset, 0, 9223372036854775799LL));
  unsigned long long bits = static_cast<unsigned long long>(value);
  for (int i = 0; i < 8; i = i + 1) {
    unsigned long long byte = (bits >> (i * 8)) & 255ULL;
    put_byte(buffer, offset + i, static_cast<int>(byte));
  }
}

static Bytes alloc_bytes(long long size) {
  auto* pointer =
      loom::buffer::alloca<loom::memory_space::private_, 8>(offset_from(size));
  Bytes result = loom::buffer::root(pointer);
  loom::buffer::fill(0, result, Offset{0}, offset_from(size));
  return result;
}

static Bytes copy_range(ConstBytes source, long long begin, long long length) {
  loom::assume(loom::predicate::range(begin, 0, 9223372036854775807LL));
  loom::assume(loom::predicate::range(length, 0, 9223372036854775807LL));
  Bytes result = alloc_bytes(length);
  if (length > 0) {
    loom::buffer::copy(source, offset_from(begin), result, Offset{0},
                       offset_from(length));
  }
  return result;
}

static void copy_into(Bytes target, long long target_offset,
                      ConstBytes source, long long source_offset,
                      long long length) {
  if (length > 0) {
    loom::assume(loom::predicate::range(target_offset, 0,
                                        9223372036854775807LL));
    loom::assume(loom::predicate::range(source_offset, 0,
                                        9223372036854775807LL));
    loom::assume(loom::predicate::range(length, 0,
                                        9223372036854775807LL));
    loom::buffer::copy(source, offset_from(source_offset), target,
                       offset_from(target_offset), offset_from(length));
  }
}

static void check_valid(bool condition, const unsigned char* diagnostic) {
  require(static_cast<int>(condition), lit(diagnostic));
}

static int ascii_lower(int c) {
  if (c >= 65 && c <= 90) return c + 32;
  return c;
}

static bool ascii_space(int c) {
  return c == 32 || c == 9 || c == 10 || c == 13;
}

static bool ci_equal(ConstBytes input, long long begin, long long end,
                     ConstBytes table, long long tbegin, long long tend) {
  if (end - begin != tend - tbegin) return false;
  long long count = end - begin;
  for (long long i = 0; i < count; i = i + 1) {
    int a = ascii_lower(byte_at(input, begin + i));
    int b = ascii_lower(byte_at(table, tbegin + i));
    if (a != b) return false;
  }
  return true;
}

// Empty language is accepted; a non-empty hint must name one of the seven
// supported languages/codes. The model has no language-conditioning tokens,
// so the hint is validated as advisory only and not passed to the model.
static bool language_supported(ConstBytes language) {
  long long length = byte_length(language);
  loom::assume(loom::predicate::range(length, 0, 9223372036854775807LL));
  long long begin = 0;
  long long end = length;
  while (begin < end && ascii_space(byte_at(language, begin))) {
    begin = begin + 1;
  }
  while (end > begin && ascii_space(byte_at(language, end - 1))) {
    end = end - 1;
  }
  if (begin == end) return true;
  ConstBytes table = lit(loom::buffer::constant(
      "en:English;fr:French;de:German;es:Spanish;pt:Portuguese;"
      "it:Italian;ja:Japanese"));
  long long tlen = byte_length(table);
  long long start = 0;
  while (start < tlen) {
    long long colon_pos = start;
    while (colon_pos < tlen && byte_at(table, colon_pos) != 58) {
      colon_pos = colon_pos + 1;
    }
    long long end_pos = colon_pos;
    while (end_pos < tlen && byte_at(table, end_pos) != 59) {
      end_pos = end_pos + 1;
    }
    if (colon_pos < end_pos) {
      bool match_code = ci_equal(language, begin, end, table, start,
                                 colon_pos);
      bool match_name = ci_equal(language, begin, end, table, colon_pos + 1,
                                 end_pos);
      if (match_code || match_name) return true;
    }
    start = end_pos + 1;
  }
  return false;
}

// --- Request state accessors --------------------------------------------

static int state_get(Bytes state, int word) {
  return read_i32(as_const(state), static_cast<long long>(word) * 4);
}

static void state_set(Bytes state, int word, int value) {
  put_i32(state, static_cast<long long>(word) * 4, value);
}

// --- Final transcript event ---------------------------------------------

static CompleteValue build_event(Bytes state, ConstBytes feedback) {
  int token_count = read_i32(feedback, 0);
  check_valid(token_count >= 0 && token_count <= kMaxOutputTokens,
              loom::buffer::constant(
                  "Granite Speech CTC frame count exceeds output bounds"));
  loom::assume(loom::predicate::range(token_count, 0, kMaxOutputTokens));

  // Greedy CTC collapse (ParakeetTokenizer semantics): keep the first token of
  // each run of identical frame ids, then drop the blank token (pad = 0).
  Bytes collapsed = alloc_bytes(kMaxOutputTokens * 4);
  long long collapsed_count = 0;
  int last = -1;
  for (long long i = 0; i < token_count; i = i + 1) {
    int tok = read_i32(feedback, 4 + i * 4);
    check_valid(tok >= 0 && tok < kVocabSize,
                loom::buffer::constant(
                    "Granite Speech produced token outside vocabulary"));
    if (tok != last) {
      last = tok;
      if (tok != 0) {
        put_i32(collapsed, collapsed_count * 4, tok);
        collapsed_count = collapsed_count + 1;
      }
    }
  }
  check_valid(collapsed_count >= 0 &&
                  collapsed_count <= kMaxOutputTokens,
              loom::buffer::constant(
                  "Granite Speech collapsed token count exceeds bounds"));
  Bytes ids = alloc_bytes(0);
  if (collapsed_count > 0) {
    ids = copy_range(as_const(collapsed), 0, collapsed_count * 4);
  }
  // Skip special tokens: <|nospeech|> and other added control tokens decode
  // to empty text (silence/non-speech -> empty finalized transcript).
  DecodeResult decoded = decode(as_const(ids), 1, kMaxTextBytes);
  long long text_len = decoded.bytes;
  check_valid(text_len >= 0 && text_len <= kMaxTextBytes,
              loom::buffer::constant(
                  "Granite Speech decoded transcript exceeds capacity"));
  loom::assume(loom::predicate::range(text_len, 0, kMaxTextBytes));

  long long start = 0;
  long long end = text_len;
  while (start < end &&
         ascii_space(byte_at(as_const(decoded.text), start))) {
    start = start + 1;
  }
  while (end > start &&
         ascii_space(byte_at(as_const(decoded.text), end - 1))) {
    end = end - 1;
  }
  long long out_len = end - start;
  long long previous_revision =
      static_cast<long long>(state_get(state, kStateRevision));
  long long revision = previous_revision + 1;
  state_set(state, kStateRevision, static_cast<int>(revision));
  long long total_frames =
      static_cast<long long>(state_get(state, kStateTotalFrames));
  long long packet_len = 60 + out_len;
  Bytes packet = alloc_bytes(packet_len);
  put_i32(packet, 0, 1);
  put_i32(packet, 4, 0);
  put_i32(packet, 8, static_cast<int>(48 + out_len));
  put_i64(packet, 12, 0LL);
  put_i64(packet, 20, revision);
  put_i64(packet, 28, 0LL);
  put_i64(packet, 36, total_frames);
  put_i32(packet, 44, 1);
  put_i32(packet, 48, static_cast<int>(out_len));
  put_i32(packet, 52, 0);
  put_i32(packet, 56, 0);
  if (out_len > 0) {
    copy_into(packet, 60, as_const(decoded.text), start, out_len);
  }
  return {0, packet, packet_len, 1};
}

// --- Request preparation -------------------------------------------------

[[loom::symbol("recognition_prepare_request_v1")]]
RequestValue recognition_prepare_request_v1(Bytes model, Bytes language,
                                            Bytes prompt, float temperature,
                                            int outputs) {
  int ok_outputs = outputs == 1 ? 1 : 0;
  require(ok_outputs,
          lit(loom::buffer::constant(
              "Granite Speech supports transcript output only")));
  float zero_f = 0.0f;
  int ok_temp = temperature == zero_f ? 1 : 0;
  require(ok_temp,
          lit(loom::buffer::constant(
              "Granite Speech v0 supports greedy CTC decoding "
              "(temperature 0)")));
  long long prompt_len = byte_length(as_const(prompt));
  check_valid(prompt_len == 0,
              loom::buffer::constant(
                  "Granite Speech 5.0 TurboCTC does not support prompts"));
  long long language_len = byte_length(as_const(language));
  check_valid(language_len >= 0 && language_len <= 64,
              loom::buffer::constant(
                  "Granite Speech language string exceeds 64 bytes"));
  check_valid(language_supported(as_const(language)),
              loom::buffer::constant(
                  "Granite Speech supports English, French, German, Spanish, "
                  "Portuguese, Italian, Japanese language hints only"));

  Bytes state = alloc_bytes(kStateBytes);
  state_set(state, kStatePhase, static_cast<int>(kPhaseWaitEncode));
  state_set(state, kStateStage, read_i32(as_const(model), 0 * 4));
  Bytes payload = alloc_bytes(0);
  return {state, payload};
}

// --- Work preparation ----------------------------------------------------

[[loom::symbol("recognition_prepare_work_v1")]]
WorkValue recognition_prepare_work_v1(Bytes model, Bytes state, Bytes pcm,
                                      long long position, int eof) {
  (void)model;
  (void)position;
  int phase = state_get(state, kStatePhase);
  if (phase != static_cast<int>(kPhaseWaitEncode)) {
    return {alloc_bytes(0), 0, 0};
  }
  long long pcm_bytes = byte_length(as_const(pcm));
  long long frames = pcm_bytes / 4;
  // Full-context v0 buffers until EOF or the 30 s capacity, then commits one
  // encode pass. Packet boundaries never pad or finalize.
  if (eof == 0 && frames < kWorkSamples) {
    return {alloc_bytes(0), 0, 0};
  }
  check_valid(frames >= 0 && frames <= kWorkSamples,
              loom::buffer::constant(
                  "Granite Speech input exceeds 30 seconds"));
  loom::assume(loom::predicate::range(frames, 0, kWorkSamples));
  long long eff = frames < kMinSamples ? kMinSamples : frames;
  long long mel_frames = eff / kHopLength;
  long long padded = ((mel_frames + 1) / 2) * 2;
  long long seq_t = padded / 2;
  long long seq_t0 = seq_t / 2;
  long long seq_t1 = seq_t0 / 2;
  long long kernel_frames = frames > 0 ? frames : 0;
  long long work_size = kWorkHeaderBytes + kernel_frames * 4;
  Bytes work = alloc_bytes(work_size);
  int stage = state_get(state, kStateStage);
  put_i32(work, kWorkStage * 4, stage);
  put_i32(work, kWorkSamplesWord * 4, static_cast<int>(frames));
  put_i32(work, kWorkEffSamples * 4, static_cast<int>(eff));
  put_i32(work, kWorkMelFrames * 4, static_cast<int>(mel_frames));
  put_i32(work, kWorkPaddedMel * 4, static_cast<int>(padded));
  put_i32(work, kWorkSeqT * 4, static_cast<int>(seq_t));
  put_i32(work, kWorkSeqT0 * 4, static_cast<int>(seq_t0));
  put_i32(work, kWorkSeqT1 * 4, static_cast<int>(seq_t1));
  if (pcm_bytes > 0) {
    copy_into(work, kWorkPcmOffset, as_const(pcm), 0, pcm_bytes);
  }
  state_set(state, kStateSampleCount, static_cast<int>(frames));
  state_set(state, kStateEffSamples, static_cast<int>(eff));
  state_set(state, kStateMelFrames, static_cast<int>(mel_frames));
  state_set(state, kStatePaddedMel, static_cast<int>(padded));
  state_set(state, kStateSeqT, static_cast<int>(seq_t));
  state_set(state, kStateSeqT0, static_cast<int>(seq_t0));
  state_set(state, kStateSeqT1, static_cast<int>(seq_t1));
  state_set(state, kStateTotalFrames, static_cast<int>(frames));
  state_set(state, kStatePendingConsumed, static_cast<int>(frames));
  return {work, 1, kStageEncode};
}

// --- Batch packing -------------------------------------------------------

[[loom::symbol("recognition_prepare_batch_v1")]]
BatchValue recognition_prepare_batch_v1(Bytes model, Bytes tags, Bytes ranges,
                                        Bytes packed) {
  (void)model;
  long long ranges_len = byte_length(as_const(ranges));
  long long count = ranges_len / 24;
  check_valid(count == 1,
              loom::buffer::constant(
                  "Granite Speech serialized batch expects one request"));
  long long packed_len = byte_length(as_const(packed));
  long long source_offset = read_i64(as_const(ranges), 8);
  long long source_length = read_i64(as_const(ranges), 16);
  check_valid(source_offset >= 0 && source_length >= kWorkHeaderBytes,
              loom::buffer::constant(
                  "Granite Speech packed work range is invalid"));
  check_valid(source_offset <= packed_len - source_length,
              loom::buffer::constant(
                  "Granite Speech packed work exceeds source extent"));
  loom::assume(loom::predicate::range(source_offset, 0,
                                      9223372036854775807LL));
  loom::assume(loom::predicate::range(source_length, kWorkHeaderBytes,
                                      9223372036854775807LL));
  int stage = read_i32(as_const(packed), source_offset + kWorkStage * 4);
  check_valid(stage == static_cast<int>(kStageEncode),
              loom::buffer::constant(
                  "Granite Speech packed work stage is invalid"));
  long long tag = read_i64(as_const(tags), 0);
  check_valid(tag == static_cast<long long>(kStageEncode),
              loom::buffer::constant(
                  "Granite Speech packed work stage tag mismatch"));
  Bytes payload = copy_range(as_const(packed), source_offset, source_length);
  Bytes plan = alloc_bytes(16);
  put_i32(plan, 0, stage);
  return {payload, plan};
}

// --- Stage submission and feedback --------------------------------------

[[loom::symbol("recognition_generate_v1")]]
void recognition_generate_v1(Bytes plan, HalBufferPtr work,
                             HalBufferPtr requests, HalBufferPtr conditioning,
                             HalBufferPtr streams, HalBufferPtr output) {
  int stage = read_i32(as_const(plan), 0);
  check_valid(stage == static_cast<int>(kStageEncode),
              loom::buffer::constant(
                  "Granite Speech generated stage index is invalid"));
  long long executed =
      execute_5(stage, work, requests, conditioning, streams, output);
  long long copied = feedback(0, output, 0, kOutputPacketBytes);
  (void)executed;
  (void)copied;
}

// --- Completion ----------------------------------------------------------

[[loom::symbol("recognition_complete_v1")]]
CompleteValue recognition_complete_v1(Bytes model, Bytes state, Bytes plan,
                                      long long ordinal, Bytes feedback) {
  (void)model;
  (void)plan;
  (void)ordinal;
  int phase = state_get(state, kStatePhase);
  Bytes empty = alloc_bytes(0);

  if (phase == static_cast<int>(kPhaseWaitEncode)) {
    long long consumed = static_cast<long long>(
        state_get(state, kStatePendingConsumed));
    state_set(state, kStatePendingConsumed, 0);
    state_set(state, kStatePhase, static_cast<int>(kPhaseComplete));
    CompleteValue value = build_event(state, as_const(feedback));
    value.consumed = consumed;
    return value;
  }

  return {0, empty, 0, 0};
}
