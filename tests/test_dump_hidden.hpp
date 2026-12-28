#pragma once

// CPU-only unit tests for `extensa dump-hidden`:
//   1. Binary shard header & layout ABI + BF16/FP8 round-trip serialization.
//   2. Mandatory numerics invariants (Trap 1: W4A4 FP4-TC forbidden, deterministic prefill forced).
//   3. Multi-chunking, <96-token tail handling, tap overlap & scored-row index mapping (Trap 2).

#include "extensa/core/assert.hpp"
#include "extensa/core/sha256.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/hidden_dump.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace extensa::tests {

inline void test_dump_hidden_cpu() {
    namespace fs = std::filesystem;
    using namespace extensa::models::qwen4_moe;

    // 00. Manifest provenance hash (FIPS 180-4 vectors, incl. a multi-block message and a file round-trip).
    {
        EXTENSA_ASSERT(core::sha256_hex("", 0u) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        EXTENSA_ASSERT(core::sha256_hex("abc", 3u) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        const std::string two_block = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        EXTENSA_ASSERT(core::sha256_hex(two_block.data(), two_block.size()) ==
                       "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
        const std::string million_a(1000000u, 'a');
        const fs::path tmp = fs::temp_directory_path() / ("extensa_sha256_" + std::to_string(extensa::compat::current_pid()) + ".bin");
        {
            std::FILE* f = std::fopen(tmp.string().c_str(), "wb");
            EXTENSA_ASSERT(f != nullptr);
            EXTENSA_ASSERT(std::fwrite(million_a.data(), 1u, million_a.size(), f) == million_a.size());
            std::fclose(f);
        }
        std::string hex, herr;
        EXTENSA_ASSERT(core::sha256_file(tmp.string(), hex, herr));
        EXTENSA_ASSERT(hex == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
        std::error_code rec;
        fs::remove(tmp, rec);
        EXTENSA_ASSERT(!core::sha256_file(tmp.string(), hex, herr));
    }

    // 0. Parity reference defaults to forward_chunk(B=8), the deterministic stream8 MoE width.
    {
        const HiddenDumpRequest req{};
        EXTENSA_ASSERT(!req.parity_decode_b8 && req.parity_chunk == 8u);
    }

    // 1. Forced-flag invariants (Trap 1: NEVER W4A4 FP4-TC!)
    {
        std::string err;
        EXTENSA_ASSERT(!validate_dump_hidden_flags(kHiddenFlagFp4Tc | kHiddenFlagDeterministicPrefill, err));
        EXTENSA_ASSERT(!validate_dump_hidden_flags(kHiddenFlagFp4Tc | kHiddenFlagParityDecode, err));
        EXTENSA_ASSERT(!validate_dump_hidden_flags(kHiddenFlagTapFp8 | kHiddenFlagFp8Tc, err));  // missing deterministic
        EXTENSA_ASSERT(validate_dump_hidden_flags(kHiddenFlagTapFp8 | kHiddenFlagFp8Tc | kHiddenFlagDeterministicPrefill, err));
        EXTENSA_ASSERT(validate_dump_hidden_flags(kHiddenFlagDeterministicPrefill, err));  // BF16 taps, fp8_tc=0
        EXTENSA_ASSERT(validate_dump_hidden_flags(kHiddenFlagParityDecode, err));
        EXTENSA_ASSERT(validate_dump_hidden_flags(kHiddenFlagParityDecode | kHiddenFlagTapFp8, err));

        // Verify enforce_dump_hidden_env overrides EXTENSA_PREFILL_FP4_TC=1 -> 0 and sets deterministic=1.
        auto save_env = [](const char* k) -> std::pair<bool, std::string> {
            if (const char* v = std::getenv(k)) return {true, std::string(v)};
            return {false, {}};
        };
        auto restore_env = [](const char* k, const std::pair<bool, std::string>& saved) {
#ifdef _WIN32
            _putenv_s(k, saved.first ? saved.second.c_str() : "");
#else
            if (saved.first) ::setenv(k, saved.second.c_str(), 1);
            else ::unsetenv(k);
#endif
        };
        const auto s_fp4 = save_env("EXTENSA_PREFILL_FP4_TC");
        const auto s_fp8 = save_env("EXTENSA_PREFILL_FP8_TC");
        const auto s_det = save_env("EXTENSA_DETERMINISTIC_PREFILL");

        EXTENSA_ASSERT(set_process_env_var("EXTENSA_PREFILL_FP4_TC", "1"));
        EXTENSA_ASSERT(set_process_env_var("EXTENSA_DETERMINISTIC_PREFILL", "0"));
        std::string warn;
        EXTENSA_ASSERT(enforce_dump_hidden_env(/*fp8_tc=*/false, &warn));
        EXTENSA_ASSERT(!warn.empty());
        const char* v_fp4 = std::getenv("EXTENSA_PREFILL_FP4_TC");
        const char* v_fp8 = std::getenv("EXTENSA_PREFILL_FP8_TC");
        const char* v_det = std::getenv("EXTENSA_DETERMINISTIC_PREFILL");
        EXTENSA_ASSERT(v_fp4 && std::string(v_fp4) == "0");
        EXTENSA_ASSERT(v_fp8 && std::string(v_fp8) == "0");
        EXTENSA_ASSERT(v_det && std::string(v_det) == "1");

        EXTENSA_ASSERT(enforce_dump_hidden_env(/*fp8_tc=*/true, &warn));
        EXTENSA_ASSERT(warn.empty());
        v_fp8 = std::getenv("EXTENSA_PREFILL_FP8_TC");
        EXTENSA_ASSERT(v_fp8 && std::string(v_fp8) == "1");

        restore_env("EXTENSA_PREFILL_FP4_TC", s_fp4);
        restore_env("EXTENSA_PREFILL_FP8_TC", s_fp8);
        restore_env("EXTENSA_DETERMINISTIC_PREFILL", s_det);
    }

    // 2. Tail-chunking planner & multi-chunk index mapping (Trap 2: ZERO dropped tail tokens!)
    {
        auto check_full_coverage = [](uint32_t seq_len, const std::vector<DumpChunkSegment>& segs) {
            uint32_t cursor = 0u;
            for (const auto& s : segs) {
                EXTENSA_ASSERT(s.len > 0u);
                EXTENSA_ASSERT(s.seq_off == cursor);
                cursor += s.len;
            }
            EXTENSA_ASSERT(cursor == seq_len);
        };

        // Short prompt (< 96): all decode chunks
        const auto s64 = plan_dump_hidden_chunks(64u, 16384u, 96u, 16u, false);
        check_full_coverage(64u, s64);
        for (const auto& s : s64) EXTENSA_ASSERT(!s.use_gpu_prefill && s.len <= 16u);

        // Multi-chunk with <96-token tail: 16384 + 17 = 16401
        const auto s16401 = plan_dump_hidden_chunks(16401u, 16384u, 96u, 16u, false);
        check_full_coverage(16401u, s16401);
        EXTENSA_ASSERT(s16401.size() == 3u);
        EXTENSA_ASSERT(s16401[0].use_gpu_prefill && s16401[0].seq_off == 0u && s16401[0].len == 16384u);
        EXTENSA_ASSERT(!s16401[1].use_gpu_prefill && s16401[1].seq_off == 16384u && s16401[1].len == 16u);
        EXTENSA_ASSERT(!s16401[2].use_gpu_prefill && s16401[2].seq_off == 16400u && s16401[2].len == 1u);

        // Two GPU chunks + 32-token tail: 32800
        const auto s32800 = plan_dump_hidden_chunks(32800u, 16384u, 96u, 16u, false);
        check_full_coverage(32800u, s32800);
        EXTENSA_ASSERT(s32800[0].use_gpu_prefill && s32800[1].use_gpu_prefill);
        EXTENSA_ASSERT(!s32800[2].use_gpu_prefill && !s32800[3].use_gpu_prefill);

        // Parity-decode B=8 mode: every chunk <= 8 and !use_gpu_prefill
        const auto s_dec = plan_dump_hidden_chunks(2053u, 16384u, 96u, 8u, true);
        check_full_coverage(2053u, s_dec);
        for (const auto& s : s_dec) EXTENSA_ASSERT(!s.use_gpu_prefill && s.len <= 8u);

        // End-to-end tap overlap & scored-row index mapping across GPU chunks + <96 tail
        constexpr uint32_t kSeq = 200u;
        constexpr uint32_t kTapStart = 40u;
        constexpr uint32_t kTapLen = kSeq - kTapStart;
        const std::vector<uint32_t> scored = {10u, 40u, 95u, 96u, 191u, 192u, 199u};
        const auto segs = plan_dump_hidden_chunks(kSeq, 96u, 96u, 8u, false);
        check_full_coverage(kSeq, segs);
        EXTENSA_ASSERT(segs.size() == 3u && segs[0].use_gpu_prefill && segs[1].use_gpu_prefill && !segs[2].use_gpu_prefill);

        std::vector<int32_t> tap_hits(kTapLen, 0);
        std::vector<int32_t> score_hits(scored.size(), 0);
        const std::vector<uint32_t> layers = {19u, 23u, 27u, 31u, 35u};
        HiddenDumpChunkSink root{};
        root.tap_layers = layers.data();
        root.num_taps = static_cast<uint32_t>(layers.size());
        root.tap_span_start = kTapStart;
        root.tap_span_len = kTapLen;
        root.scored_positions = scored.data();
        root.total_scored = static_cast<uint32_t>(scored.size());

        EXTENSA_ASSERT(root.tap_slot_for_layer(19u) == 0);
        EXTENSA_ASSERT(root.tap_slot_for_layer(35u) == 4);
        EXTENSA_ASSERT(root.tap_slot_for_layer(20u) == -1);

        for (const auto& seg : segs) {
            const HiddenDumpChunkSink sub = root.sub_slice(seg.seq_off);
            uint32_t l_start = 0u, l_cnt = 0u, d_start = 0u;
            if (compute_chunk_tap_overlap(sub.seq_offset, seg.len, sub.tap_span_start, sub.tap_span_len,
                                          l_start, l_cnt, d_start)) {
                for (uint32_t i = 0u; i < l_cnt; ++i) {
                    const uint32_t global_tok = sub.seq_offset + l_start + i;
                    EXTENSA_ASSERT(global_tok == kTapStart + d_start + i);
                    tap_hits[d_start + i] += 1;
                }
            }
            std::vector<std::pair<uint32_t, uint32_t>> pairs;
            collect_chunk_scored_rows(sub.seq_offset, seg.len, sub.scored_positions, sub.total_scored, pairs);
            for (const auto& [local_row, global_idx] : pairs) {
                EXTENSA_ASSERT(sub.seq_offset + local_row == scored[global_idx]);
                score_hits[global_idx] += 1;
            }
        }
        for (int32_t h : tap_hits) EXTENSA_ASSERT(h == 1);
        for (int32_t h : score_hits) EXTENSA_ASSERT(h == 1);
    }

    // 3. Binary shard writer & reader round-trip (both BF16 and FP8 taps) + malformed rejection
    {
        const auto dir =
            fs::temp_directory_path() / ("extensa_dumphidden_" + std::to_string(extensa::compat::current_pid()));
        fs::create_directories(dir);
        const std::vector<uint32_t> layers = {19u, 23u, 27u, 31u, 35u};
        constexpr uint32_t H = 16u;

        for (bool use_fp8 : {false, true}) {
            const std::string sp = (dir / (use_fp8 ? "shard_fp8.bin" : "shard_bf16.bin")).string();
            const uint32_t flags =
                (use_fp8 ? kHiddenFlagTapFp8 : 0u) | kHiddenFlagFp8Tc | kHiddenFlagDeterministicPrefill;
            HiddenShardWriter w;
            std::string err;
            EXTENSA_ASSERT_MSG(w.open(sp, flags, H, layers, err), err.c_str());

            for (uint64_t sid = 0ull; sid < 2ull; ++sid) {
                const uint32_t seq_len = (sid == 0ull) ? 12u : 20u;
                const uint32_t tap_start = (sid == 0ull) ? 0u : 4u;
                const uint32_t tap_len = seq_len - tap_start;
                std::vector<int32_t> toks(seq_len);
                std::vector<uint8_t> mask(seq_len, 0u);
                uint32_t num_scored = 0u;
                for (uint32_t i = 0u; i < seq_len; ++i) {
                    toks[i] = static_cast<int32_t>(100u + sid * 50u + i);
                    if (i >= seq_len / 2u) {
                        mask[i] = 1u;
                        ++num_scored;
                    }
                }
                HiddenDumpOutput out{};
                out.seq_len = seq_len;
                out.tap_span_start = tap_start;
                out.tap_span_len = tap_len;
                out.num_taps = static_cast<uint32_t>(layers.size());
                out.num_scored = num_scored;
                out.hidden_size = H;
                out.tap_fp8 = use_fp8;
                const size_t tap_elems = static_cast<size_t>(tap_len) * layers.size() * H;
                if (use_fp8) {
                    out.taps_fp8.resize(tap_elems);
                    for (size_t i = 0; i < tap_elems; ++i) out.taps_fp8[i] = static_cast<uint8_t>((i * 13u + sid) & 0x7Eu);
                    out.tap_scales.resize(static_cast<size_t>(tap_len) * layers.size());
                    for (size_t i = 0; i < out.tap_scales.size(); ++i) out.tap_scales[i] = 0.01f * static_cast<float>(i + 1u);
                } else {
                    out.taps_bf16.resize(tap_elems);
                    for (size_t i = 0; i < tap_elems; ++i) out.taps_bf16[i] = static_cast<uint16_t>(0x3F80u + (i & 31u));
                }
                out.final_hidden_bf16.resize(static_cast<size_t>(num_scored) * H);
                for (size_t i = 0; i < out.final_hidden_bf16.size(); ++i) {
                    out.final_hidden_bf16[i] = static_cast<uint16_t>(0x4000u + ((i + sid) & 63u));
                }
                EXTENSA_ASSERT_MSG(w.write_sequence(sid, toks, mask, out, err), err.c_str());
            }
            EXTENSA_ASSERT_MSG(w.finalize(err), err.c_str());
            EXTENSA_ASSERT(w.header().num_sequences == 2ull);
            EXTENSA_ASSERT(w.header().total_tokens == 32ull);
            EXTENSA_ASSERT(w.header().total_scored == 16ull);

            HiddenShardReader r;
            EXTENSA_ASSERT_MSG(r.open(sp, err), err.c_str());
            EXTENSA_ASSERT(r.header().num_sequences == 2ull);
            EXTENSA_ASSERT(r.header().total_tokens == 32ull);
            EXTENSA_ASSERT(r.header().total_scored == 16ull);
            EXTENSA_ASSERT(r.header().hidden_size == H);
            EXTENSA_ASSERT(r.header().num_taps == 5u && r.header().tap_layers[4] == 35u);

            HiddenShardSequence s0, s1, s_eof;
            EXTENSA_ASSERT_MSG(r.read_next(s0, err), err.c_str());
            EXTENSA_ASSERT(s0.header.seq_id == 0ull && s0.header.seq_len == 12u && s0.header.tap_span_start == 0u);
            EXTENSA_ASSERT(s0.token_ids[0] == 100 && s0.scored_mask[6] == 1u && s0.data.final_hidden_bf16[0] == 0x4000u);
            EXTENSA_ASSERT_MSG(r.read_next(s1, err), err.c_str());
            EXTENSA_ASSERT(s1.header.seq_id == 1ull && s1.header.seq_len == 20u && s1.header.tap_span_start == 4u);
            EXTENSA_ASSERT(s1.token_ids[0] == 150 && s1.data.tap_span_len == 16u && s1.data.num_scored == 10u);
            EXTENSA_ASSERT(!r.read_next(s_eof, err));
        }

        // Reject shard header with W4A4 FP4-TC bit set
        {
            const std::string bad_path = (dir / "bad_w4a4.bin").string();
            HiddenShardHeader bad{};
            bad.hidden_size = H;
            bad.num_taps = 5u;
            bad.flags = kHiddenFlagFp4Tc | kHiddenFlagDeterministicPrefill;
            std::ofstream ofs(bad_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(&bad), sizeof(bad));
            ofs.close();
            HiddenShardReader r;
            std::string err;
            EXTENSA_ASSERT(!r.open(bad_path, err));
        }

        fs::remove_all(dir);
    }

    std::printf("[PASS] dump-hidden CPU tests (EXTHID01 BF16/FP8 round-trip, W4A4/deterministic guards, multi-chunk & <96 tail index mapping)\n");
}

}  // namespace extensa::tests
