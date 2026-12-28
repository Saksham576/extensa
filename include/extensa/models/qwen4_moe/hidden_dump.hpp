#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace extensa::models::qwen4_moe {

// Binary shard format v1 for `extensa dump-hidden` (contiguous sequential shards, little-endian).
// Layout of shard_XXXXX.bin:
//   [HiddenShardHeader (80 bytes)]
//   Repeated `num_sequences` times:
//     [HiddenSeqHeader (32 bytes)]
//     [token_ids:    int32_t[seq_len]]
//     [scored_mask:  uint8_t[seq_len]]            (0 or 1; count of non-zero entries == num_scored)
//     If (flags & kHiddenFlagTapFp8) == 0:
//       [taps_bf16:  uint16_t[tap_span_len * num_taps * hidden_size]]
//     Else:
//       [taps_fp8:   uint8_t[tap_span_len * num_taps * hidden_size]]  (FP8 E4M3)
//       [tap_scales: float[tap_span_len * num_taps]]                  (F32 row scale per (tok, tap))
//     [final_hidden: uint16_t[num_scored * hidden_size]]              (BF16, ascending scored positions)

inline constexpr char kHiddenShardMagic[8] = {'E', 'X', 'T', 'H', 'I', 'D', '0', '1'};
inline constexpr uint32_t kHiddenShardVersion = 1u;
inline constexpr uint32_t kHiddenShardMaxTaps = 8u;

inline constexpr uint32_t kHiddenFlagTapFp8 = 1u << 0;
inline constexpr uint32_t kHiddenFlagParityDecode = 1u << 1;
inline constexpr uint32_t kHiddenFlagFp4Tc = 1u << 2;  // MUST remain 0 (W4A4 prefill forbidden!)
inline constexpr uint32_t kHiddenFlagFp8Tc = 1u << 3;
inline constexpr uint32_t kHiddenFlagDeterministicPrefill = 1u << 4;

struct HiddenShardHeader {
    char magic[8]{'E', 'X', 'T', 'H', 'I', 'D', '0', '1'};
    uint32_t version{kHiddenShardVersion};
    uint32_t flags{0u};
    uint32_t hidden_size{0u};
    uint32_t num_taps{0u};
    uint32_t tap_layers[kHiddenShardMaxTaps]{};
    uint64_t num_sequences{0ull};
    uint64_t total_tokens{0ull};
    uint64_t total_scored{0ull};
};

static_assert(sizeof(HiddenShardHeader) == 80u, "HiddenShardHeader must be 80 bytes with zero padding");
static_assert(offsetof(HiddenShardHeader, version) == 8u);
static_assert(offsetof(HiddenShardHeader, flags) == 12u);
static_assert(offsetof(HiddenShardHeader, hidden_size) == 16u);
static_assert(offsetof(HiddenShardHeader, num_taps) == 20u);
static_assert(offsetof(HiddenShardHeader, tap_layers) == 24u);
static_assert(offsetof(HiddenShardHeader, num_sequences) == 56u);
static_assert(offsetof(HiddenShardHeader, total_tokens) == 64u);
static_assert(offsetof(HiddenShardHeader, total_scored) == 72u);

struct HiddenSeqHeader {
    uint64_t seq_id{0ull};
    uint32_t seq_len{0u};
    uint32_t tap_span_start{0u};
    uint32_t tap_span_len{0u};
    uint32_t num_scored{0u};
    uint32_t reserved0{0u};
    uint32_t reserved1{0u};
};

static_assert(sizeof(HiddenSeqHeader) == 32u, "HiddenSeqHeader must be 32 bytes with zero padding");
static_assert(offsetof(HiddenSeqHeader, seq_len) == 8u);
static_assert(offsetof(HiddenSeqHeader, tap_span_start) == 12u);
static_assert(offsetof(HiddenSeqHeader, tap_span_len) == 16u);
static_assert(offsetof(HiddenSeqHeader, num_scored) == 20u);

inline bool validate_dump_hidden_flags(uint32_t flags, std::string& err) {
    if ((flags & kHiddenFlagFp4Tc) != 0u) {
        err = "dump-hidden forbids W4A4 FP4-TC MoE prefill (kHiddenFlagFp4Tc must be 0)";
        return false;
    }
    if ((flags & kHiddenFlagParityDecode) == 0u && (flags & kHiddenFlagDeterministicPrefill) == 0u) {
        err = "dump-hidden prefill mode requires deterministic prefill (kHiddenFlagDeterministicPrefill must be 1)";
        return false;
    }
    return true;
}

inline bool validate_hidden_shard_header(const HiddenShardHeader& hdr, std::string& err) {
    if (std::memcmp(hdr.magic, kHiddenShardMagic, sizeof(kHiddenShardMagic)) != 0) {
        err = "invalid hidden shard magic";
        return false;
    }
    if (hdr.version != kHiddenShardVersion) {
        err = "unsupported hidden shard version: " + std::to_string(hdr.version);
        return false;
    }
    if (hdr.hidden_size == 0u) {
        err = "hidden shard has hidden_size == 0";
        return false;
    }
    if (hdr.num_taps == 0u || hdr.num_taps > kHiddenShardMaxTaps) {
        err = "hidden shard num_taps out of range: " + std::to_string(hdr.num_taps);
        return false;
    }
    return validate_dump_hidden_flags(hdr.flags, err);
}

inline bool set_process_env_var(const char* name, const char* value) {
#ifdef _WIN32
    return _putenv_s(name, value) == 0;
#else
    return ::setenv(name, value, 1) == 0;
#endif
}

// Enforce mandatory dump-hidden numerics invariants in the process environment:
//   - EXTENSA_PREFILL_FP4_TC=0         (MANDATORY: W4A16 MoE prefill, never W4A4!)
//   - EXTENSA_DETERMINISTIC_PREFILL=1  (MANDATORY: order-independent exact routed-MoE sum)
//   - EXTENSA_PREFILL_FP8_TC=0|1       (controlled by --fp8-tc flag)
inline bool enforce_dump_hidden_env(bool fp8_tc, std::string* out_warning = nullptr) {
    if (out_warning) out_warning->clear();
    if (const char* prev = std::getenv("EXTENSA_PREFILL_FP4_TC"); prev && prev[0] != '\0' && std::atoi(prev) != 0) {
        if (out_warning) {
            *out_warning = "EXTENSA_PREFILL_FP4_TC=" + std::string(prev) +
                           " overridden to 0 (W4A4 prefill is forbidden in dump-hidden)";
        }
    }
    if (!set_process_env_var("EXTENSA_PREFILL_FP4_TC", "0")) return false;
    if (!set_process_env_var("EXTENSA_DETERMINISTIC_PREFILL", "1")) return false;
    if (!set_process_env_var("EXTENSA_PREFILL_FP8_TC", fp8_tc ? "1" : "0")) return false;
    return true;
}

struct HiddenDumpRequest {
    std::vector<uint32_t> tap_layers{19u, 23u, 27u, 31u, 35u};
    uint32_t tap_span_start{0u};
    std::vector<uint32_t> scored_positions;  // sorted ascending sequence-global indices in [0, seq_len)
    bool tap_fp8{true};                      // true = FP8 E4M3 + F32 per-(tok,tap) scale; false = BF16
    bool parity_decode_b8{false};            // true = run forward_chunk(B<=8) across entire sequence
    uint32_t parity_chunk{8u};               // forward_chunk width for parity_decode_b8 (1..8; 1 = B=1 noise floor)
};

struct HiddenDumpOutput {
    uint32_t seq_len{0u};
    uint32_t tap_span_start{0u};
    uint32_t tap_span_len{0u};
    uint32_t num_taps{0u};
    uint32_t num_scored{0u};
    uint32_t hidden_size{0u};
    bool tap_fp8{true};
    std::vector<uint16_t> taps_bf16;          // [tap_span_len, num_taps, hidden_size] when !tap_fp8
    std::vector<uint8_t> taps_fp8;            // [tap_span_len, num_taps, hidden_size] when tap_fp8
    std::vector<float> tap_scales;            // [tap_span_len, num_taps] when tap_fp8
    std::vector<uint16_t> final_hidden_bf16;  // [num_scored, hidden_size]
    uint32_t gpu_prefill_rows{0u};            // tokens that actually ran through forward_prefill_gpu
    uint32_t chunk_rows{0u};                  // tokens that ran through forward_chunk (decode path / fallback)
};

// Chunk-level capture sink passed down through forward_prefill_gpu / forward_chunk so multi-chunking,
// recursive run_split(), and <96-token forward_chunk() tails map every token cleanly without dropping tails.
struct HiddenDumpChunkSink {
    const uint32_t* tap_layers{nullptr};
    uint32_t num_taps{0u};
    uint32_t seq_offset{0u};       // sequence-global index of local token 0 in this chunk
    uint32_t tap_span_start{0u};   // sequence-global first token whose taps are stored
    uint32_t tap_span_len{0u};     // total tokens in dst_taps_*
    bool tap_fp8{true};
    uint16_t* dst_taps_bf16{nullptr};
    uint8_t* dst_taps_fp8{nullptr};
    float* dst_tap_scales{nullptr};
    const uint32_t* scored_positions{nullptr};
    uint32_t total_scored{0u};
    uint16_t* dst_final_hidden_bf16{nullptr};
    // Tokens that forward_prefill_gpu handed to its internal chunked fallback (tiny VRAM pool). Shared by every
    // sub_slice so the dump caller can keep them out of GPU-prefill coverage. Null outside dump-hidden.
    uint32_t* fallback_chunk_rows{nullptr};

    int tap_slot_for_layer(uint32_t layer_id) const {
        for (uint32_t i = 0u; i < num_taps; ++i) {
            if (tap_layers[i] == layer_id) return static_cast<int>(i);
        }
        return -1;
    }

    HiddenDumpChunkSink sub_slice(uint32_t local_off) const {
        HiddenDumpChunkSink s = *this;
        s.seq_offset += local_off;
        return s;
    }
};

// Compute overlap between a chunk [chunk_seq_off, chunk_seq_off + chunk_len) and the requested tap span
// [tap_span_start, tap_span_start + tap_span_len). Returns true if the overlap is non-empty.
inline bool compute_chunk_tap_overlap(uint32_t chunk_seq_off,
                                      uint32_t chunk_len,
                                      uint32_t tap_span_start,
                                      uint32_t tap_span_len,
                                      uint32_t& out_local_start,
                                      uint32_t& out_local_cnt,
                                      uint32_t& out_dst_start) {
    out_local_start = 0u;
    out_local_cnt = 0u;
    out_dst_start = 0u;
    if (chunk_len == 0u || tap_span_len == 0u) return false;
    const uint64_t c0 = chunk_seq_off;
    const uint64_t c1 = c0 + chunk_len;
    const uint64_t t0 = tap_span_start;
    const uint64_t t1 = t0 + tap_span_len;
    const uint64_t ov0 = std::max(c0, t0);
    const uint64_t ov1 = std::min(c1, t1);
    if (ov0 >= ov1) return false;
    out_local_start = static_cast<uint32_t>(ov0 - c0);
    out_local_cnt = static_cast<uint32_t>(ov1 - ov0);
    out_dst_start = static_cast<uint32_t>(ov0 - t0);
    return true;
}

// Collect all (local_row_idx, global_scored_idx) pairs for sorted ascending scored_positions that fall inside
// [chunk_seq_off, chunk_seq_off + chunk_len).
inline void collect_chunk_scored_rows(uint32_t chunk_seq_off,
                                      uint32_t chunk_len,
                                      const uint32_t* scored_positions,
                                      uint32_t total_scored,
                                      std::vector<std::pair<uint32_t, uint32_t>>& out_pairs) {
    out_pairs.clear();
    if (!scored_positions || total_scored == 0u || chunk_len == 0u) return;
    const uint32_t c0 = chunk_seq_off;
    const uint64_t c1 = static_cast<uint64_t>(c0) + chunk_len;
    const uint32_t* begin = scored_positions;
    const uint32_t* end = scored_positions + total_scored;
    const uint32_t* it = std::lower_bound(begin, end, c0);
    while (it != end && static_cast<uint64_t>(*it) < c1) {
        const uint32_t local_row = *it - c0;
        const uint32_t global_idx = static_cast<uint32_t>(it - begin);
        out_pairs.emplace_back(local_row, global_idx);
        ++it;
    }
}

struct DumpChunkSegment {
    uint32_t seq_off{0u};
    uint32_t len{0u};
    bool use_gpu_prefill{false};
};

// Pure partitioning planner for dump-hidden sequences (handles multi-chunking, <96-token tails, and B=8 parity decode).
inline std::vector<DumpChunkSegment> plan_dump_hidden_chunks(uint32_t seq_len,
                                                             uint32_t max_gpu_chunk,
                                                             uint32_t gpu_prefill_min,
                                                             uint32_t decode_chunk_width,
                                                             bool parity_decode_b8) {
    std::vector<DumpChunkSegment> segs;
    if (seq_len == 0u) return segs;
    const uint32_t dec_w = std::max<uint32_t>(1u, decode_chunk_width);
    if (parity_decode_b8) {
        for (uint32_t off = 0u; off < seq_len; off += dec_w) {
            const uint32_t c = std::min<uint32_t>(dec_w, seq_len - off);
            segs.push_back(DumpChunkSegment{off, c, false});
        }
        return segs;
    }
    const uint32_t gpu_min = std::max<uint32_t>(1u, gpu_prefill_min);
    const uint32_t gpu_max = (max_gpu_chunk >= gpu_min) ? max_gpu_chunk : 0u;
    uint32_t off = 0u;
    while (off < seq_len) {
        const uint32_t rem = seq_len - off;
        if (gpu_max >= gpu_min && rem >= gpu_min) {
            const uint32_t c = std::min<uint32_t>(gpu_max, rem);
            segs.push_back(DumpChunkSegment{off, c, true});
            off += c;
        } else {
            const uint32_t c = std::min<uint32_t>(dec_w, rem);
            segs.push_back(DumpChunkSegment{off, c, false});
            off += c;
        }
    }
    return segs;
}

class HiddenShardWriter {
public:
    HiddenShardWriter() = default;
    ~HiddenShardWriter() { close_quiet(); }

    HiddenShardWriter(const HiddenShardWriter&) = delete;
    HiddenShardWriter& operator=(const HiddenShardWriter&) = delete;

    bool open(const std::string& path,
              uint32_t flags,
              uint32_t hidden_size,
              const std::vector<uint32_t>& tap_layers,
              std::string& err) {
        close_quiet();
        if (tap_layers.empty() || tap_layers.size() > kHiddenShardMaxTaps) {
            err = "HiddenShardWriter: invalid tap_layers count";
            return false;
        }
        hdr_ = HiddenShardHeader{};
        std::memcpy(hdr_.magic, kHiddenShardMagic, sizeof(kHiddenShardMagic));
        hdr_.version = kHiddenShardVersion;
        hdr_.flags = flags;
        hdr_.hidden_size = hidden_size;
        hdr_.num_taps = static_cast<uint32_t>(tap_layers.size());
        for (size_t i = 0; i < tap_layers.size(); ++i) hdr_.tap_layers[i] = tap_layers[i];
        if (!validate_hidden_shard_header(hdr_, err)) return false;

        ofs_.open(path, std::ios::binary | std::ios::trunc);
        if (!ofs_) {
            err = "HiddenShardWriter: cannot open " + path;
            return false;
        }
        ofs_.write(reinterpret_cast<const char*>(&hdr_), sizeof(hdr_));
        if (!ofs_) {
            err = "HiddenShardWriter: failed writing header to " + path;
            ofs_.close();
            return false;
        }
        path_ = path;
        bytes_written_ = sizeof(hdr_);
        open_ = true;
        return true;
    }

    bool write_sequence(uint64_t seq_id,
                        const std::vector<int32_t>& token_ids,
                        const std::vector<uint8_t>& scored_mask,
                        const HiddenDumpOutput& out,
                        std::string& err) {
        if (!open_) {
            err = "HiddenShardWriter: shard is not open";
            return false;
        }
        if (token_ids.size() != out.seq_len || scored_mask.size() != out.seq_len) {
            err = "HiddenShardWriter: token_ids / scored_mask length mismatch";
            return false;
        }
        if (out.hidden_size != hdr_.hidden_size || out.num_taps != hdr_.num_taps) {
            err = "HiddenShardWriter: hidden_size or num_taps mismatch";
            return false;
        }
        const bool fp8 = (hdr_.flags & kHiddenFlagTapFp8) != 0u;
        if (out.tap_fp8 != fp8) {
            err = "HiddenShardWriter: tap_fp8 mismatch with shard header";
            return false;
        }
        const size_t tap_elems =
            static_cast<size_t>(out.tap_span_len) * out.num_taps * out.hidden_size;
        const size_t scale_elems = static_cast<size_t>(out.tap_span_len) * out.num_taps;
        const size_t hid_elems = static_cast<size_t>(out.num_scored) * out.hidden_size;
        if (fp8) {
            if (out.taps_fp8.size() != tap_elems || out.tap_scales.size() != scale_elems) {
                err = "HiddenShardWriter: FP8 taps / scales buffer size mismatch";
                return false;
            }
        } else {
            if (out.taps_bf16.size() != tap_elems) {
                err = "HiddenShardWriter: BF16 taps buffer size mismatch";
                return false;
            }
        }
        if (out.final_hidden_bf16.size() != hid_elems) {
            err = "HiddenShardWriter: final_hidden_bf16 buffer size mismatch";
            return false;
        }

        HiddenSeqHeader sh{};
        sh.seq_id = seq_id;
        sh.seq_len = out.seq_len;
        sh.tap_span_start = out.tap_span_start;
        sh.tap_span_len = out.tap_span_len;
        sh.num_scored = out.num_scored;

        auto write_bytes = [&](const void* ptr, size_t nbytes) -> bool {
            if (nbytes == 0u) return true;
            ofs_.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(nbytes));
            bytes_written_ += nbytes;
            return static_cast<bool>(ofs_);
        };

        if (!write_bytes(&sh, sizeof(sh)) ||
            !write_bytes(token_ids.data(), token_ids.size() * sizeof(int32_t)) ||
            !write_bytes(scored_mask.data(), scored_mask.size() * sizeof(uint8_t))) {
            err = "HiddenShardWriter: failed writing sequence metadata";
            return false;
        }
        if (fp8) {
            if (!write_bytes(out.taps_fp8.data(), out.taps_fp8.size() * sizeof(uint8_t)) ||
                !write_bytes(out.tap_scales.data(), out.tap_scales.size() * sizeof(float))) {
                err = "HiddenShardWriter: failed writing FP8 taps";
                return false;
            }
        } else {
            if (!write_bytes(out.taps_bf16.data(), out.taps_bf16.size() * sizeof(uint16_t))) {
                err = "HiddenShardWriter: failed writing BF16 taps";
                return false;
            }
        }
        if (!write_bytes(out.final_hidden_bf16.data(), out.final_hidden_bf16.size() * sizeof(uint16_t))) {
            err = "HiddenShardWriter: failed writing final_hidden_bf16";
            return false;
        }

        hdr_.num_sequences += 1ull;
        hdr_.total_tokens += out.seq_len;
        hdr_.total_scored += out.num_scored;
        return true;
    }

    bool finalize(std::string& err) {
        if (!open_) return true;
        ofs_.seekp(0, std::ios::beg);
        ofs_.write(reinterpret_cast<const char*>(&hdr_), sizeof(hdr_));
        ofs_.flush();
        const bool ok = static_cast<bool>(ofs_);
        ofs_.close();
        open_ = false;
        if (!ok) {
            err = "HiddenShardWriter: failed patching shard header on " + path_;
            return false;
        }
        return true;
    }

    bool is_open() const { return open_; }
    const HiddenShardHeader& header() const { return hdr_; }
    uint64_t bytes_written() const { return bytes_written_; }
    const std::string& path() const { return path_; }

private:
    void close_quiet() {
        if (open_) {
            ofs_.close();
            open_ = false;
        }
    }

    std::ofstream ofs_;
    std::string path_;
    HiddenShardHeader hdr_{};
    uint64_t bytes_written_{0ull};
    bool open_{false};
};

struct HiddenShardSequence {
    HiddenSeqHeader header{};
    std::vector<int32_t> token_ids;
    std::vector<uint8_t> scored_mask;
    HiddenDumpOutput data;
};

class HiddenShardReader {
public:
    bool open(const std::string& path, std::string& err) {
        ifs_.close();
        ifs_.open(path, std::ios::binary);
        if (!ifs_) {
            err = "HiddenShardReader: cannot open " + path;
            return false;
        }
        ifs_.read(reinterpret_cast<char*>(&hdr_), sizeof(hdr_));
        if (!ifs_ || ifs_.gcount() != static_cast<std::streamsize>(sizeof(hdr_))) {
            err = "HiddenShardReader: truncated header in " + path;
            ifs_.close();
            return false;
        }
        if (!validate_hidden_shard_header(hdr_, err)) {
            ifs_.close();
            return false;
        }
        seq_read_ = 0ull;
        return true;
    }

    bool read_next(HiddenShardSequence& out, std::string& err) {
        if (seq_read_ >= hdr_.num_sequences) return false;
        HiddenSeqHeader sh{};
        ifs_.read(reinterpret_cast<char*>(&sh), sizeof(sh));
        if (!ifs_ || ifs_.gcount() != static_cast<std::streamsize>(sizeof(sh))) {
            err = "HiddenShardReader: truncated sequence header";
            return false;
        }
        if (sh.tap_span_start > sh.seq_len || sh.tap_span_len > sh.seq_len - sh.tap_span_start ||
            sh.num_scored > sh.seq_len) {
            err = "HiddenShardReader: invalid sequence header bounds";
            return false;
        }
        out = HiddenShardSequence{};
        out.header = sh;
        out.token_ids.resize(sh.seq_len);
        out.scored_mask.resize(sh.seq_len);

        const bool fp8 = (hdr_.flags & kHiddenFlagTapFp8) != 0u;
        out.data.seq_len = sh.seq_len;
        out.data.tap_span_start = sh.tap_span_start;
        out.data.tap_span_len = sh.tap_span_len;
        out.data.num_taps = hdr_.num_taps;
        out.data.num_scored = sh.num_scored;
        out.data.hidden_size = hdr_.hidden_size;
        out.data.tap_fp8 = fp8;

        const size_t tap_elems =
            static_cast<size_t>(sh.tap_span_len) * hdr_.num_taps * hdr_.hidden_size;
        const size_t scale_elems = static_cast<size_t>(sh.tap_span_len) * hdr_.num_taps;
        const size_t hid_elems = static_cast<size_t>(sh.num_scored) * hdr_.hidden_size;

        auto read_bytes = [&](void* ptr, size_t nbytes) -> bool {
            if (nbytes == 0u) return true;
            ifs_.read(reinterpret_cast<char*>(ptr), static_cast<std::streamsize>(nbytes));
            return static_cast<bool>(ifs_) && ifs_.gcount() == static_cast<std::streamsize>(nbytes);
        };

        if (!read_bytes(out.token_ids.data(), out.token_ids.size() * sizeof(int32_t)) ||
            !read_bytes(out.scored_mask.data(), out.scored_mask.size() * sizeof(uint8_t))) {
            err = "HiddenShardReader: truncated token_ids or scored_mask";
            return false;
        }
        if (fp8) {
            out.data.taps_fp8.resize(tap_elems);
            out.data.tap_scales.resize(scale_elems);
            if (!read_bytes(out.data.taps_fp8.data(), tap_elems * sizeof(uint8_t)) ||
                !read_bytes(out.data.tap_scales.data(), scale_elems * sizeof(float))) {
                err = "HiddenShardReader: truncated FP8 taps";
                return false;
            }
        } else {
            out.data.taps_bf16.resize(tap_elems);
            if (!read_bytes(out.data.taps_bf16.data(), tap_elems * sizeof(uint16_t))) {
                err = "HiddenShardReader: truncated BF16 taps";
                return false;
            }
        }
        out.data.final_hidden_bf16.resize(hid_elems);
        if (!read_bytes(out.data.final_hidden_bf16.data(), hid_elems * sizeof(uint16_t))) {
            err = "HiddenShardReader: truncated final_hidden_bf16";
            return false;
        }
        ++seq_read_;
        return true;
    }

    const HiddenShardHeader& header() const { return hdr_; }
    uint64_t sequences_read() const { return seq_read_; }

private:
    std::ifstream ifs_;
    HiddenShardHeader hdr_{};
    uint64_t seq_read_{0ull};
};

}  // namespace extensa::models::qwen4_moe
