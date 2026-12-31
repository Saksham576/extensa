#include "../support/http_test_client.hpp"
#include "../support/scoped_env.hpp"
#include "../support/temp_dir.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/json.hpp"
#include "extensa/server/anthropic_protocol.hpp"
#include "extensa/server/gemini_protocol.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/mistral_protocol.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace extensa;
using namespace extensa::server;
using namespace extensa::tokenizer;

std::string b64_encode(std::string_view in) {
    static constexpr char kChars[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t i = 0; i < in.size(); i += 3) {
        uint32_t v = 0;
        for (size_t k = 0; k < 3; ++k) {
            v = (v << 8) | (i + k < in.size() ? static_cast<uint8_t>(in[i + k]) : 0u);
        }
        for (size_t k = 0; k < 4; ++k) {
            out += (i + k > in.size()) ? '=' : kChars[(v >> (18 - 6 * k)) & 63u];
        }
    }
    return out;
}

void load_synthetic_tekken(TiktokenTokenizer& tok) {
    static constexpr const char* kPattern =
        R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+)"
        R"(|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*)"
        R"(|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    const std::vector<std::string> merges = {
        "he", "ll", "hell", "hello", "ok", "get", "Final", "Answer", "Done", "now", "produce",
    };
    std::vector<std::string> vocab;
    vocab.reserve(256 + merges.size());
    for (int i = 0; i < 256; ++i) vocab.emplace_back(1, static_cast<char>(i));
    vocab.insert(vocab.end(), merges.begin(), merges.end());

    const size_t total = 1000u + vocab.size();
    std::string text = "{\"config\":{\"pattern\":" + json_quote(kPattern) +
                       ",\"default_vocab_size\":" + std::to_string(total) +
                       ",\"default_num_special_tokens\":1000,\"version\":\"v15\"},\"vocab\":[";
    for (size_t r = 0; r < vocab.size(); ++r) {
        text += std::string(r ? "," : "") + "{\"rank\":" + std::to_string(r) +
                ",\"token_bytes\":\"" + b64_encode(vocab[r]) + "\"}";
    }
    text += "],\"special_tokens\":[";
    const std::pair<int, const char*> specials[] = {
        {0, "<unk>"}, {1, "<s>"}, {2, "</s>"}, {3, "[INST]"}, {4, "[/INST]"},
        {5, "[AVAILABLE_TOOLS]"}, {6, "[/AVAILABLE_TOOLS]"}, {7, "[TOOL_RESULTS]"},
        {8, "[/TOOL_RESULTS]"}, {9, "[TOOL_CALLS]"}, {10, "[IMG]"},
        {17, "[SYSTEM_PROMPT]"}, {18, "[/SYSTEM_PROMPT]"}, {32, "[ARGS]"},
        {33, "[CALL_ID]"}, {34, "[THINK]"}, {35, "[/THINK]"},
        {36, "[MODEL_SETTINGS]"}, {37, "[/MODEL_SETTINGS]"},
    };
    for (size_t i = 0; i < std::size(specials); ++i) {
        text += std::string(i ? "," : "") + "{\"rank\":" + std::to_string(specials[i].first) +
                ",\"token_str\":" + json_quote(specials[i].second) + "}";
    }
    text += "]}";

    const tests::TempDir temp("extensa-thinking-tekken");
    std::ofstream(temp.path() / "tekken.json", std::ios::binary) << text;
    std::string err;
    const bool ok = tok.load(temp.path().string(), err);
    EXTENSA_ASSERT_MSG(ok, err.c_str());
}

void load_synthetic_qwen4(TiktokenTokenizer& tok) {
    const tests::TempDir temp("extensa-thinking-qwen4");
    std::string model;
    for (int i = 0; i < 256; ++i) {
        model += b64_encode(std::string(1, static_cast<char>(i))) + " " + std::to_string(i) + "\n";
    }
    std::ofstream(temp.path() / "tiktoken.model", std::ios::binary) << model;
    std::ofstream(temp.path() / "tokenizer_config.json", std::ios::binary)
        << R"({"added_tokens_decoder": {
            "248044": {"content": "<|endoftext|>"},
            "248045": {"content": "<|im_start|>"},
            "248046": {"content": "<|im_end|>"},
            "248058": {"content": "<tool_call>"},
            "248059": {"content": "</tool_call>"},
            "248068": {"content": "<think>"},
            "248069": {"content": "</think>"}}})";
    std::string err;
    const bool ok = tok.load(temp.path().string(), err);
    EXTENSA_ASSERT_MSG(ok, err.c_str());
}

// KV-verifying mock ServeEngine supporting both non-speculative and multi-token speculative steps.
// Switches from `think_script` to `answer_script` the moment `think_end_id` is forwarded into the KV cache,
// verifying that KV history remains 100% synchronized across speculative batches, wrap-up cue injection,
// and closing think token handoff.
struct ThinkingMockEngine {
    mutable std::mutex mu;
    int32_t eos_id{2};
    int32_t think_end_id{35};
    bool has_drafter{false};
    uint32_t max_spec_batch{4};

    // Per-request scripts and state:
    std::vector<int32_t> think_script;
    std::vector<int32_t> answer_script;
    std::vector<std::vector<int32_t>> masked_rankings;
    size_t think_pos{0};
    size_t answer_pos{0};
    size_t masked_pos{0};
    bool saw_think_end_forwarded{false};

    // Recorded observations:
    std::vector<int32_t> prompt;
    std::vector<int32_t> kv_tokens;
    std::vector<std::pair<int32_t, bool>> forwarded_tokens;  // (token, compute_logits)
    uint32_t spec_calls{0};
    uint32_t single_calls{0};
    uint32_t max_spec_rem_seen{0};
    uint32_t spec_calls_after_think_end{0};
    bool first_sample_grammar_active{false};
    bool saw_first_sample{false};
    ServeEngineStats stats{};

    void reset_for_request() {
        think_script.clear();
        answer_script.clear();
        masked_rankings.clear();
        think_pos = 0;
        answer_pos = 0;
        masked_pos = 0;
        saw_think_end_forwarded = false;
        prompt.clear();
        kv_tokens.clear();
        forwarded_tokens.clear();
        spec_calls = 0;
        single_calls = 0;
        max_spec_rem_seen = 0;
        spec_calls_after_think_end = 0;
        first_sample_grammar_active = false;
        saw_first_sample = false;
    }

    int32_t next_script_token() {
        if (saw_think_end_forwarded) {
            return answer_pos < answer_script.size() ? answer_script[answer_pos++] : eos_id;
        }
        return think_pos < think_script.size() ? think_script[think_pos++] : eos_id;
    }

    void forward_one(int32_t tok, bool compute_logits) {
        kv_tokens.push_back(tok);
        forwarded_tokens.emplace_back(tok, compute_logits);
        if (tok == think_end_id) saw_think_end_forwarded = true;
    }
};

ServeEngine bind_mock(ThinkingMockEngine* st, bool enable_sample_allowed = true) {
    ServeEngine e;
    e.ctx = st;
    e.max_ctx_fn = [](const void*) -> uint32_t { return 16384u; };
    e.current_pos_fn = [](const void* p) -> int32_t {
        const auto* s = static_cast<const ThinkingMockEngine*>(p);
        std::lock_guard<std::mutex> lk(s->mu);
        return static_cast<int32_t>(s->kv_tokens.size());
    };
    e.active_expert_slots_fn = [](const void*) -> uint32_t { return 0u; };
    e.has_drafter_fn = [](const void* p) -> bool {
        const auto* s = static_cast<const ThinkingMockEngine*>(p);
        std::lock_guard<std::mutex> lk(s->mu);
        return s->has_drafter;
    };
    e.get_stats_fn = [](const void* p) {
        const auto* s = static_cast<const ThinkingMockEngine*>(p);
        std::lock_guard<std::mutex> lk(s->mu);
        return s->stats;
    };
    e.is_cuda_healthy_fn = [](const void*) { return true; };
    e.prefill_cached_fn = [](void* p, const std::vector<int32_t>& ids, uint32_t& cached, std::string&,
                             uint32_t, const std::vector<uint32_t>&, CancelCheck, bool*) -> bool {
        auto* s = static_cast<ThinkingMockEngine*>(p);
        std::lock_guard<std::mutex> lk(s->mu);
        s->prompt = ids;
        s->kv_tokens = ids;
        cached = 0;
        return true;
    };
    e.forward_token_fn = [](void* p, int32_t tok, bool compute_logits, std::string&) -> bool {
        auto* s = static_cast<ThinkingMockEngine*>(p);
        std::lock_guard<std::mutex> lk(s->mu);
        s->forward_one(tok, compute_logits);
        return true;
    };
    e.forward_token_and_sample_fn = [](void* p, int32_t tok, const SamplingParams&,
                                       const std::vector<int32_t>& generated, int32_t& out, std::string&,
                                       const JsonGrammarRunner*, ToolChoiceRunner*) -> bool {
        auto* s = static_cast<ThinkingMockEngine*>(p);
        std::lock_guard<std::mutex> lk(s->mu);
        // Verify exact KV sync invariant: before forwarding `tok`, kv_tokens has prompt + generated[0..N-2].
        EXTENSA_ASSERT(s->kv_tokens.size() == s->prompt.size() + generated.size() - 1u);
        EXTENSA_ASSERT(tok == generated.back());
        ++s->single_calls;
        s->forward_one(tok, /*compute_logits=*/true);
        out = s->next_script_token();
        return true;
    };
    e.sample_next_fn = [](void* p, const SamplingParams&, const std::vector<int32_t>&, int32_t& out, std::string&,
                          const JsonGrammarRunner* grammar, ToolChoiceRunner*) -> bool {
        auto* s = static_cast<ThinkingMockEngine*>(p);
        std::lock_guard<std::mutex> lk(s->mu);
        if (!s->saw_first_sample) {
            s->saw_first_sample = true;
            s->first_sample_grammar_active = (grammar != nullptr && grammar->is_active());
        }
        out = s->next_script_token();
        return true;
    };
    if (enable_sample_allowed) {
        e.sample_allowed_fn = [](void* p, const SamplingParams&, const std::vector<int32_t>&,
                                 TokenAllowFn allow, int32_t& out, std::string&) -> bool {
            auto* s = static_cast<ThinkingMockEngine*>(p);
            std::lock_guard<std::mutex> lk(s->mu);
            out = -1;
            if (s->masked_pos < s->masked_rankings.size()) {
                for (int32_t id : s->masked_rankings[s->masked_pos++]) {
                    if (allow(id)) {
                        out = id;
                        return true;
                    }
                }
            }
            return true;
        };
    }
    e.speculative_step_fn = [](void* p, int32_t anchor, uint32_t max_new, const SamplingParams&,
                               const std::vector<int32_t>& generated, std::vector<int32_t>& out, std::string&,
                               JsonGrammarRunner*, ToolChoiceRunner*) -> bool {
        auto* s = static_cast<ThinkingMockEngine*>(p);
        std::lock_guard<std::mutex> lk(s->mu);
        // Verify exact KV sync invariant entering speculative_step.
        EXTENSA_ASSERT(s->kv_tokens.size() == s->prompt.size() + generated.size() - 1u);
        EXTENSA_ASSERT(anchor == generated.back());
        ++s->spec_calls;
        if (max_new > s->max_spec_rem_seen) s->max_spec_rem_seen = max_new;
        if (anchor == s->think_end_id || s->saw_think_end_forwarded) ++s->spec_calls_after_think_end;

        out.clear();
        const uint32_t n = std::min(max_new, s->max_spec_batch);
        // Forward anchor (predicts out[0]), then forward out[0..n-2] (leaving out[n-1] un-forwarded,
        // matching real Mistral5Engine and Qwen4Engine speculative_step KV semantics!).
        s->forward_one(anchor, /*compute_logits=*/true);
        for (uint32_t i = 0; i < n; ++i) {
            const int32_t t = s->next_script_token();
            out.push_back(t);
            if (t == s->eos_id) break;
            if (i + 1u < n) {
                s->forward_one(t, /*compute_logits=*/true);
            }
        }
        return true;
    };
    return e;
}

std::string post_http(uint16_t port, const std::string& path, const std::string& body) {
    const std::string req = "POST " + path + " HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n" +
                            "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
    return tests::send_loopback_http(port, req);
}

std::string body_of(const std::string& raw) {
    const size_t p = raw.find("\r\n\r\n");
    return p == std::string::npos ? std::string{} : raw.substr(p + 4u);
}

void test_helpers_and_protocol_parsing() {
    // 1. Answer reserve calculation: min(2048, max_tokens / 4) and explicit disable/override.
    EXTENSA_ASSERT(compute_thinking_answer_reserve(16384u) == 2048u);
    EXTENSA_ASSERT(compute_thinking_answer_reserve(8192u) == 2048u);
    EXTENSA_ASSERT(compute_thinking_answer_reserve(4096u) == 1024u);
    EXTENSA_ASSERT(compute_thinking_answer_reserve(1024u) == 256u);
    EXTENSA_ASSERT(compute_thinking_answer_reserve(100u) == 25u);
    EXTENSA_ASSERT(compute_thinking_answer_reserve(3u) == 0u);
    EXTENSA_ASSERT(compute_thinking_answer_reserve(8192u, 0u) == 0u);
    EXTENSA_ASSERT(compute_thinking_answer_reserve(1000u, 500u) == 500u);
    EXTENSA_ASSERT(compute_thinking_answer_reserve(1000u, 5000u) == 1000u);

    // 2. Paragraph / sentence boundary detection.
    for (std::string_view ok : {"\n", "\n\n", ".\n", "step 1\n", ".", ". ", "done.", "why?", "yes!", "。\t"}) {
        EXTENSA_ASSERT_MSG(is_thinking_wrap_boundary(ok), std::string(ok).c_str());
    }
    for (std::string_view no : {"", " ", "\t", "word", "3.14", ".bar", "foo,", "semi;", "a b"}) {
        EXTENSA_ASSERT_MSG(!is_thinking_wrap_boundary(no), std::string(no).c_str());
    }

    // 3. Effort normalization & template mapping parity for Qwen4 vs Mistral 5.
    EXTENSA_ASSERT(normalize_reasoning_effort("off") == "off");
    EXTENSA_ASSERT(normalize_reasoning_effort("none") == "off");
    EXTENSA_ASSERT(normalize_reasoning_effort("disabled") == "off");
    EXTENSA_ASSERT(normalize_reasoning_effort("0") == "off");
    EXTENSA_ASSERT(qwen4_template_effort("off") == "off");
    EXTENSA_ASSERT(mistral5_template_effort("off") == "low");
    EXTENSA_ASSERT(mistral5_template_effort("minimal") == "low");
    EXTENSA_ASSERT(mistral5_template_effort("low") == "low");
    EXTENSA_ASSERT(mistral5_template_effort("medium") == "high");
    EXTENSA_ASSERT(mistral5_template_effort("high") == "high");
    EXTENSA_ASSERT(mistral5_template_effort("xhigh") == "max");
    EXTENSA_ASSERT(mistral5_template_effort("max") == "max");

    // 4. Anthropic thinking.budget_tokens parsing.
    {
        AnthropicDefaults defs;
        AnthropicRequest req;
        std::string etype, emsg;
        const std::string body = R"({
            "max_tokens": 8192,
            "thinking": {"type": "enabled", "budget_tokens": 4096},
            "messages": [{"role": "user", "content": "hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(body, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.max_thinking_tokens.has_value() && *req.max_thinking_tokens == 4096u);
        EXTENSA_ASSERT(req.chat_opts.reasoning_effort == "low");  // prompt head preserved

        const std::string no_budget = R"({
            "max_tokens": 8192,
            "thinking": {"type": "enabled"},
            "messages": [{"role": "user", "content": "hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(no_budget, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(!req.max_thinking_tokens.has_value());

        const std::string disabled = R"({
            "max_tokens": 8192,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "hi"}]
        })";
        EXTENSA_ASSERT_MSG(parse_anthropic_messages_request(disabled, defs, req, etype, emsg), emsg.c_str());
        EXTENSA_ASSERT(req.chat_opts.reasoning_effort == "off" && !req.max_thinking_tokens.has_value());
    }

    // 5. Gemini thinkingBudget parsing.
    {
        GeminiRequest req;
        std::string err;
        EXTENSA_ASSERT_MSG(parse_gemini_request(
            R"({"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"thinkingConfig":{"thinkingBudget":3072}}})",
            {}, req, err), err.c_str());
        EXTENSA_ASSERT(req.max_thinking_tokens.has_value() && *req.max_thinking_tokens == 3072u);
        EXTENSA_ASSERT(req.chat_opts.reasoning_effort == "medium");

        EXTENSA_ASSERT_MSG(parse_gemini_request(
            R"({"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"thinkingConfig":{"thinking_budget":2048,"thinking_level":"HIGH"}}})",
            {}, req, err), err.c_str());
        EXTENSA_ASSERT(req.max_thinking_tokens.has_value() && *req.max_thinking_tokens == 2048u);
        EXTENSA_ASSERT(req.chat_opts.reasoning_effort == "high");

        EXTENSA_ASSERT_MSG(parse_gemini_request(
            R"({"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"thinkingConfig":{"thinkingBudget":-1}}})",
            {}, req, err), err.c_str());
        EXTENSA_ASSERT(!req.max_thinking_tokens.has_value());

        EXTENSA_ASSERT_MSG(parse_gemini_request(
            R"({"contents":[{"parts":[{"text":"hi"}]}],"generationConfig":{"thinkingConfig":{"thinkingBudget":0}}})",
            {}, req, err), err.c_str());
        EXTENSA_ASSERT(req.chat_opts.reasoning_effort == "off" && !req.max_thinking_tokens.has_value());
    }
}

void test_mistral5_thinking_controls_server() {
    constexpr int32_t kEos = 2;
    constexpr int32_t kCalls = 9;
    constexpr int32_t kArgs = 32;
    constexpr int32_t kThinkOpen = 34;
    constexpr int32_t kThinkClose = 35;

    TiktokenTokenizer tok;
    load_synthetic_tekken(tok);
    ThinkingMockEngine st;
    st.eos_id = kEos;
    st.think_end_id = kThinkClose;
    ServeEngine eng = bind_mock(&st, /*enable_sample_allowed=*/true);

    std::mutex mu;
    std::condition_variable cv;
    uint16_t port = 0;
    ServerConfig cfg;
    cfg.port = 0;
    cfg.model_id = "mistral5-nano";
    cfg.default_effort = "high";
    ServerHooks hooks;
    hooks.ensure_awake = [&](std::string&) -> ServeEngine* { return &eng; };
    hooks.is_awake = [] { return true; };
    hooks.peek_engine = [&]() -> ServeEngine* { return &eng; };
    hooks.on_listening = [&](uint16_t p) {
        {
            std::lock_guard<std::mutex> lk(mu);
            port = p;
        }
        cv.notify_all();
    };
    std::string srv_err;
    int srv_rc = -1;
    std::thread srv([&] { srv_rc = run_openai_server(hooks, tok, cfg, srv_err); });
    {
        std::unique_lock<std::mutex> lk(mu);
        EXTENSA_ASSERT(cv.wait_for(lk, std::chrono::seconds(5), [&] { return port != 0; }));
    }

    const int32_t t_ok = tok.encode("ok").at(0);
    const int32_t t_a = tok.encode("a").at(0);
    const int32_t t_dot = tok.encode(".").at(0);
    const int32_t t_nl = tok.encode("\n").at(0);

    // (a1) True reasoning_effort="off" via sample_allowed_fn masks [THINK] (34) at token 0.
    {
        {
            std::lock_guard<std::mutex> lk(st.mu);
            st.reset_for_request();
            st.masked_rankings = {{kThinkOpen, t_ok}};
            st.think_script = {kEos};
        }
        const std::string raw = post_http(
            port, "/v1/chat/completions",
            R"({"model":"mistral5-nano","max_tokens":64,"reasoning_effort":"off","messages":[{"role":"user","content":"hi"}]})");
        EXTENSA_ASSERT_MSG(raw.starts_with("HTTP/1.1 200"), raw.c_str());
        const auto j = json::parse(body_of(raw));
        EXTENSA_ASSERT(j.ok);
        const auto& msg = j.value.get("choices")->as_array()[0].get("message");
        EXTENSA_ASSERT(msg->get("content")->as_string() == "ok");
        EXTENSA_ASSERT(msg->get("reasoning_content") == nullptr);
        EXTENSA_ASSERT(j.value.get("usage")->get("completion_tokens_details")->get("reasoning_tokens")->as_i64() == 0);
        // Tekken [MODEL_SETTINGS] keeps in-distribution "low" while token 0 masks [THINK].
        std::lock_guard<std::mutex> lk(st.mu);
        EXTENSA_ASSERT(tok.decode(st.prompt).find(R"([MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS])") !=
                       std::string::npos);
    }

    // (a2) reasoning_effort="low" and "high" still allow [THINK] (34) at token 0.
    for (const char* effort : {"low", "high"}) {
        {
            std::lock_guard<std::mutex> lk(st.mu);
            st.reset_for_request();
            st.think_script = {kThinkOpen, t_a, kThinkClose};
            st.answer_script = {t_ok, kEos};
        }
        const std::string raw = post_http(
            port, "/v1/chat/completions",
            std::string(R"({"model":"mistral5-nano","max_tokens":64,"reasoning_effort":")") + effort +
                R"(","messages":[{"role":"user","content":"hi"}]})");
        EXTENSA_ASSERT_MSG(raw.starts_with("HTTP/1.1 200"), raw.c_str());
        const auto j = json::parse(body_of(raw));
        EXTENSA_ASSERT(j.ok);
        const auto& msg = j.value.get("choices")->as_array()[0].get("message");
        EXTENSA_ASSERT(msg->get("reasoning_content")->as_string() == "a");
        EXTENSA_ASSERT(msg->get("content")->as_string() == "ok");
        EXTENSA_ASSERT(j.value.get("usage")->get("completion_tokens_details")->get("reasoning_tokens")->as_i64() == 1);
    }

    // (a3) True reasoning_effort="off" fallback without sample_allowed_fn resamples past [THINK].
    {
        auto saved_fn = eng.sample_allowed_fn;
        {
            std::lock_guard<std::mutex> lk(st.mu);
            eng.sample_allowed_fn = nullptr;
            st.reset_for_request();
            st.think_script = {kThinkOpen, kThinkOpen, t_ok, kEos};
        }
        const std::string raw = post_http(
            port, "/v1/chat/completions",
            R"({"model":"mistral5-nano","max_tokens":64,"reasoning_effort":"none","messages":[{"role":"user","content":"hi"}]})");
        {
            std::lock_guard<std::mutex> lk(st.mu);
            eng.sample_allowed_fn = saved_fn;
        }
        EXTENSA_ASSERT_MSG(raw.starts_with("HTTP/1.1 200"), raw.c_str());
        const auto j = json::parse(body_of(raw));
        EXTENSA_ASSERT(j.ok);
        const auto& msg = j.value.get("choices")->as_array()[0].get("message");
        EXTENSA_ASSERT(msg->get("content")->as_string() == "ok");
        EXTENSA_ASSERT(msg->get("reasoning_content") == nullptr);
    }

    // (a4) True reasoning_effort="off" with tool_choice="required" forces [TOOL_CALLS] without [THINK].
    {
        {
            std::lock_guard<std::mutex> lk(st.mu);
            st.reset_for_request();
            st.masked_rankings = {{kThinkOpen, kCalls}, {tok.encode("get").at(0)}};
            st.think_script = tok.encode("{}");
            st.think_script.push_back(kEos);
        }
        const std::string raw = post_http(
            port, "/v1/chat/completions",
            R"({"model":"mistral5-nano","max_tokens":64,"reasoning_effort":"off","tool_choice":"required",)"
            R"("tools":[{"type":"function","function":{"name":"get","parameters":{"type":"object"}}}],)"
            R"("messages":[{"role":"user","content":"hi"}]})");
        EXTENSA_ASSERT_MSG(raw.starts_with("HTTP/1.1 200"), raw.c_str());
        const auto j = json::parse(body_of(raw));
        EXTENSA_ASSERT(j.ok);
        const auto& choice = j.value.get("choices")->as_array()[0];
        EXTENSA_ASSERT(choice.get("finish_reason")->as_string() == "tool_calls");
        EXTENSA_ASSERT(choice.get("message")->get("reasoning_content") == nullptr);
        EXTENSA_ASSERT(choice.get("message")->get("tool_calls")->as_array()[0].get("function")->get("name")->as_string() == "get");
        // Verify [THINK] never entered KV.
        std::lock_guard<std::mutex> lk(st.mu);
        EXTENSA_ASSERT(std::find(st.kv_tokens.begin(), st.kv_tokens.end(), kThinkOpen) == st.kv_tokens.end());
        (void) kArgs;
    }

    // (a5) True reasoning_effort="off" with response_format=json_object activates grammar on token 0 immediately.
    {
        {
            std::lock_guard<std::mutex> lk(st.mu);
            st.reset_for_request();
            st.think_script = tok.encode("{}");
            st.think_script.push_back(kEos);
        }
        const std::string raw = post_http(
            port, "/v1/chat/completions",
            R"({"model":"mistral5-nano","max_tokens":64,"reasoning_effort":"off",)"
            R"("response_format":{"type":"json_object"},"messages":[{"role":"user","content":"hi"}]})");
        EXTENSA_ASSERT_MSG(raw.starts_with("HTTP/1.1 200"), raw.c_str());
        std::lock_guard<std::mutex> lk(st.mu);
        EXTENSA_ASSERT(st.first_sample_grammar_active);
    }

    // (b1) OpenAI validation: negative / non-integer max_thinking_tokens & thinking_token_budget -> HTTP 400.
    for (const char* bad_field : {
             R"("max_thinking_tokens":-1)",
             R"("max_thinking_tokens":"10")",
             R"("thinking_token_budget":-5)",
             R"("thinking_token_budget":1.5)",
         }) {
        {
            std::lock_guard<std::mutex> lk(st.mu);
            st.reset_for_request();
        }
        const std::string raw = post_http(
            port, "/v1/chat/completions",
            std::string(R"({"model":"mistral5-nano","max_tokens":64,)") + bad_field +
                R"(,"messages":[{"role":"user","content":"hi"}]})");
        EXTENSA_ASSERT_MSG(raw.starts_with("HTTP/1.1 400"), raw.c_str());
    }

    // (b2) Soft-to-hard budget-forcing: waits for sentence boundary '.', injects wrap-up cue + [/THINK] (35),
    // cleanly transitions out of thinking and produces final answer.
    {
        {
            std::lock_guard<std::mutex> lk(st.mu);
            st.reset_for_request();
            st.has_drafter = false;
            // [THINK] + 8 'a' (crosses budget=8) + 2 'a' + '.' (boundary!) + trailing 'a's that MUST NOT run
            st.think_script.push_back(kThinkOpen);
            for (int i = 0; i < 10; ++i) st.think_script.push_back(t_a);
            st.think_script.push_back(t_dot);
            for (int i = 0; i < 50; ++i) st.think_script.push_back(t_a);
            st.answer_script = tok.encode("Final");
            st.answer_script.push_back(kEos);
        }

        const std::string raw = post_http(
            port, "/v1/chat/completions",
            R"({"model":"mistral5-nano","max_tokens":256,"max_thinking_tokens":8,)"
            R"("messages":[{"role":"user","content":"solve"}]})");
        EXTENSA_ASSERT_MSG(raw.starts_with("HTTP/1.1 200"), raw.c_str());
        const auto j = json::parse(body_of(raw));
        EXTENSA_ASSERT(j.ok);
        const auto& choice = j.value.get("choices")->as_array()[0];
        const auto* msg = choice.get("message");
        EXTENSA_ASSERT(choice.get("finish_reason")->as_string() == "stop");
        EXTENSA_ASSERT_MSG(msg->get("content")->as_string() == "Final",
                           msg->get("content")->as_string().c_str());
        const std::string reasoning = msg->get("reasoning_content")->as_string();
        // Kept the 10 'a's + '.' boundary, then injected the wrap-up cue before [/THINK].
        EXTENSA_ASSERT_MSG(reasoning.starts_with("aaaaaaaaaa."), reasoning.c_str());
        EXTENSA_ASSERT_MSG(reasoning.find("final response") != std::string::npos ||
                               reasoning.find("Now answering.") != std::string::npos,
                           reasoning.c_str());
        // Exact [/THINK] (ID 35) was forwarded to the engine, transitioning into answer mode.
        std::lock_guard<std::mutex> lk(st.mu);
        EXTENSA_ASSERT(st.saw_think_end_forwarded);
    }

    // (b3) Soft-to-hard 64-token hard cut when no sentence/paragraph boundary occurs.
    {
        {
            std::lock_guard<std::mutex> lk(st.mu);
            st.reset_for_request();
            st.has_drafter = false;
            st.think_script.push_back(kThinkOpen);
            for (int i = 0; i < 200; ++i) st.think_script.push_back(t_a);
            st.answer_script = tok.encode("Answer");
            st.answer_script.push_back(kEos);
        }

        const std::string raw = post_http(
            port, "/v1/chat/completions",
            R"({"model":"mistral5-nano","max_tokens":512,"thinking_token_budget":5,)"
            R"("messages":[{"role":"user","content":"solve"}]})");
        EXTENSA_ASSERT_MSG(raw.starts_with("HTTP/1.1 200"), raw.c_str());
        const auto j = json::parse(body_of(raw));
        EXTENSA_ASSERT(j.ok);
        const auto* msg = j.value.get("choices")->as_array()[0].get("message");
        EXTENSA_ASSERT(msg->get("content")->as_string() == "Answer");
        const std::string reasoning = msg->get("reasoning_content")->as_string();
        // Exactly 5 + 64 = 69 'a's before the wrap-up cue starts with '\n'.
        const size_t nl_pos = reasoning.find('\n');
        EXTENSA_ASSERT_MSG(nl_pos == 69u, ("expected 69 before wrap cue, got " + std::to_string(nl_pos)).c_str());
    }

    // (b4) Speculative decoding: cleanly exits speculative batching into single-token wait, injects cue + [/THINK]
    // with ZERO KV/position desync, then resumes speculative_step on [/THINK] for the final answer!
    {
        {
            std::lock_guard<std::mutex> lk(st.mu);
            st.reset_for_request();
            st.has_drafter = true;
            st.max_spec_batch = 4u;
            st.think_script.push_back(kThinkOpen);
            for (int i = 0; i < 14; ++i) st.think_script.push_back(t_a);
            st.think_script.push_back(t_nl);  // paragraph boundary at reasoning token 15 (3 after budget=12)
            for (int i = 0; i < 100; ++i) st.think_script.push_back(t_a);
            st.answer_script = tok.encode("Done");
            st.answer_script.push_back(kEos);
        }

        const std::string raw = post_http(
            port, "/v1/chat/completions",
            R"({"model":"mistral5-nano","max_tokens":512,"max_thinking_tokens":12,)"
            R"("messages":[{"role":"user","content":"spec"}]})");
        EXTENSA_ASSERT_MSG(raw.starts_with("HTTP/1.1 200"), raw.c_str());
        const auto j = json::parse(body_of(raw));
        EXTENSA_ASSERT(j.ok);
        const auto* msg = j.value.get("choices")->as_array()[0].get("message");
        EXTENSA_ASSERT(msg->get("content")->as_string() == "Done");
        const std::string reasoning = msg->get("reasoning_content")->as_string();
        EXTENSA_ASSERT_MSG(reasoning.starts_with("aaaaaaaaaaaaaa\n"), reasoning.c_str());
        // Speculative batches ran before budget AND resumed after [/THINK], while single-token decode handled wait!
        std::lock_guard<std::mutex> lk(st.mu);
        EXTENSA_ASSERT(st.spec_calls >= 2u);
        EXTENSA_ASSERT(st.single_calls == 3u);  // 2 'a' + 1 '\n' during the boundary wait
        EXTENSA_ASSERT(st.spec_calls_after_think_end >= 1u);
        EXTENSA_ASSERT(st.saw_think_end_forwarded);
    }

    // (b5) Always-on answer reserve min(2048, max_tokens / 4) protects final answer even with NO explicit budget!
    {
        {
            std::lock_guard<std::mutex> lk(st.mu);
            st.reset_for_request();
            st.has_drafter = true;
            st.max_spec_batch = 4u;
            st.think_script.push_back(kThinkOpen);
            for (int i = 0; i < 200; ++i) st.think_script.push_back((i % 7 == 6) ? t_dot : t_a);
            st.answer_script = tok.encode("Done");
            st.answer_script.push_back(kEos);
        }

        // max_tokens=120 -> answer_reserve=30; [THINK] must close before starving the answer!
        const std::string raw = post_http(
            port, "/v1/chat/completions",
            R"({"model":"mistral5-nano","max_tokens":120,"messages":[{"role":"user","content":"tight"}]})");
        EXTENSA_ASSERT_MSG(raw.starts_with("HTTP/1.1 200"), raw.c_str());
        const auto j = json::parse(body_of(raw));
        EXTENSA_ASSERT(j.ok);
        const auto& choice = j.value.get("choices")->as_array()[0];
        EXTENSA_ASSERT(choice.get("finish_reason")->as_string() == "stop");
        EXTENSA_ASSERT(choice.get("message")->get("content")->as_string() == "Done");
        std::lock_guard<std::mutex> lk(st.mu);
        EXTENSA_ASSERT(st.saw_think_end_forwarded);
    }

    // (b6) EXTENSA_MAX_THINKING_TOKENS env default + explicit request override to 0 (unlimited).
    {
        const tests::ScopedEnv env_budget("EXTENSA_MAX_THINKING_TOKENS", "6");
        {
            std::lock_guard<std::mutex> lk(st.mu);
            st.reset_for_request();
            st.has_drafter = false;
            st.think_script.push_back(kThinkOpen);
            for (int i = 0; i < 6; ++i) st.think_script.push_back(t_a);
            st.think_script.push_back(t_dot);
            for (int i = 0; i < 40; ++i) st.think_script.push_back(t_a);
            st.answer_script = tok.encode("ok");
            st.answer_script.push_back(kEos);
        }

        const std::string raw_env = post_http(
            port, "/v1/chat/completions",
            R"({"model":"mistral5-nano","max_tokens":256,"messages":[{"role":"user","content":"env"}]})");
        EXTENSA_ASSERT_MSG(raw_env.starts_with("HTTP/1.1 200"), raw_env.c_str());
        const auto j_env = json::parse(body_of(raw_env));
        EXTENSA_ASSERT(j_env.ok);
        EXTENSA_ASSERT(j_env.value.get("choices")->as_array()[0].get("message")->get("content")->as_string() == "ok");
        {
            std::lock_guard<std::mutex> lk(st.mu);
            EXTENSA_ASSERT(st.saw_think_end_forwarded);

            // Explicit max_thinking_tokens=0 overrides EXTENSA_MAX_THINKING_TOKENS=6.
            st.reset_for_request();
            st.think_script.push_back(kThinkOpen);
            for (int i = 0; i < 12; ++i) st.think_script.push_back(t_a);
            st.think_script.push_back(kThinkClose);
            st.answer_script = tok.encode("ok");
            st.answer_script.push_back(kEos);
        }
        const std::string raw_zero = post_http(
            port, "/v1/chat/completions",
            R"({"model":"mistral5-nano","max_tokens":256,"max_thinking_tokens":0,)"
            R"("messages":[{"role":"user","content":"override"}]})");
        EXTENSA_ASSERT_MSG(raw_zero.starts_with("HTTP/1.1 200"), raw_zero.c_str());
        const auto j_zero = json::parse(body_of(raw_zero));
        EXTENSA_ASSERT(j_zero.ok);
        EXTENSA_ASSERT(j_zero.value.get("choices")->as_array()[0].get("message")->get("reasoning_content")->as_string() ==
                       "aaaaaaaaaaaa");
        EXTENSA_ASSERT(j_zero.value.get("choices")->as_array()[0].get("message")->get("content")->as_string() == "ok");
    }

    // (c1) Anthropic /v1/messages budget_tokens enforcement end-to-end.
    {
        {
            std::lock_guard<std::mutex> lk(st.mu);
            st.reset_for_request();
            st.has_drafter = false;
            st.think_script.push_back(kThinkOpen);
            for (int i = 0; i < 8; ++i) st.think_script.push_back(t_a);
            st.think_script.push_back(t_dot);
            for (int i = 0; i < 50; ++i) st.think_script.push_back(t_a);
            st.answer_script = tok.encode("Final");
            st.answer_script.push_back(kEos);
        }

        const std::string raw = post_http(
            port, "/v1/messages",
            R"({"model":"mistral5-nano","max_tokens":256,"thinking":{"type":"enabled","budget_tokens":8},)"
            R"("messages":[{"role":"user","content":"anth"}]})");
        EXTENSA_ASSERT_MSG(raw.starts_with("HTTP/1.1 200"), raw.c_str());
        const auto j = json::parse(body_of(raw));
        EXTENSA_ASSERT(j.ok);
        const auto& content = j.value.get("content")->as_array();
        EXTENSA_ASSERT(content.size() == 2u);
        EXTENSA_ASSERT(content[0].get("type")->as_string() == "thinking");
        EXTENSA_ASSERT(content[1].get("type")->as_string() == "text");
        EXTENSA_ASSERT(content[1].get("text")->as_string() == "Final");
        std::lock_guard<std::mutex> lk(st.mu);
        EXTENSA_ASSERT(st.saw_think_end_forwarded);
    }

    // (c2) Gemini :generateContent thinkingBudget enforcement end-to-end.
    {
        {
            std::lock_guard<std::mutex> lk(st.mu);
            st.reset_for_request();
            st.has_drafter = false;
            st.think_script.push_back(kThinkOpen);
            for (int i = 0; i < 8; ++i) st.think_script.push_back(t_a);
            st.think_script.push_back(t_dot);
            for (int i = 0; i < 50; ++i) st.think_script.push_back(t_a);
            st.answer_script = tok.encode("Done");
            st.answer_script.push_back(kEos);
        }

        const std::string raw = post_http(
            port, "/v1beta/models/mistral5-nano:generateContent",
            R"({"contents":[{"parts":[{"text":"gem"}]}],)"
            R"("generationConfig":{"maxOutputTokens":256,"thinkingConfig":{"includeThoughts":true,"thinkingBudget":8}}})");
        EXTENSA_ASSERT_MSG(raw.starts_with("HTTP/1.1 200"), raw.c_str());
        const auto j = json::parse(body_of(raw));
        EXTENSA_ASSERT(j.ok);
        const auto& parts = j.value.get("candidates")->as_array()[0].get("content")->get("parts")->as_array();
        EXTENSA_ASSERT(parts.size() == 2u);
        EXTENSA_ASSERT(parts[0].get("thought")->as_bool());
        EXTENSA_ASSERT(parts[1].get("text")->as_string() == "Done");
        std::lock_guard<std::mutex> lk(st.mu);
        EXTENSA_ASSERT(st.saw_think_end_forwarded);
    }

    // (c3) OpenAI /v1/responses reasoning.budget_tokens enforcement end-to-end.
    {
        {
            std::lock_guard<std::mutex> lk(st.mu);
            st.reset_for_request();
            st.has_drafter = false;
            st.think_script.push_back(kThinkOpen);
            for (int i = 0; i < 8; ++i) st.think_script.push_back(t_a);
            st.think_script.push_back(t_dot);
            for (int i = 0; i < 50; ++i) st.think_script.push_back(t_a);
            st.answer_script = tok.encode("ok");
            st.answer_script.push_back(kEos);
        }

        const std::string raw = post_http(
            port, "/v1/responses",
            R"({"model":"mistral5-nano","max_output_tokens":256,"reasoning":{"effort":"high","budget_tokens":8},"input":"resp"})");
        EXTENSA_ASSERT_MSG(raw.starts_with("HTTP/1.1 200"), raw.c_str());
        const auto j = json::parse(body_of(raw));
        EXTENSA_ASSERT(j.ok);
        EXTENSA_ASSERT(j.value.get("output_text")->as_string() == "ok");
        std::lock_guard<std::mutex> lk(st.mu);
        EXTENSA_ASSERT(st.saw_think_end_forwarded);
    }

    request_server_stop();
    srv.join();
    EXTENSA_ASSERT_MSG(srv_rc == 0, srv_err.c_str());
    cfg.host = "invalid";
    EXTENSA_ASSERT(run_openai_server(hooks, tok, cfg, srv_err) == 1);
}

void test_qwen4_thinking_controls_server() {
    constexpr int32_t kEos = 248046;
    constexpr int32_t kThinkEnd = 248069;

    TiktokenTokenizer tok;
    load_synthetic_qwen4(tok);
    ThinkingMockEngine st;
    st.eos_id = kEos;
    st.think_end_id = kThinkEnd;
    ServeEngine eng = bind_mock(&st, /*enable_sample_allowed=*/true);

    std::mutex mu;
    std::condition_variable cv;
    uint16_t port = 0;
    ServerConfig cfg;
    cfg.port = 0;
    cfg.model_id = "qwen4-35b-a3b";
    cfg.default_effort = "high";
    ServerHooks hooks;
    hooks.ensure_awake = [&](std::string&) -> ServeEngine* { return &eng; };
    hooks.is_awake = [] { return true; };
    hooks.peek_engine = [&]() -> ServeEngine* { return &eng; };
    hooks.on_listening = [&](uint16_t p) {
        {
            std::lock_guard<std::mutex> lk(mu);
            port = p;
        }
        cv.notify_all();
    };
    std::string srv_err;
    int srv_rc = -1;
    std::thread srv([&] { srv_rc = run_openai_server(hooks, tok, cfg, srv_err); });
    {
        std::unique_lock<std::mutex> lk(mu);
        EXTENSA_ASSERT(cv.wait_for(lk, std::chrono::seconds(5), [&] { return port != 0; }));
    }

    // (q1) Qwen4 reasoning_effort="off" pre-closes <think></think> in prompt and answers directly.
    {
        {
            std::lock_guard<std::mutex> lk(st.mu);
            st.reset_for_request();
            st.think_script = {'H', 'i', kEos};
        }
        const std::string raw = post_http(
            port, "/v1/chat/completions",
            R"({"model":"qwen4-35b-a3b","max_tokens":64,"reasoning_effort":"off","messages":[{"role":"user","content":"hi"}]})");
        EXTENSA_ASSERT_MSG(raw.starts_with("HTTP/1.1 200"), raw.c_str());
        const auto j = json::parse(body_of(raw));
        EXTENSA_ASSERT(j.ok);
        const auto* msg = j.value.get("choices")->as_array()[0].get("message");
        EXTENSA_ASSERT(msg->get("content")->as_string() == "Hi");
        EXTENSA_ASSERT(msg->get("reasoning_content") == nullptr);
        std::lock_guard<std::mutex> lk(st.mu);
        EXTENSA_ASSERT(tok.decode(st.prompt).ends_with("<think></think>"));
    }

    // (q2) Qwen4 budget-forcing injects wrap-up cue + exact </think> (248069) and transitions cleanly to answer.
    {
        {
            std::lock_guard<std::mutex> lk(st.mu);
            st.reset_for_request();
            st.has_drafter = true;
            st.max_spec_batch = 4u;
            for (int i = 0; i < 9; ++i) st.think_script.push_back('a');
            st.think_script.push_back('.');
            for (int i = 0; i < 50; ++i) st.think_script.push_back('a');
            st.answer_script = {'O', 'K', kEos};
        }

        const std::string raw = post_http(
            port, "/v1/chat/completions",
            R"({"model":"qwen4-35b-a3b","max_tokens":256,"max_thinking_tokens":8,)"
            R"("messages":[{"role":"user","content":"qwen"}]})");
        EXTENSA_ASSERT_MSG(raw.starts_with("HTTP/1.1 200"), raw.c_str());
        const auto j = json::parse(body_of(raw));
        EXTENSA_ASSERT(j.ok);
        const auto& choice = j.value.get("choices")->as_array()[0];
        EXTENSA_ASSERT(choice.get("finish_reason")->as_string() == "stop");
        EXTENSA_ASSERT(choice.get("message")->get("content")->as_string() == "OK");
        EXTENSA_ASSERT(choice.get("message")->get("reasoning_content")->as_string().starts_with("aaaaaaaaa."));
        std::lock_guard<std::mutex> lk(st.mu);
        EXTENSA_ASSERT(st.saw_think_end_forwarded);
        EXTENSA_ASSERT(st.spec_calls_after_think_end >= 1u);
    }

    request_server_stop();
    srv.join();
    EXTENSA_ASSERT_MSG(srv_rc == 0, srv_err.c_str());
    cfg.host = "invalid";
    EXTENSA_ASSERT(run_openai_server(hooks, tok, cfg, srv_err) == 1);
}

}  // namespace

void test_thinking_controls() {
    test_helpers_and_protocol_parsing();
    test_mistral5_thinking_controls_server();
    test_qwen4_thinking_controls_server();
    std::printf("[PASS] thinking_controls (effort=off mask, soft-to-hard budget, reserve, spec exit, Qwen4+Mistral5)\n");
}
