#include "openai_handlers.hpp"
#include "http_codec.hpp"

#include "extensa/core/json.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace extensa::server {

std::string sampled_token_json(int32_t id, double logprob, std::string_view piece) {
    char value[64];
    const auto end = std::to_chars(value, value + sizeof(value), logprob).ptr;
    std::string item = "{\"token_id\":" + std::to_string(id) +
                       ",\"logprob\":" + std::string(value, end) +
                       ",\"token\":\"" + json_escape(sanitize_utf8_for_json(piece)) + "\",\"bytes\":[";
    for (size_t j = 0; j < piece.size(); ++j) {
        if (j) item += ',';
        item += std::to_string(static_cast<unsigned char>(piece[j]));
    }
    return item + "],\"top_logprobs\":[]}";
}

namespace {

bool parse_data_uri_base64_raw(std::string_view uri,
                               std::string& out_mime,
                               std::vector<uint8_t>& out_bytes,
                               std::string& err) {
    if (uri.size() < 5 || uri.substr(0, 5) != "data:") {
        err = "image_url must be a base64 data URI (data:image/...;base64,...)";
        return false;
    }
    const size_t comma = uri.find(',');
    if (comma == std::string_view::npos) {
        err = "malformed data URI: missing ',' separator";
        return false;
    }
    const std::string_view meta = uri.substr(5, comma - 5);
    const size_t b64_pos = meta.find(";base64");
    if (b64_pos == std::string_view::npos) {
        err = "data URI must specify ;base64 encoding";
        return false;
    }
    out_mime.assign(meta.substr(0, b64_pos));
    const std::string_view b64 = uri.substr(comma + 1);

    static const auto kTab = []() {
        std::array<int8_t, 256> t;
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'a' + 26);
        for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - '0' + 52);
        t[static_cast<size_t>('+')] = 62;
        t[static_cast<size_t>('/')] = 63;
        t[static_cast<size_t>('-')] = 62;
        t[static_cast<size_t>('_')] = 63;
        return t;
    }();
    out_bytes.clear();
    out_bytes.reserve((b64.size() * 3u) / 4u);
    uint32_t acc = 0;
    int bits = 0;
    bool saw_pad = false;
    for (unsigned char ch : b64) {
        if (ch == ' ' || ch == '\r' || ch == '\n' || ch == '\t') continue;
        if (ch == '=') {
            saw_pad = true;
            continue;
        }
        if (saw_pad) {
            err = "data URI contains non-padding characters after '='";
            return false;
        }
        const int8_t val = kTab[ch];
        if (val < 0) {
            err = "data URI contains invalid base64 character";
            return false;
        }
        acc = (acc << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out_bytes.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    if (out_bytes.empty()) {
        err = "data URI decoded to 0 bytes";
        return false;
    }
    return true;
}

bool parse_and_validate_openai_sampling(const json::Value& root,
                                        const ServerConfig& cfg,
                                        bool use_max_output_tokens_key,
                                        uint32_t& out_max_tokens,
                                        SamplingParams& out_sampling,
                                        std::string& err,
                                        std::string& err_param) {
    out_max_tokens = cfg.default_max_tokens;
    const json::Value* mt = nullptr;
    const char* mt_param = use_max_output_tokens_key ? "max_output_tokens" : "max_completion_tokens";
    mt = root.get(mt_param);
    if (!mt || mt->is_null()) {
        mt = root.get("max_tokens");
        mt_param = "max_tokens";
    }
    if (mt && !mt->is_null()) {
        if (!mt->is_int()) {
            err = "max_tokens must be a positive integer";
            err_param = mt_param;
            return false;
        }
        const int64_t v = mt->as_i64(-1);
        if (v <= 0) {
            err = "max_tokens must be a positive integer";
            err_param = mt_param;
            return false;
        }
        out_max_tokens = static_cast<uint32_t>(
            std::min<int64_t>(v, static_cast<int64_t>(std::numeric_limits<uint32_t>::max())));
    }

    out_sampling.seed = next_random_seed();
    out_sampling.temperature = cfg.default_temperature;
    out_sampling.top_p = cfg.default_top_p;
    out_sampling.top_k = cfg.default_top_k;
    out_sampling.repetition_penalty = 1.0f;

    if (const auto* t = root.get("temperature"); t && !t->is_null()) {
        if (!t->is_number()) { err = "temperature must be a number"; err_param = "temperature"; return false; }
        const double tv = t->as_f64(-1.0);
        if (!std::isfinite(tv) || tv < 0.0) {
            err = "temperature must be a finite number >= 0";
            err_param = "temperature";
            return false;
        }
        out_sampling.temperature = static_cast<float>(tv);
    }
    if (const auto* tp = root.get("top_p"); tp && !tp->is_null()) {
        if (!tp->is_number()) { err = "top_p must be a number"; err_param = "top_p"; return false; }
        const double tpv = tp->as_f64(-1.0);
        if (!std::isfinite(tpv) || tpv <= 0.0 || tpv > 1.0) {
            err = "top_p must be a finite number in (0, 1]";
            err_param = "top_p";
            return false;
        }
        out_sampling.top_p = static_cast<float>(tpv);
    }
    if (const auto* tk = root.get("top_k"); tk && !tk->is_null()) {
        if (!tk->is_number()) { err = "top_k must be a number"; err_param = "top_k"; return false; }
        const int64_t tkv = tk->as_i64(-1);
        if (tkv < 0 || tkv > std::numeric_limits<int32_t>::max()) {
            err = "top_k must be a non-negative integer";
            err_param = "top_k";
            return false;
        }
        out_sampling.top_k = static_cast<int32_t>(tkv);
    }
    if (const auto* rp = root.get("repetition_penalty"); rp && !rp->is_null()) {
        if (!rp->is_number()) {
            err = "repetition_penalty must be a number";
            err_param = "repetition_penalty";
            return false;
        }
        const double rpv = rp->as_f64(-1.0);
        if (!std::isfinite(rpv) || rpv <= 0.0) {
            err = "repetition_penalty must be a finite number > 0";
            err_param = "repetition_penalty";
            return false;
        }
        out_sampling.repetition_penalty = static_cast<float>(rpv);
    }
    if (const auto* sd = root.get("seed"); sd && !sd->is_null()) {
        if (!sd->is_number()) { err = "seed must be an integer"; err_param = "seed"; return false; }
        out_sampling.seed = static_cast<uint64_t>(sd->as_i64(0));
    }
    return true;
}

bool parse_optional_thinking_budget(const json::Value& root,
                                    bool check_reasoning_obj,
                                    std::optional<uint32_t>& out_budget,
                                    std::string& err,
                                    std::string& err_param) {
    auto parse_field = [&](const json::Value* v, const char* name) -> bool {
        if (!v || v->is_null()) return true;
        if (!v->is_int() || v->as_i64(-1) < 0) {
            err = std::string(name) + " must be a non-negative integer";
            err_param = name;
            return false;
        }
        out_budget = static_cast<uint32_t>(
            std::min<int64_t>(v->as_i64(), static_cast<int64_t>(std::numeric_limits<uint32_t>::max())));
        return true;
    };
    const auto* primary = root.get("max_thinking_tokens");
    const auto* alias = root.get("thinking_token_budget");
    if (primary && !primary->is_null()) {
        return parse_field(primary, "max_thinking_tokens");
    }
    if (alias && !alias->is_null()) {
        return parse_field(alias, "thinking_token_budget");
    }
    if (check_reasoning_obj) {
        if (const auto* rs = root.get("reasoning"); rs && rs->is_object()) {
            if (const auto* rm = rs->get("max_thinking_tokens"); rm && !rm->is_null()) {
                return parse_field(rm, "reasoning.max_thinking_tokens");
            }
            if (const auto* rb = rs->get("budget_tokens"); rb && !rb->is_null()) {
                return parse_field(rb, "reasoning.budget_tokens");
            }
        }
    }
    return true;
}

}  // namespace

bool parse_openai_content_array_raw(const json::Value& content_arr,
                                    tokenizer::ChatMessage& out_msg,
                                    std::vector<RawImagePayload>& out_images,
                                    std::string& err) {
    if (!content_arr.is_array()) {
        err = "message content must be an array";
        return false;
    }
    std::vector<tokenizer::ContentPart> parts;
    bool has_image = false;
    for (const auto& part : content_arr.as_array()) {
        if (!part.is_object()) continue;
        const auto* tv = part.get("type");
        const std::string ptype = (tv && tv->is_string()) ? tv->as_string() : std::string{};
        if (ptype == "image_url") {
            const auto* iu = part.get("image_url");
            std::string url;
            if (iu && iu->is_object()) {
                const auto* uv = iu->get("url");
                if (!uv || !uv->is_string()) {
                    err = "image_url.url must be a string";
                    return false;
                }
                url = uv->as_string();
            } else if (iu && iu->is_string()) {
                url = iu->as_string();
            } else {
                err = "image_url part requires image_url.url";
                return false;
            }
            RawImagePayload payload;
            if (!parse_data_uri_base64_raw(url, payload.media_type, payload.bytes, err)) {
                return false;
            }
            out_images.push_back(std::move(payload));
            parts.push_back({tokenizer::ContentPart::Kind::Image, ""});
            has_image = true;
        } else if (const auto* txt = part.get("text"); txt && txt->is_string()) {
            out_msg.content += txt->as_string();
            parts.push_back({tokenizer::ContentPart::Kind::Text, txt->as_string()});
        }
    }
    if (has_image) {
        out_msg.parts = std::move(parts);
    }
    return true;
}

bool parse_openai_content_array(const json::Value& content_arr,
                                tokenizer::ChatMessage& out_msg,
                                std::vector<RgbImage>& out_images,
                                std::string& err) {
    std::vector<RawImagePayload> raw_images;
    if (!parse_openai_content_array_raw(content_arr, out_msg, raw_images, err)) {
        return false;
    }
    out_images.reserve(out_images.size() + raw_images.size());
    for (const auto& payload : raw_images) {
        RgbImage img;
        if (!decode_image_bytes(payload.bytes.data(), payload.bytes.size(), img, err)) {
            err = "failed to decode image_url (" + payload.media_type + "): " + err;
            return false;
        }
        out_images.push_back(std::move(img));
    }
    return true;
}

std::string format_openai_models_json(const ServerConfig& cfg, const std::string& capabilities) {
    return R"({"object":"list","data":[{"id":")" + json_escape(cfg.model_id) +
           R"(","object":"model","owned_by":"extensa","max_model_len":)" +
           std::to_string(cfg.max_ctx) + capabilities + "}]}";
}

void handle_openai_models(socket_t fd, const Metrics& metrics, const ServerConfig& cfg) {
    const auto snapshot = metrics.snapshot.load(std::memory_order_acquire);
    send_json_response(fd, 200, "OK", snapshot->models, cfg.cors_origin);
}

void handle_chat_completions(InferenceSocket fd,
                             const std::string& body,
                             ServeEngine& engine,
                             const tokenizer::TiktokenTokenizer& tok,
                             const ServerConfig& cfg,
                             bool& out_engine_dirty,
                             Metrics& metrics,
                             std::optional<PendingThinkCompact>& out_pending_compact) {
    const auto parsed = json::parse(body);
    if (!parsed.ok || !parsed.value.is_object()) {
        send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                            "invalid_request_error", "invalid JSON body", cfg.cors_origin);
        return;
    }
    const auto& root = parsed.value;
    const auto* msgs_val = root.get("messages");
    if (!msgs_val || !msgs_val->is_array() || msgs_val->as_array().empty()) {
        send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                            "invalid_request_error", "messages array is required", cfg.cors_origin, "messages");
        return;
    }

    auto json_id_to_string = [](const json::Value* v, std::string& out) -> bool {
        if (!v || v->is_null()) return false;
        if (v->is_string()) {
            out = v->as_string();
            return true;
        }
        if (v->is_int()) {
            out = std::to_string(v->as_i64());
            return true;
        }
        if (v->is_double()) {
            out = std::to_string(v->as_f64());
            return true;
        }
        return false;
    };

    GenerationParams gen;
    for (const auto& m : msgs_val->as_array()) {
        if (!m.is_object()) continue;
        tokenizer::ChatMessage cm;
        cm.role = m.get("role") ? m.get("role")->as_string_or("user") : "user";
        if (cm.role == "developer") cm.role = "system";
        if (const auto* c = m.get("content")) {
            if (c->is_string()) {
                cm.content = c->as_string();
            } else if (c->is_array()) {
                std::string img_err;
                if (!parse_openai_content_array_raw(*c, cm, gen.images, img_err)) {
                    send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                        "invalid_request_error", img_err, cfg.cors_origin);
                    return;
                }
            }
        }
        if (const auto* rc = m.get("reasoning_content"); rc && rc->is_string()) {
            cm.reasoning_content = rc->as_string();
        } else if (const auto* r = m.get("reasoning"); r && r->is_string()) {
            cm.reasoning_content = r->as_string();
        }
        if (const auto* tcs = m.get("tool_calls"); tcs && tcs->is_array()) {
            for (const auto& tc : tcs->as_array()) {
                const auto* fn = tc.is_object() ? tc.get("function") : nullptr;
                const auto* name = (fn && fn->is_object()) ? fn->get("name") : nullptr;
                const auto* args = (fn && fn->is_object()) ? fn->get("arguments") : nullptr;
                const bool args_present = args && !args->is_null();
                tokenizer::ToolCall call;
                if (!name || !name->is_string() || (args_present && !args->is_string()) ||
                    !tool_call_prompt_args(args_present ? args->as_string() : std::string_view{}, call.args)) {
                    send_error_response(
                        fd, /*anthropic_format=*/false, 400, "Bad Request", "invalid_request_error",
                        "invalid tool_calls entry: function.name and a JSON-object string function.arguments are required",
                        cfg.cors_origin);
                    return;
                }
                call.name = name->as_string();
                if (args_present && !trim_ws(args->as_string()).empty()) call.raw_arguments = args->as_string();
                call.has_id = json_id_to_string(tc.get("id"), call.id);
                cm.tool_calls.push_back(std::move(call));
            }
        }
        if (cm.role == "tool") {
            if (const auto* tcid = m.get("tool_call_id")) {
                cm.has_tool_call_id = json_id_to_string(tcid, cm.tool_call_id);
            } else if (const auto* legacy_id = m.get("id")) {
                cm.has_tool_call_id = json_id_to_string(legacy_id, cm.tool_call_id);
            }
        }
        gen.messages.push_back(std::move(cm));
    }

    if (!gen.images.empty()) {
        std::string img_err;
        if (!validate_request_images(gen.images, engine, img_err)) {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", img_err, cfg.cors_origin);
            return;
        }
    }

    const auto* stream_v = root.get("stream");
    const bool stream = stream_v ? stream_v->as_bool(false) : false;
    {
        std::string samp_err, samp_param;
        if (!parse_and_validate_openai_sampling(root, cfg, /*use_max_output_tokens_key=*/false,
                                                gen.max_tokens, gen.sampling, samp_err, samp_param)) {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", samp_err, cfg.cors_origin, samp_param);
            return;
        }
    }

    bool include_stream_usage = true;
    if (const auto* so = root.get("stream_options"); so && so->is_object()) {
        if (const auto* iu = so->get("include_usage")) {
            include_stream_usage = iu->as_bool(true);
        }
    }

    if (const auto* st = root.get("stop")) {
        if (st->is_string() && !st->as_string().empty()) {
            gen.stop_sequences.push_back(st->as_string());
        } else if (st->is_array()) {
            for (const auto& s : st->as_array()) {
                if (s.is_string() && !s.as_string().empty()) gen.stop_sequences.push_back(s.as_string());
            }
        }
    }

    gen.chat_opts.reasoning_effort = tokenizer::normalize_reasoning_effort(cfg.default_effort);
    if (gen.chat_opts.reasoning_effort.empty()) gen.chat_opts.reasoning_effort = "low";
    if (const auto* re = root.get("reasoning_effort"); re && re->is_string()) {
        if (auto e = tokenizer::normalize_reasoning_effort(re->as_string()); !e.empty()) {
            gen.chat_opts.reasoning_effort = std::move(e);
        }
    }
    if (const auto* ctk = root.get("chat_template_kwargs"); ctk && ctk->is_object()) {
        if (const auto* et = ctk->get("enable_thinking"); et && !et->as_bool(true)) {
            gen.chat_opts.reasoning_effort = "off";
        }
    }
    {
        std::string budget_err, budget_param;
        if (!parse_optional_thinking_budget(root, /*check_reasoning_obj=*/false, gen.max_thinking_tokens, budget_err,
                                            budget_param)) {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", budget_err, cfg.cors_origin, budget_param);
            return;
        }
    }

    // Parse OpenAI `tools`, `tool_choice` ("none"|"auto"|"required"|{"type":"function","function":{"name":...}}),
    // and `parallel_tool_calls`.
    std::vector<std::string> parsed_tools_py;
    std::vector<std::string> declared_tool_names;
    std::unordered_set<std::string> declared_tool_set;
    ToolParamSchemas parsed_tool_schemas;

    if (const auto* tl = root.get("tools"); tl && !tl->is_null()) {
        if (!tl->is_array()) {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", "tools must be an array", cfg.cors_origin, "tools");
            return;
        }
        if (!tl->as_array().empty()) {
            std::vector<std::string> raw;
            bool ok = raw_top_level_array(body, "tools", raw) && raw.size() == tl->as_array().size();
            for (size_t i = 0; ok && i < raw.size(); ++i) {
                const auto& t = tl->as_array()[i];
                const auto* ty = t.is_object() ? t.get("type") : nullptr;
                const auto* fn = t.is_object() ? t.get("function") : nullptr;
                const auto* fn_name = (fn && fn->is_object()) ? fn->get("name") : nullptr;
                ok = ty && ty->is_string() && ty->as_string() == "function" &&
                     fn && fn->is_object() && fn_name && fn_name->is_string() && !fn_name->as_string().empty();
                if (ok) {
                    parsed_tools_py.push_back(py_json(raw[i]));
                    if (declared_tool_set.insert(fn_name->as_string()).second) {
                        declared_tool_names.push_back(fn_name->as_string());
                    }
                }
            }
            if (!ok) {
                send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                    "invalid_request_error",
                                    "each tools entry must be {\"type\":\"function\",\"function\":{\"name\":...}}",
                                    cfg.cors_origin);
                return;
            }
            parsed_tool_schemas = extract_tool_param_schemas(*tl);
        }
    }

    ToolChoiceSpec tc_spec;
    if (const auto* choice = root.get("tool_choice"); choice && !choice->is_null()) {
        if (choice->is_string()) {
            const std::string& cs = choice->as_string();
            if (cs == "auto") {
                tc_spec.mode = ToolChoiceMode::Auto;
            } else if (cs == "none") {
                tc_spec.mode = ToolChoiceMode::None;
            } else if (cs == "required") {
                if (declared_tool_names.empty()) {
                    send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                        "invalid_request_error", "tool_choice \"required\" requires non-empty tools",
                                        cfg.cors_origin);
                    return;
                }
                tc_spec.mode = ToolChoiceMode::Required;
                tc_spec.allowed_names = declared_tool_names;
            } else {
                send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                    "invalid_request_error",
                                    "invalid tool_choice (expected \"none\", \"auto\", \"required\", or function object)",
                                    cfg.cors_origin);
                return;
            }
        } else if (choice->is_object()) {
            const auto* ty = choice->get("type");
            const auto* fn = choice->get("function");
            const auto* fn_name = (fn && fn->is_object()) ? fn->get("name") : nullptr;
            if (!ty || !ty->is_string() || ty->as_string() != "function" ||
                !fn_name || !fn_name->is_string() || fn_name->as_string().empty()) {
                send_error_response(
                    fd, /*anthropic_format=*/false, 400, "Bad Request", "invalid_request_error",
                    "tool_choice object must be {\"type\":\"function\",\"function\":{\"name\":\"...\"}}",
                    cfg.cors_origin);
                return;
            }
            if (declared_tool_names.empty() || declared_tool_set.find(fn_name->as_string()) == declared_tool_set.end()) {
                send_error_response(
                    fd, /*anthropic_format=*/false, 400, "Bad Request", "invalid_request_error",
                    "tool_choice function \"" + fn_name->as_string() + "\" is not present in tools",
                    cfg.cors_origin);
                return;
            }
            tc_spec.mode = ToolChoiceMode::Named;
            tc_spec.forced_name = fn_name->as_string();
            tc_spec.allowed_names = {tc_spec.forced_name};
        } else {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", "tool_choice must be a string or object",
                                cfg.cors_origin);
            return;
        }
    }

    if (const auto* ptc = root.get("parallel_tool_calls"); ptc && !ptc->is_null()) {
        if (!ptc->is_bool()) {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", "parallel_tool_calls must be a boolean",
                                cfg.cors_origin, "parallel_tool_calls");
            return;
        }
        tc_spec.disable_parallel = !ptc->as_bool();
    }

    if (tc_spec.mode != ToolChoiceMode::None && !parsed_tools_py.empty()) {
        gen.chat_opts.tools = std::move(parsed_tools_py);
        gen.tool_schemas = std::move(parsed_tool_schemas);
        gen.tools_enabled = true;
    }

    if (std::string terr; !render_tools_for_format(tok, gen.chat_opts.tools, terr)) {
        send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                            "invalid_request_error", terr, cfg.cors_origin);
        return;
    }
    const bool forcing_tool = apply_tool_choice(tok, std::move(tc_spec), gen);

    // Parse OpenAI `response_format` (`json_object` or `json_schema`) for grammar-guided speculation.
    // Note: when `tool_choice` forces a tool call, tool_choice takes precedence so constraints never conflict.
    if (const auto* rf = root.get("response_format"); rf && rf->is_object()) {
        const std::string rf_type = rf->get("type") ? rf->get("type")->as_string_or("text") : "text";
        if (rf_type == "json_object") {
            if (!forcing_tool) {
                gen.grammar_runner = std::make_unique<JsonGrammarRunner>(
                    JsonSchemaGrammar::make_json_object(), &tok,
                    tok.eos_token_id(), tok.eot_token_id());
            }
        } else if (rf_type == "json_schema") {
            const json::Value* schema_val = nullptr;
            if (const auto* js = rf->get("json_schema"); js && js->is_object()) {
                schema_val = js->get("schema");
                if (!schema_val) schema_val = js;
            } else {
                schema_val = rf->get("schema");
            }
            if (!schema_val || !schema_val->is_object()) {
                send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                    "invalid_request_error", "response_format.json_schema.schema object is required",
                                    cfg.cors_origin);
                return;
            }
            JsonSchemaGrammar gram;
            std::string gerr;
            if (!JsonSchemaGrammar::from_json_schema(*schema_val, gram, gerr)) {
                send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                    "invalid_request_error", "invalid json_schema: " + gerr, cfg.cors_origin);
                return;
            }
            if (!forcing_tool) {
                gen.grammar_runner = std::make_unique<JsonGrammarRunner>(
                    std::move(gram), &tok,
                    tok.eos_token_id(), tok.eot_token_id());
            }
        } else if (rf_type != "text") {
            send_error_response(
                fd, /*anthropic_format=*/false, 400, "Bad Request", "invalid_request_error",
                "unsupported response_format.type (expected text, json_object, or json_schema)",
                cfg.cors_origin);
            return;
        }
    }

    std::optional<SampleTrace> trace;
    if (const auto* lp = root.get("logprobs"); lp && !lp->is_null()) {
        if (!lp->is_bool() || (lp->as_bool() && (stream || gen.grammar_runner ||
                gen.mistral_tool_prefix || gen.tool_choice_runner))) {
            send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                "logprobs requires a boolean and non-streaming, unconstrained sampling",
                                cfg.cors_origin);
            return;
        }
        if (lp->as_bool()) {
            gen.trace = &trace.emplace();
            const auto* prompt = root.get("return_prompt_token_ids");
            trace->include_prompt = prompt && prompt->as_bool();
            // Budget forcing inserts unsampled tokens with no behavior probability.
            gen.max_thinking_tokens = 0;
            gen.thinking_answer_reserve = 0;
        }
    }

    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    const uint64_t seq_no = next_request_seq();
    gen.req_id = "chatcmpl-extensa-" + std::to_string(created) + "-" + std::to_string(seq_no);
    const std::string req_id = gen.req_id;
    const uint64_t seed_used = gen.sampling.seed;

    auto make_call_id = [&](size_t idx) {
        return "call_" + std::to_string(created) + "_" + std::to_string(seq_no) + "_" + std::to_string(idx);
    };

    GenerationCallbacks cb;
    bool stream_committed = false;
    if (stream) {
        cb.on_stream_open = [&]() -> bool {
            stream_committed = true;
            return fd.sse_open || send_str(fd, sse_response_headers(cfg.cors_origin));
        };
        cb.keepalive_ms = cfg.sse_keepalive_ms;
        cb.on_prefill_done = [&](uint32_t, uint32_t) -> bool {
            const std::string role_chunk =
                "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}";
            return send_sse_chunk(fd, role_chunk);
        };
        cb.on_text_delta = [&](bool is_reasoning, std::string_view text) -> bool {
            const char* field = is_reasoning ? "reasoning_content" : "content";
            const std::string chunk =
                "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"" + std::string(field) + "\":\"" +
                json_escape(text) + "\"},\"finish_reason\":null}]}";
            return send_sse_chunk(fd, chunk);
        };
        cb.on_tool_event = [&](const ToolStreamEvent& ev) -> bool {
            if (ev.kind == ToolStreamEvent::Kind::ToolStart) {
                const std::string chunk =
                    "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                    "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" +
                    std::to_string(ev.index) + ",\"id\":\"" + make_call_id(ev.index) +
                    "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(ev.name) +
                    "\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}";
                return send_sse_chunk(fd, chunk);
            }
            if (ev.kind == ToolStreamEvent::Kind::ArgsDelta && !ev.json_delta.empty()) {
                const std::string chunk =
                    "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                    "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" +
                    std::to_string(ev.index) + ",\"function\":{\"arguments\":\"" +
                    json_escape(ev.json_delta) + "\"}}]},\"finish_reason\":null}]}";
                return send_sse_chunk(fd, chunk);
            }
            return true;
        };
    }

    GenerationResult res;
    run_generation(fd, gen, engine, tok, cb, res, metrics);
    if (is_result_dirty(res)) out_engine_dirty = true;
    else if (res.pending_compact) out_pending_compact = std::move(res.pending_compact);

    if (res.prompt_invalid) {
        send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                            "invalid_request_error", res.err, cfg.cors_origin);
        return;
    }
    if (res.prefill_failed && !stream_committed) {
        send_error_response(fd, /*anthropic_format=*/false, 500, "Internal Server Error",
                            "server_error", res.err, cfg.cors_origin);
        return;
    }
    if (!res.client_alive) return;

    if (res.stop_reason == StopReasonKind::Error) {
        if (stream) {
            const std::string err_chunk =
                "{\"error\":{\"message\":\"" + json_escape(res.err.empty() ? "generation error" : res.err) +
                "\",\"type\":\"server_error\"}}";
            if (send_sse_chunk(fd, err_chunk)) send_sse_done(fd);
        } else {
            send_error_response(fd, /*anthropic_format=*/false, 500, "Internal Server Error",
                                "server_error", res.err.empty() ? "generation error" : res.err, cfg.cors_origin);
        }
        return;
    }

    std::string finish_reason = "length";
    switch (res.stop_reason) {
        case StopReasonKind::Eos:
        case StopReasonKind::StopSequence: finish_reason = "stop"; break;
        case StopReasonKind::ToolCalls: finish_reason = "tool_calls"; break;
        case StopReasonKind::MaxTokens: finish_reason = "length"; break;
        case StopReasonKind::Error: finish_reason = "error"; break;
        case StopReasonKind::Cancelled: return;
    }

    const std::string usage_json =
        "{\"prompt_tokens\":" + std::to_string(res.prompt_tokens) +
        ",\"completion_tokens\":" + std::to_string(res.completion_tokens) +
        ",\"completion_tokens_details\":{\"reasoning_tokens\":" + std::to_string(res.reasoning_tokens) + "}" +
        ",\"total_tokens\":" + std::to_string(res.prompt_tokens + res.completion_tokens) +
        ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(res.cached_tokens) + "}}";
    const std::string sys_fp = "seed-" + std::to_string(seed_used);

    if (stream) {
        std::string final_chunk =
            "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
            std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
            "\",\"system_fingerprint\":\"" + sys_fp +
            "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish_reason + "\"}]";
        if (include_stream_usage) {
            final_chunk += ",\"usage\":" + usage_json;
        }
        final_chunk += "}";
        send_sse_chunk(fd, final_chunk);
        send_sse_done(fd);
    } else {
        std::string msg_json =
            "{\"role\":\"assistant\",\"content\":" +
            ((res.tool_calls.empty() || !res.full_content.empty()) ? "\"" + json_escape(res.full_content) + "\""
                                                                   : std::string("null"));
        if (!res.tool_calls.empty()) {
            msg_json += ",\"tool_calls\":[";
            for (size_t i = 0; i < res.tool_calls.size(); ++i) {
                if (i > 0) msg_json += ",";
                msg_json += "{\"id\":\"" + make_call_id(i) +
                            "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                            json_escape(res.tool_calls[i].name) + "\",\"arguments\":\"" +
                            json_escape(res.tool_calls[i].arguments_json) + "\"}}";
            }
            msg_json += "]";
        }
        if (!res.full_reasoning.empty()) {
            msg_json += ",\"reasoning_content\":\"" + json_escape(res.full_reasoning) + "\"";
        }
        msg_json += "}";

        if (trace) {
            msg_json += ",\"logprobs\":{\"content\":[";
            for (size_t i = 0; i < trace->samples.size(); ++i) {
                if (i) msg_json += ',';
                const auto [id, lp] = trace->samples[i];
                msg_json += sampled_token_json(id, lp, tok.decode_token(id));
            }
            msg_json += "]}";
        }
        std::string resp =
            "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion\",\"created\":" +
            std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
            "\",\"system_fingerprint\":\"" + sys_fp +
            "\",\"choices\":[{\"index\":0,\"message\":" + msg_json +
            ",\"finish_reason\":\"" + finish_reason +
            "\"}],\"usage\":" + usage_json + "}";
        if (trace && trace->include_prompt) {
            resp.pop_back();
            resp += ",\"prompt_token_ids\":[";
            for (size_t i = 0; i < trace->prompt.size(); ++i) {
                if (i) resp += ',';
                resp += std::to_string(trace->prompt[i]);
            }
            resp += "]}";
        }
        send_json_response(fd, 200, "OK", resp, cfg.cors_origin);
    }
}

void handle_openai_responses(InferenceSocket fd,
                             const std::string& body,
                             ServeEngine& engine,
                             const tokenizer::TiktokenTokenizer& tok,
                             const ServerConfig& cfg,
                             bool& out_engine_dirty,
                             Metrics& metrics,
                             std::optional<PendingThinkCompact>& out_pending_compact) {
    const auto parsed = json::parse(body);
    if (!parsed.ok || !parsed.value.is_object()) {
        send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                            "invalid_request_error", "invalid JSON body", cfg.cors_origin);
        return;
    }
    const auto& root = parsed.value;

    std::string model = cfg.model_id;
    if (const auto* mv = root.get("model"); mv && mv->is_string() && !mv->as_string().empty()) {
        model = mv->as_string();
    }

    GenerationParams gen;
    if (const auto* inst = root.get("instructions"); inst && !inst->is_null()) {
        if (!inst->is_string()) {
            send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                "instructions must be a string", cfg.cors_origin, "instructions");
            return;
        }
        if (!inst->as_string().empty()) {
            tokenizer::ChatMessage sm;
            sm.role = "system";
            sm.content = inst->as_string();
            gen.messages.push_back(std::move(sm));
        }
    }

    const auto* inp = root.get("input");
    if (!inp || inp->is_null()) {
        send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                            "input is required", cfg.cors_origin, "input");
        return;
    }
    if (inp->is_string()) {
        tokenizer::ChatMessage um;
        um.role = "user";
        um.content = inp->as_string();
        gen.messages.push_back(std::move(um));
    } else if (inp->is_array()) {
        // Tekken keeps past reasoning: it is attached to the assistant item that follows it.
        std::string pending_reasoning;
        for (const auto& item : inp->as_array()) {
            if (item.is_string()) {
                tokenizer::ChatMessage um;
                um.role = "user";
                um.content = item.as_string();
                gen.messages.push_back(std::move(um));
                continue;
            }
            if (!item.is_object()) continue;
            const std::string itype = item.get("type") ? item.get("type")->as_string_or("message") : "message";
            if (itype == "function_call") {
                const auto* nv = item.get("name");
                const auto* av = item.get("arguments");
                if (!nv || !nv->is_string() || nv->as_string().empty()) {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "function_call input requires non-empty name", cfg.cors_origin);
                    return;
                }
                tokenizer::ToolCall tc;
                tc.name = nv->as_string();
                if (const auto* cid = item.get("call_id"); cid && cid->is_string()) {
                    tc.id = cid->as_string();
                    tc.has_id = !tc.id.empty();
                } else if (const auto* idv = item.get("id"); idv && idv->is_string()) {
                    tc.id = idv->as_string();
                    tc.has_id = !tc.id.empty();
                }
                const std::string args_str = (av && av->is_string()) ? av->as_string() : std::string{"{}"};
                if (!tool_call_prompt_args(args_str, tc.args)) {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "function_call.arguments must be a JSON object string", cfg.cors_origin);
                    return;
                }
                if (!trim_ws(args_str).empty()) tc.raw_arguments = args_str;
                if (pending_reasoning.empty() && !gen.messages.empty() && gen.messages.back().role == "assistant") {
                    gen.messages.back().tool_calls.push_back(std::move(tc));
                } else {
                    tokenizer::ChatMessage am;
                    am.role = "assistant";
                    am.reasoning_content = std::exchange(pending_reasoning, {});
                    am.tool_calls.push_back(std::move(tc));
                    gen.messages.push_back(std::move(am));
                }
            } else if (itype == "function_call_output") {
                tokenizer::ChatMessage tm;
                tm.role = "tool";
                if (const auto* cid = item.get("call_id"); cid && cid->is_string()) {
                    tm.tool_call_id = cid->as_string();
                    tm.has_tool_call_id = !tm.tool_call_id.empty();
                }
                if (const auto* ov = item.get("output"); ov && ov->is_string()) {
                    tm.content = ov->as_string();
                }
                gen.messages.push_back(std::move(tm));
            } else if (itype == "reasoning") {
                // Accepted for multi-turn compatibility; Qwen4 renders past turns without it.
                if (!is_tekken(tok)) continue;
                for (const char* key : {"content", "summary"}) {
                    const auto* parts = item.get(key);
                    if (!parts || !parts->is_array() || parts->as_array().empty()) continue;
                    for (const auto& part : parts->as_array()) {
                        const auto* txt = part.is_object() ? part.get("text") : nullptr;
                        if (!txt || !txt->is_string()) continue;
                        if (!pending_reasoning.empty()) pending_reasoning.push_back('\n');
                        pending_reasoning += txt->as_string();
                    }
                    break;  // `summary` only repeats `content`
                }
            } else {
                // Default: message item
                tokenizer::ChatMessage cm;
                cm.role = item.get("role") ? item.get("role")->as_string_or("user") : "user";
                if (cm.role == "developer") cm.role = "system";
                std::string reasoning = std::exchange(pending_reasoning, {});
                if (cm.role == "assistant") cm.reasoning_content = std::move(reasoning);
                if (const auto* cv = item.get("content")) {
                    if (cv->is_string()) {
                        cm.content = cv->as_string();
                    } else if (cv->is_array()) {
                        std::vector<tokenizer::ContentPart> parts;
                        bool has_img = false;
                        for (const auto& part : cv->as_array()) {
                            if (!part.is_object()) continue;
                            const auto* ptv = part.get("type");
                            const std::string pt = ptv ? ptv->as_string_or("") : "";
                            if (pt == "input_image" || pt == "image_url") {
                                const auto* iu = part.get("image_url");
                                const auto* iuv = (iu && iu->is_object()) ? iu->get("url") : nullptr;
                                std::string url;
                                if (iu && iu->is_string()) url = iu->as_string();
                                else if (iuv && iuv->is_string()) {
                                    url = iuv->as_string();
                                } else {
                                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                                        "input_image requires image_url", cfg.cors_origin);
                                    return;
                                }
                                RawImagePayload payload;
                                std::string uerr;
                                if (!parse_data_uri_base64_raw(url, payload.media_type, payload.bytes, uerr)) {
                                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                                        uerr, cfg.cors_origin);
                                    return;
                                }
                                gen.images.push_back(std::move(payload));
                                parts.push_back({tokenizer::ContentPart::Kind::Image, ""});
                                has_img = true;
                            } else if (const auto* txt = part.get("text"); txt && txt->is_string()) {
                                cm.content += txt->as_string();
                                parts.push_back({tokenizer::ContentPart::Kind::Text, txt->as_string()});
                            }
                        }
                        if (has_img) cm.parts = std::move(parts);
                    }
                }
                gen.messages.push_back(std::move(cm));
            }
        }
    } else {
        send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                            "input must be a string or array", cfg.cors_origin, "input");
        return;
    }
    if (gen.messages.empty()) {
        send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                            "input produced no messages", cfg.cors_origin);
        return;
    }

    if (!gen.images.empty()) {
        std::string img_err;
        if (!validate_request_images(gen.images, engine, img_err)) {
            send_error_response(fd, false, 400, "Bad Request", "invalid_request_error", img_err, cfg.cors_origin);
            return;
        }
    }

    const auto* stream_v = root.get("stream");
    const bool stream = stream_v ? stream_v->as_bool(false) : false;
    {
        std::string samp_err, samp_param;
        if (!parse_and_validate_openai_sampling(root, cfg, /*use_max_output_tokens_key=*/true,
                                                gen.max_tokens, gen.sampling, samp_err, samp_param)) {
            send_error_response(fd, false, 400, "Bad Request", "invalid_request_error", samp_err, cfg.cors_origin,
                                samp_param);
            return;
        }
    }

    gen.chat_opts.reasoning_effort = tokenizer::normalize_reasoning_effort(cfg.default_effort);
    if (gen.chat_opts.reasoning_effort.empty()) gen.chat_opts.reasoning_effort = "low";
    if (const auto* rs = root.get("reasoning"); rs && rs->is_object()) {
        if (const auto* ef = rs->get("effort"); ef && ef->is_string()) {
            if (auto e = tokenizer::normalize_reasoning_effort(ef->as_string()); !e.empty()) {
                gen.chat_opts.reasoning_effort = std::move(e);
            }
        }
    } else if (const auto* re = root.get("reasoning_effort"); re && re->is_string()) {
        if (auto e = tokenizer::normalize_reasoning_effort(re->as_string()); !e.empty()) {
            gen.chat_opts.reasoning_effort = std::move(e);
        }
    }
    {
        std::string budget_err, budget_param;
        if (!parse_optional_thinking_budget(root, /*check_reasoning_obj=*/true, gen.max_thinking_tokens, budget_err,
                                            budget_param)) {
            send_error_response(fd, false, 400, "Bad Request", "invalid_request_error", budget_err, cfg.cors_origin,
                                budget_param);
            return;
        }
    }

    // Parse OpenAI Responses API `tools` (supports both flat {type:"function", name, description, parameters}
    // and nested {type:"function", function:{name, description, parameters}}).
    std::vector<std::string> parsed_tools_py;
    std::vector<std::string> declared_tool_names;
    std::unordered_set<std::string> declared_tool_set;
    ToolParamSchemas parsed_tool_schemas;

    if (const auto* tl = root.get("tools"); tl && !tl->is_null()) {
        if (!tl->is_array()) {
            send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                "tools must be an array", cfg.cors_origin, "tools");
            return;
        }
        if (!tl->as_array().empty()) {
            std::vector<std::string> raw;
            if (!raw_top_level_array(body, "tools", raw) || raw.size() != tl->as_array().size()) {
                send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                    "failed to parse raw tools array", cfg.cors_origin);
                return;
            }
            for (size_t i = 0; i < tl->as_array().size(); ++i) {
                const auto& t = tl->as_array()[i];
                if (!t.is_object()) {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "each tools entry must be an object", cfg.cors_origin);
                    return;
                }
                const auto* ty = t.get("type");
                if (!ty || !ty->is_string() || ty->as_string() != "function") {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "only function tools are supported", cfg.cors_origin);
                    return;
                }
                if (const auto* fn = t.get("function"); fn && fn->is_object()) {
                    const auto* fn_name = fn->get("name");
                    if (!fn_name || !fn_name->is_string() || fn_name->as_string().empty()) {
                        send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                            "function tool requires non-empty name", cfg.cors_origin);
                        return;
                    }
                    parsed_tools_py.push_back(py_json(raw[i]));
                    if (const auto* ps = fn->get("parameters"); ps && ps->is_object()) {
                        auto ft = extract_param_schema_types(*ps);
                        if (!ft.empty()) parsed_tool_schemas[fn_name->as_string()] = std::move(ft);
                    }
                    if (declared_tool_set.insert(fn_name->as_string()).second) {
                        declared_tool_names.push_back(fn_name->as_string());
                    }
                } else {
                    const auto* fn_name = t.get("name");
                    if (!fn_name || !fn_name->is_string() || fn_name->as_string().empty()) {
                        send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                            "function tool requires non-empty name", cfg.cors_origin);
                        return;
                    }
                    const auto* desc_v = t.get("description");
                    std::string desc = (desc_v && desc_v->is_string()) ? desc_v->as_string() : std::string{};
                    std::string raw_params = "{}";
                    std::vector<std::pair<std::string, std::string>> members;
                    if (raw_object_members(raw[i], members)) {
                        for (auto& [mk, mv] : members) {
                            if (mk == "parameters") raw_params = mv;
                        }
                    }
                    const std::string wrapper =
                        "{\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(fn_name->as_string()) +
                        "\",\"description\":\"" + json_escape(desc) +
                        "\",\"parameters\":" + raw_params + "}}";
                    parsed_tools_py.push_back(py_json(wrapper));
                    if (const auto* ps = t.get("parameters"); ps && ps->is_object()) {
                        auto ft = extract_param_schema_types(*ps);
                        if (!ft.empty()) parsed_tool_schemas[fn_name->as_string()] = std::move(ft);
                    }
                    if (declared_tool_set.insert(fn_name->as_string()).second) {
                        declared_tool_names.push_back(fn_name->as_string());
                    }
                }
            }
        }
    }

    ToolChoiceSpec tc_spec;
    if (const auto* choice = root.get("tool_choice"); choice && !choice->is_null()) {
        if (choice->is_string()) {
            const std::string& cs = choice->as_string();
            if (cs == "auto") tc_spec.mode = ToolChoiceMode::Auto;
            else if (cs == "none") tc_spec.mode = ToolChoiceMode::None;
            else if (cs == "required") {
                if (declared_tool_names.empty()) {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "tool_choice \"required\" requires non-empty tools", cfg.cors_origin);
                    return;
                }
                tc_spec.mode = ToolChoiceMode::Required;
                tc_spec.allowed_names = declared_tool_names;
            } else {
                send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                    "invalid tool_choice", cfg.cors_origin);
                return;
            }
        } else if (choice->is_object()) {
            const auto* nv = choice->get("name");
            if (!nv) {
                if (const auto* fn_obj = choice->get("function"); fn_obj && fn_obj->is_object()) {
                    nv = fn_obj->get("name");
                }
            }
            if (!nv || !nv->is_string() || nv->as_string().empty() ||
                declared_tool_set.find(nv->as_string()) == declared_tool_set.end()) {
                send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                    "tool_choice function name not found in tools", cfg.cors_origin);
                return;
            }
            tc_spec.mode = ToolChoiceMode::Named;
            tc_spec.forced_name = nv->as_string();
            tc_spec.allowed_names = {tc_spec.forced_name};
        }
    }
    if (const auto* ptc = root.get("parallel_tool_calls"); ptc && ptc->is_bool()) {
        tc_spec.disable_parallel = !ptc->as_bool();
    }
    if (tc_spec.mode != ToolChoiceMode::None && !parsed_tools_py.empty()) {
        gen.chat_opts.tools = std::move(parsed_tools_py);
        gen.tool_schemas = std::move(parsed_tool_schemas);
        gen.tools_enabled = true;
    }
    if (std::string terr; !render_tools_for_format(tok, gen.chat_opts.tools, terr)) {
        send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                            "invalid_request_error", terr, cfg.cors_origin);
        return;
    }
    const bool forcing_tool = apply_tool_choice(tok, std::move(tc_spec), gen);

    // Optional structured output: text.format.{type:"json_object"|"json_schema"}
    if (const auto* tx = root.get("text"); tx && tx->is_object()) {
        if (const auto* fmt = tx->get("format"); fmt && fmt->is_object()) {
            const std::string ft = fmt->get("type") ? fmt->get("type")->as_string_or("text") : "text";
            if (ft == "json_object" && !forcing_tool) {
                gen.grammar_runner = std::make_unique<JsonGrammarRunner>(
                    JsonSchemaGrammar::make_json_object(), &tok, tok.eos_token_id(), tok.eot_token_id());
            } else if (ft == "json_schema") {
                const auto* sv = fmt->get("schema");
                if (!sv || !sv->is_object()) {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "text.format.schema object is required", cfg.cors_origin);
                    return;
                }
                JsonSchemaGrammar gram;
                std::string gerr;
                if (!JsonSchemaGrammar::from_json_schema(*sv, gram, gerr)) {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "invalid json_schema: " + gerr, cfg.cors_origin);
                    return;
                }
                if (!forcing_tool) {
                    gen.grammar_runner = std::make_unique<JsonGrammarRunner>(
                        std::move(gram), &tok, tok.eos_token_id(), tok.eot_token_id());
                }
            }
        }
    }

    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    const uint64_t seq_no = next_request_seq();
    const std::string resp_id = "resp_extensa_" + std::to_string(created) + "_" + std::to_string(seq_no);
    const std::string msg_item_id = "msg_extensa_" + std::to_string(created) + "_" + std::to_string(seq_no);
    gen.req_id = resp_id;

    auto make_call_id = [&](size_t idx) {
        return "call_" + std::to_string(created) + "_" + std::to_string(seq_no) + "_" + std::to_string(idx);
    };
    auto make_fc_item_id = [&](size_t idx) {
        return "fc_" + std::to_string(created) + "_" + std::to_string(seq_no) + "_" + std::to_string(idx);
    };
    auto send_resp_sse = [&](std::string_view ev_name, const std::string& data_json) -> bool {
        std::string frame;
        frame.reserve(ev_name.size() + data_json.size() + 20);
        frame += "event: ";
        frame.append(ev_name.data(), ev_name.size());
        frame += "\ndata: ";
        frame += data_json;
        frame += "\n\n";
        return send_chunked_frame(fd, frame);
    };

    bool msg_item_opened = false;
    size_t next_output_index = 0;
    size_t msg_output_index = 0;
    std::vector<size_t> tool_output_indices;
    std::vector<std::string> tool_names_seen;
    std::vector<std::string> tool_args_accum;

    GenerationCallbacks cb;
    bool stream_committed = false;
    if (stream) {
        cb.on_stream_open = [&]() -> bool {
            stream_committed = true;
            return fd.sse_open || send_str(fd, sse_response_headers(cfg.cors_origin));
        };
        cb.keepalive_ms = cfg.sse_keepalive_ms;
        cb.on_prefill_done = [&](uint32_t, uint32_t) -> bool {
            const std::string created_ev =
                "{\"type\":\"response.created\",\"response\":{\"id\":\"" + resp_id +
                "\",\"object\":\"response\",\"created_at\":" + std::to_string(created) +
                ",\"status\":\"in_progress\",\"model\":\"" + json_escape(model) + "\",\"output\":[]}}";
            return send_resp_sse("response.created", created_ev);
        };
        cb.on_text_delta = [&](bool is_reasoning, std::string_view text) -> bool {
            if (is_reasoning) {
                const std::string ev =
                    "{\"type\":\"response.reasoning_summary_text.delta\",\"delta\":\"" + json_escape(text) + "\"}";
                return send_resp_sse("response.reasoning_summary_text.delta", ev);
            }
            if (!msg_item_opened) {
                msg_item_opened = true;
                msg_output_index = next_output_index++;
                const std::string added =
                    "{\"type\":\"response.output_item.added\",\"output_index\":" + std::to_string(msg_output_index) +
                    ",\"item\":{\"id\":\"" + msg_item_id +
                    "\",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}";
                if (!send_resp_sse("response.output_item.added", added)) return false;
                const std::string part =
                    "{\"type\":\"response.content_part.added\",\"item_id\":\"" + msg_item_id +
                    "\",\"output_index\":" + std::to_string(msg_output_index) +
                    ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}";
                if (!send_resp_sse("response.content_part.added", part)) return false;
            }
            const std::string ev =
                "{\"type\":\"response.output_text.delta\",\"item_id\":\"" + msg_item_id +
                "\",\"output_index\":" + std::to_string(msg_output_index) +
                ",\"content_index\":0,\"delta\":\"" + json_escape(text) + "\"}";
            return send_resp_sse("response.output_text.delta", ev);
        };
        cb.on_tool_event = [&](const ToolStreamEvent& ev) -> bool {
            if (ev.kind == ToolStreamEvent::Kind::ToolStart) {
                const size_t oi = next_output_index++;
                if (tool_output_indices.size() <= ev.index) {
                    tool_output_indices.resize(ev.index + 1u, 0);
                    tool_names_seen.resize(ev.index + 1u);
                    tool_args_accum.resize(ev.index + 1u);
                }
                tool_output_indices[ev.index] = oi;
                tool_names_seen[ev.index] = ev.name;
                tool_args_accum[ev.index].clear();
                const std::string added =
                    "{\"type\":\"response.output_item.added\",\"output_index\":" + std::to_string(oi) +
                    ",\"item\":{\"id\":\"" + make_fc_item_id(ev.index) +
                    "\",\"type\":\"function_call\",\"status\":\"in_progress\",\"call_id\":\"" +
                    make_call_id(ev.index) + "\",\"name\":\"" + json_escape(ev.name) + "\",\"arguments\":\"\"}}";
                return send_resp_sse("response.output_item.added", added);
            }
            if (ev.kind == ToolStreamEvent::Kind::ArgsDelta && !ev.json_delta.empty()) {
                const size_t oi = (ev.index < tool_output_indices.size()) ? tool_output_indices[ev.index] : 0u;
                if (ev.index < tool_args_accum.size()) tool_args_accum[ev.index] += ev.json_delta;
                const std::string delta_ev =
                    "{\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"" + make_fc_item_id(ev.index) +
                    "\",\"output_index\":" + std::to_string(oi) +
                    ",\"delta\":\"" + json_escape(ev.json_delta) + "\"}";
                return send_resp_sse("response.function_call_arguments.delta", delta_ev);
            }
            if (ev.kind == ToolStreamEvent::Kind::ToolEnd) {
                const size_t oi = (ev.index < tool_output_indices.size()) ? tool_output_indices[ev.index] : 0u;
                const std::string args = (ev.index < tool_args_accum.size()) ? tool_args_accum[ev.index] : std::string{"{}"};
                const std::string nm = (ev.index < tool_names_seen.size()) ? tool_names_seen[ev.index] : std::string{};
                const std::string done_args =
                    "{\"type\":\"response.function_call_arguments.done\",\"item_id\":\"" + make_fc_item_id(ev.index) +
                    "\",\"output_index\":" + std::to_string(oi) +
                    ",\"arguments\":\"" + json_escape(args) + "\"}";
                if (!send_resp_sse("response.function_call_arguments.done", done_args)) return false;
                const std::string done_item =
                    "{\"type\":\"response.output_item.done\",\"output_index\":" + std::to_string(oi) +
                    ",\"item\":{\"id\":\"" + make_fc_item_id(ev.index) +
                    "\",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":\"" +
                    make_call_id(ev.index) + "\",\"name\":\"" + json_escape(nm) +
                    "\",\"arguments\":\"" + json_escape(args) + "\"}}";
                return send_resp_sse("response.output_item.done", done_item);
            }
            return true;
        };
    }

    GenerationResult res;
    run_generation(fd, gen, engine, tok, cb, res, metrics);
    if (is_result_dirty(res)) out_engine_dirty = true;
    else if (res.pending_compact) out_pending_compact = std::move(res.pending_compact);

    if (res.prompt_invalid) {
        send_error_response(fd, false, 400, "Bad Request", "invalid_request_error", res.err, cfg.cors_origin);
        return;
    }
    if (res.prefill_failed && !stream_committed) {
        send_error_response(fd, false, 500, "Internal Server Error", "server_error", res.err, cfg.cors_origin);
        return;
    }
    if (!res.client_alive) return;

    if (res.stop_reason == StopReasonKind::Error) {
        const std::string emsg = res.err.empty() ? "generation error" : res.err;
        if (stream) {
            const std::string fail_ev =
                "{\"type\":\"response.failed\",\"response\":{\"id\":\"" + resp_id +
                "\",\"object\":\"response\",\"status\":\"failed\",\"error\":{\"code\":\"server_error\",\"message\":\"" +
                json_escape(emsg) + "\"}}}";
            if (send_resp_sse("response.failed", fail_ev)) {
                send_chunked_eof(fd);
            }
        } else {
            send_error_response(fd, false, 500, "Internal Server Error", "server_error", emsg, cfg.cors_origin);
        }
        return;
    }

    const std::string status_str = (res.stop_reason == StopReasonKind::MaxTokens) ? "incomplete" : "completed";
    std::string output_arr = "[";
    bool first_item = true;
    auto push_out_comma = [&]() {
        if (!first_item) output_arr.push_back(',');
        first_item = false;
    };
    if (!res.full_reasoning.empty()) {
        push_out_comma();
        output_arr += "{\"id\":\"rs_extensa_" + std::to_string(created) + "_" + std::to_string(seq_no) +
                      "\",\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"" +
                      json_escape(res.full_reasoning) + "\"}]}";
    }
    if (!res.full_content.empty() || res.tool_calls.empty()) {
        push_out_comma();
        output_arr += "{\"id\":\"" + msg_item_id +
                      "\",\"type\":\"message\",\"status\":\"" + status_str +
                      "\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"" +
                      json_escape(res.full_content) + "\",\"annotations\":[]}]}";
    }
    for (size_t i = 0; i < res.tool_calls.size(); ++i) {
        push_out_comma();
        output_arr += "{\"id\":\"" + make_fc_item_id(i) +
                      "\",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":\"" +
                      make_call_id(i) + "\",\"name\":\"" + json_escape(res.tool_calls[i].name) +
                      "\",\"arguments\":\"" + json_escape(res.tool_calls[i].arguments_json) + "\"}";
    }
    output_arr.push_back(']');

    const std::string usage_json =
        "{\"input_tokens\":" + std::to_string(res.prompt_tokens) +
        ",\"input_tokens_details\":{\"cached_tokens\":" + std::to_string(res.cached_tokens) +
        "},\"output_tokens\":" + std::to_string(res.completion_tokens) +
        ",\"total_tokens\":" + std::to_string(res.prompt_tokens + res.completion_tokens) + "}";

    const std::string resp_obj =
        "{\"id\":\"" + resp_id + "\",\"object\":\"response\",\"created_at\":" + std::to_string(created) +
        ",\"status\":\"" + status_str + "\",\"model\":\"" + json_escape(model) +
        "\",\"output\":" + output_arr + ",\"output_text\":\"" + json_escape(res.full_content) +
        "\",\"usage\":" + usage_json + "}";

    if (stream) {
        if (msg_item_opened) {
            const std::string text_done =
                "{\"type\":\"response.output_text.done\",\"item_id\":\"" + msg_item_id +
                "\",\"output_index\":" + std::to_string(msg_output_index) +
                ",\"content_index\":0,\"text\":\"" + json_escape(res.full_content) + "\"}";
            (void) send_resp_sse("response.output_text.done", text_done);
            const std::string item_done =
                "{\"type\":\"response.output_item.done\",\"output_index\":" + std::to_string(msg_output_index) +
                ",\"item\":{\"id\":\"" + msg_item_id + "\",\"type\":\"message\",\"status\":\"" + status_str +
                "\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"" +
                json_escape(res.full_content) + "\",\"annotations\":[]}]}}";
            (void) send_resp_sse("response.output_item.done", item_done);
        }
        const std::string completed_ev =
            "{\"type\":\"response.completed\",\"response\":" + resp_obj + "}";
        if (send_resp_sse("response.completed", completed_ev)) {
            send_chunked_eof(fd);
        }
    } else {
        send_json_response(fd, 200, "OK", resp_obj, cfg.cors_origin);
    }
}

}  // namespace extensa::server
