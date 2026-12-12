#include "targets/qwen3/impl/frontend/chat_template.h"

#include "targets/qwen3/impl/frontend/digest.h"
#include "ninfer/targets/qwen3/generation_recovery.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <locale.h>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <string_view>

namespace ninfer::targets::qwen3::frontend_internal {
namespace {

using OrderedJson = nlohmann::ordered_json;

constexpr Sha256Digest kThinkingToggleTemplateDigest{
    0xe8, 0x4f, 0x32, 0xa2, 0x3f, 0xdd, 0xa2, 0x76, 0x89, 0xf8, 0x68, 0xaa, 0x4a, 0x1a, 0x56, 0x21,
    0xf4, 0x11, 0x33, 0xe5, 0x1a, 0x48, 0xd7, 0xf3, 0xef, 0xcb, 0xea, 0x28, 0x39, 0x57, 0x42, 0x59,
};

constexpr Sha256Digest kReasoningEffortTemplateDigest{
    0xc3, 0xcf, 0x9e, 0x34, 0xab, 0xf4, 0xf9, 0xe3, 0x6c, 0x2d, 0x72, 0x16, 0x5a, 0xa9, 0xc1, 0x32,
    0xd3, 0xe2, 0xa7, 0x25, 0xb6, 0xc2, 0x58, 0x6a, 0xaa, 0x3a, 0x8a, 0xf9, 0xd7, 0xa8, 0x10, 0x41,
};

// Byte identity of tokenizer-compat/chat_template.jinja (including its CRLF endings).
constexpr Sha256Digest kQwen4TemplateDigest{
    0x33, 0xd8, 0xfe, 0x1c, 0xbc, 0x49, 0xb3, 0x32, 0x0a, 0xf4, 0xaf, 0xe5, 0x4b, 0x00, 0xb9, 0xcb,
    0x14, 0xdb, 0xf2, 0x67, 0x45, 0xe2, 0x28, 0x4f, 0xa6, 0x01, 0xbb, 0xf4, 0x6e, 0xb9, 0x58, 0xe0,
};

constexpr std::string_view kLowReasoningInstructions =
    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to "
    "the conclusion without unnecessary elaboration.";

constexpr std::string_view kXHighReasoningInstructions =
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
    "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and "
    "clarity in the final answer.";

// Appends template markup and client text while recording which bytes are literal.
class RenderBuffer {
public:
    void markup(std::string_view text) { text_ += text; }

    void literal(std::string_view text) {
        if (text.empty()) { return; }
        const std::size_t begin = text_.size();
        text_ += text;
        if (!spans_.empty() && spans_.back().end == begin) {
            spans_.back().end = text_.size();
        } else {
            spans_.push_back(ByteSpan{.begin = begin, .end = text_.size()});
        }
    }

    // A separate native encoder data segment: even adjacent spans must not merge in BPE.
    void segment(std::string_view text) {
        if (text.empty()) { return; }
        const std::size_t begin = text_.size();
        text_ += text;
        spans_.push_back(ByteSpan{.begin = begin, .end = text_.size()});
    }

    void append(const RenderedFragment& fragment) {
        const std::size_t base = text_.size();
        text_ += fragment.text;
        for (const ByteSpan span : fragment.literal_spans) {
            if (!spans_.empty() && spans_.back().end == base + span.begin) {
                spans_.back().end = base + span.end;
            } else {
                spans_.push_back(ByteSpan{.begin = base + span.begin, .end = base + span.end});
            }
        }
    }

    [[nodiscard]] std::size_t size() const noexcept { return text_.size(); }

    [[nodiscard]] RenderedFragment take() && {
        return RenderedFragment{.text = std::move(text_), .literal_spans = std::move(spans_)};
    }

private:
    std::string text_;
    std::vector<ByteSpan> spans_;
};

bool is_instruction_role(ChatRole role) noexcept {
    return role == ChatRole::System || role == ChatRole::Developer;
}

void validate_instruction_message(const ChatMessage& message) {
    if (message.has_media()) {
        throw std::invalid_argument(
            "system and developer messages cannot contain images or videos");
    }
    if (!message.reasoning_content.empty() || !message.tool_calls.empty() ||
        !message.tool_call_id.empty()) {
        throw std::invalid_argument("system and developer messages may contain only text content");
    }
}

std::string trim_ascii_whitespace(const std::string& text) {
    std::size_t begin = 0;
    while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
        ++begin;
    }

    std::size_t end = text.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) { --end; }
    return text.substr(begin, end - begin);
}

RenderedFragment trim_ascii_whitespace(const RenderedFragment& fragment) {
    const std::string& text = fragment.text;
    std::size_t begin       = 0;
    while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])) != 0) {
        ++begin;
    }
    std::size_t end = text.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1])) != 0) { --end; }
    RenderedFragment trimmed{.text = text.substr(begin, end - begin), .literal_spans = {}};
    for (const ByteSpan span : fragment.literal_spans) {
        const std::size_t clipped_begin = std::max(span.begin, begin);
        const std::size_t clipped_end   = std::min(span.end, end);
        if (clipped_begin < clipped_end) {
            trimmed.literal_spans.push_back(
                ByteSpan{.begin = clipped_begin - begin, .end = clipped_end - begin});
        }
    }
    return trimmed;
}

bool starts_with(const std::string& text, std::string_view prefix) {
    return text.size() >= prefix.size() && text.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(const std::string& text, std::string_view suffix) {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

long last_real_user_query(const std::vector<ChatMessage>& messages) {
    for (long i = static_cast<long>(messages.size()) - 1; i >= 0; --i) {
        const ChatMessage& message = messages[static_cast<std::size_t>(i)];
        if (message.role != ChatRole::User) { continue; }
        const std::string content = trim_ascii_whitespace(message.rendered_content().text);
        if (!(starts_with(content, "<tool_response>") && ends_with(content, "</tool_response>"))) {
            return i;
        }
    }
    throw std::invalid_argument("no user query found in chat messages");
}

// Split an assistant turn into (reasoning, content) exactly as the Qwen3 jinja
// does when reasoning_content is not provided: reasoning is the text between the
// last <think> and the first </think>; content is everything after the last
// </think>. When there is no </think> the whole thing is content and reasoning is
// empty. The parts are byte ranges of the input so its literal spans (and any
// media markup) carry over to each part.
struct ThinkSplit {
    std::size_t reasoning_begin = 0;
    std::size_t reasoning_end   = 0;
    std::size_t content_begin   = 0;
};

ThinkSplit derive_think_split(const std::string& content) {
    constexpr std::string_view kOpen  = "<think>";
    constexpr std::string_view kClose = "</think>";
    const std::size_t first_close     = content.find(kClose);
    if (first_close == std::string::npos) { return {}; }
    // reasoning = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n')
    std::size_t reasoning_end = first_close;
    while (reasoning_end > 0 && content[reasoning_end - 1] == '\n') { --reasoning_end; }
    const std::size_t last_open = std::string_view(content).substr(0, reasoning_end).rfind(kOpen);
    std::size_t reasoning_begin = last_open == std::string::npos ? 0 : last_open + kOpen.size();
    while (reasoning_begin < reasoning_end && content[reasoning_begin] == '\n') {
        ++reasoning_begin;
    }
    // content = content.split('</think>')[-1].lstrip('\n')
    std::size_t content_begin = content.rfind(kClose) + kClose.size();
    while (content_begin < content.size() && content[content_begin] == '\n') { ++content_begin; }
    return {reasoning_begin, reasoning_end, content_begin};
}

RenderedFragment slice_fragment(const RenderedFragment& fragment, std::size_t begin,
                                std::size_t end) {
    RenderedFragment out{.text = fragment.text.substr(begin, end - begin), .literal_spans = {}};
    for (const ByteSpan span : fragment.literal_spans) {
        const std::size_t clipped_begin = std::max(span.begin, begin);
        const std::size_t clipped_end   = std::min(span.end, end);
        if (clipped_begin < clipped_end) {
            out.literal_spans.push_back(
                ByteSpan{.begin = clipped_begin - begin, .end = clipped_end - begin});
        }
    }
    return out;
}

constexpr std::string_view kToolInstructions =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n"
    "<function=example_function_name>\n"
    "<parameter=example_parameter_1>\n"
    "value_1\n"
    "</parameter>\n"
    "<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\n"
    "that can span\n"
    "multiple lines\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>\n\n"
    "<IMPORTANT>\n"
    "Reminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block "
    "must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the "
    "function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current "
    "knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>";

// Signals that the fast JSON walker cannot handle the input; callers fall back to the full parser.
struct JsonWalkError : std::exception {};

void skip_json_ws(std::string_view text, std::size_t& index) {
    while (index < text.size()) {
        const char byte = text[index];
        if (byte != ' ' && byte != '\t' && byte != '\n' && byte != '\r') { return; }
        ++index;
    }
}

bool json_ident_continue(char byte) noexcept {
    return (byte >= '0' && byte <= '9') || (byte >= 'a' && byte <= 'z') ||
           (byte >= 'A' && byte <= 'Z') || byte == '_';
}

std::uint32_t json_hex4(std::string_view text, std::size_t index) {
    if (index + 4 > text.size()) { throw JsonWalkError{}; }
    std::uint32_t value = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        const char byte = text[index + i];
        value <<= 4U;
        if (byte >= '0' && byte <= '9') {
            value |= static_cast<std::uint32_t>(byte - '0');
        } else if (byte >= 'a' && byte <= 'f') {
            value |= static_cast<std::uint32_t>(byte - 'a' + 10);
        } else if (byte >= 'A' && byte <= 'F') {
            value |= static_cast<std::uint32_t>(byte - 'A' + 10);
        } else {
            throw JsonWalkError{};
        }
    }
    return value;
}

void append_utf8(std::string& out, std::uint32_t codepoint) {
    if (codepoint < 0x80U) {
        out.push_back(static_cast<char>(codepoint));
    } else if (codepoint < 0x800U) {
        out.push_back(static_cast<char>(0xC0U | (codepoint >> 6U)));
        out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    } else if (codepoint < 0x10000U) {
        out.push_back(static_cast<char>(0xE0U | (codepoint >> 12U)));
        out.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    } else if (codepoint <= 0x10FFFFU) {
        out.push_back(static_cast<char>(0xF0U | (codepoint >> 18U)));
        out.push_back(static_cast<char>(0x80U | ((codepoint >> 12U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((codepoint >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (codepoint & 0x3FU)));
    } else {
        throw JsonWalkError{};
    }
}

void append_json_escaped(std::string& out, std::string_view text) {
    out.push_back('"');
    for (const unsigned char byte : text) {
        switch (byte) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (byte < 0x20U) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", byte);
                out += buf;
            } else {
                out.push_back(static_cast<char>(byte));
            }
            break;
        }
    }
    out.push_back('"');
}

std::string decode_json_string(std::string_view text, std::size_t& index) {
    skip_json_ws(text, index);
    if (index >= text.size() || text[index] != '"') { throw JsonWalkError{}; }
    ++index;
    std::string out;
    while (index < text.size()) {
        const unsigned char byte = static_cast<unsigned char>(text[index++]);
        if (byte == '"') { return out; }
        if (byte == '\\') {
            if (index >= text.size()) { throw JsonWalkError{}; }
            const char escape = text[index++];
            switch (escape) {
            case '"':
            case '\\':
            case '/':
                out.push_back(escape);
                break;
            case 'b':
                out.push_back('\b');
                break;
            case 'f':
                out.push_back('\f');
                break;
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            case 'u': {
                std::uint32_t codepoint = json_hex4(text, index);
                index += 4;
                if (codepoint >= 0xD800U && codepoint <= 0xDBFFU) {
                    if (index + 6 > text.size() || text[index] != '\\' || text[index + 1] != 'u') {
                        throw JsonWalkError{};
                    }
                    index += 2;
                    const std::uint32_t low = json_hex4(text, index);
                    index += 4;
                    if (low < 0xDC00U || low > 0xDFFFU) { throw JsonWalkError{}; }
                    codepoint = 0x10000U + ((codepoint - 0xD800U) << 10U) + (low - 0xDC00U);
                } else if (codepoint >= 0xDC00U && codepoint <= 0xDFFFU) {
                    throw JsonWalkError{};
                }
                append_utf8(out, codepoint);
                break;
            }
            default:
                throw JsonWalkError{};
            }
        } else if (byte < 0x20U) {
            throw JsonWalkError{};
        } else {
            out.push_back(static_cast<char>(byte));
        }
    }
    throw JsonWalkError{};
}

// Python loads integer literals losslessly and float literals as binary64. Serialize the
// latter using the shortest round-trip digits and Python's fixed/scientific cutoff.
void append_qwen4_number(std::string& out, std::string_view number) {
    if (number.find_first_of(".eE") == std::string_view::npos) {
        out += number == "-0" ? "0" : number;
        return;
    }
    double value;
    const auto parsed = std::from_chars(number.data(), number.data() + number.size(), value);
    if (parsed.ec == std::errc::result_out_of_range) {
        // from_chars leaves value unchanged on range errors; Python produces a signed zero
        // or infinity. Use a locale-independent conversion for those boundary cases.
        static const std::unique_ptr<std::remove_pointer_t<locale_t>, decltype(&freelocale)>
            c_locale(newlocale(LC_NUMERIC_MASK, "C", nullptr), freelocale);
        if (!c_locale) { throw std::runtime_error("could not create C numeric locale"); }
        value = strtod_l(std::string(number).c_str(), nullptr, c_locale.get());
    } else if (parsed.ec != std::errc{} || parsed.ptr != number.data() + number.size()) {
        throw JsonWalkError{};
    }
    if (std::signbit(value)) { out += '-'; }
    if (std::isinf(value)) {
        out += "Infinity";
        return;
    }

    std::array<char, 32> buf;
    const auto rep = std::to_chars(buf.data(), buf.data() + buf.size(), std::abs(value),
                                   std::chars_format::scientific);
    if (rep.ec != std::errc{}) { throw std::logic_error("could not format Qwen4 float"); }
    const std::string_view scientific(buf.data(), rep.ptr);
    const auto exp = scientific.find('e');
    int exponent   = 0;
    std::from_chars(scientific.data() + exp + 2, rep.ptr, exponent);
    if (scientific[exp + 1] == '-') { exponent = -exponent; }
    if (exponent < -4 || exponent >= 16) {
        out += scientific;
        return;
    }

    const auto tail = exp > 1 ? scientific.substr(2, exp - 2) : std::string_view{};
    if (exponent < 0) {
        out += "0.";
        out.append(static_cast<std::size_t>(-exponent - 1), '0');
        out += scientific.front();
        out += tail;
    } else {
        const auto integral_digits = static_cast<std::size_t>(exponent);
        const auto integral_tail   = std::min(integral_digits, tail.size());
        out += scientific.front();
        out += tail.substr(0, integral_tail);
        out.append(integral_digits - integral_tail, '0');
        out += '.';
        out += integral_tail < tail.size() ? tail.substr(integral_tail) : "0";
    }
}

void append_tojson_value(std::string& out, std::string_view text, std::size_t& index,
                         bool qwen4 = false);

// Store canonical value bytes rather than rounding large JSON integers in a DOM. Assigning
// repeated keys keeps their first position and last value, like json.loads into a Python dict.
OrderedJson qwen4_json_object(std::string_view text, std::size_t& index) {
    skip_json_ws(text, index);
    if (index == text.size() || text[index++] != '{') { throw JsonWalkError{}; }
    skip_json_ws(text, index);
    auto object = OrderedJson::object();
    if (index < text.size() && text[index] == '}') {
        ++index;
        return object;
    }
    for (;;) {
        auto key = decode_json_string(text, index);
        skip_json_ws(text, index);
        if (index == text.size() || text[index++] != ':') { throw JsonWalkError{}; }
        std::string value;
        append_tojson_value(value, text, index, true);
        object[std::move(key)] = std::move(value);
        skip_json_ws(text, index);
        if (index == text.size()) { throw JsonWalkError{}; }
        const auto sep = text[index++];
        if (sep == '}') { return object; }
        if (sep != ',') { throw JsonWalkError{}; }
    }
}

void append_qwen4_json_object(std::string& out, const OrderedJson& object) {
    out += '{';
    for (auto it = object.begin(); it != object.end(); ++it) {
        if (it != object.begin()) { out += ", "; }
        append_json_escaped(out, it.key());
        out += ": ";
        out += it.value().get_ref<const std::string&>();
    }
    out += '}';
}

void append_tojson_value(std::string& out, std::string_view text, std::size_t& index, bool qwen4) {
    skip_json_ws(text, index);
    if (index >= text.size()) { throw JsonWalkError{}; }
    const char byte = text[index];
    if (byte == '"') {
        const std::string decoded = decode_json_string(text, index);
        append_json_escaped(out, decoded);
        return;
    }
    if (byte == '{') {
        if (qwen4) {
            append_qwen4_json_object(out, qwen4_json_object(text, index));
            return;
        }
        ++index;
        out.push_back('{');
        skip_json_ws(text, index);
        bool first = true;
        while (index < text.size() && text[index] != '}') {
            if (!first) {
                if (text[index] != ',') { throw JsonWalkError{}; }
                ++index;
                skip_json_ws(text, index);
                if (index < text.size() && text[index] == '}') { throw JsonWalkError{}; }
                out += ", ";
            }
            first                 = false;
            const std::string key = decode_json_string(text, index);
            append_json_escaped(out, key);
            skip_json_ws(text, index);
            if (index >= text.size() || text[index] != ':') { throw JsonWalkError{}; }
            ++index;
            out += ": ";
            append_tojson_value(out, text, index);
            skip_json_ws(text, index);
        }
        if (index >= text.size() || text[index] != '}') { throw JsonWalkError{}; }
        ++index;
        out.push_back('}');
        return;
    }
    if (byte == '[') {
        ++index;
        out.push_back('[');
        skip_json_ws(text, index);
        bool first = true;
        while (index < text.size() && text[index] != ']') {
            if (!first) {
                if (text[index] != ',') { throw JsonWalkError{}; }
                ++index;
                skip_json_ws(text, index);
                if (index < text.size() && text[index] == ']') { throw JsonWalkError{}; }
                out += ", ";
            }
            first = false;
            append_tojson_value(out, text, index, qwen4);
            skip_json_ws(text, index);
        }
        if (index >= text.size() || text[index] != ']') { throw JsonWalkError{}; }
        ++index;
        out.push_back(']');
        return;
    }
    if (text.compare(index, 4, "true") == 0 &&
        (index + 4 == text.size() || !json_ident_continue(text[index + 4]))) {
        out += "true";
        index += 4;
        return;
    }
    if (text.compare(index, 5, "false") == 0 &&
        (index + 5 == text.size() || !json_ident_continue(text[index + 5]))) {
        out += "false";
        index += 5;
        return;
    }
    if (text.compare(index, 4, "null") == 0 &&
        (index + 4 == text.size() || !json_ident_continue(text[index + 4]))) {
        out += "null";
        index += 4;
        return;
    }
    const std::size_t start = index;
    if (text[index] == '-') { ++index; }
    if (index >= text.size() || text[index] < '0' || text[index] > '9') { throw JsonWalkError{}; }
    if (text[index] == '0') {
        ++index;
        if (index < text.size() && text[index] >= '0' && text[index] <= '9') {
            throw JsonWalkError{};
        }
    } else {
        while (index < text.size() && text[index] >= '0' && text[index] <= '9') { ++index; }
    }
    if (index < text.size() && text[index] == '.') {
        ++index;
        if (index >= text.size() || text[index] < '0' || text[index] > '9') {
            throw JsonWalkError{};
        }
        while (index < text.size() && text[index] >= '0' && text[index] <= '9') { ++index; }
    }
    if (index < text.size() && (text[index] == 'e' || text[index] == 'E')) {
        ++index;
        if (index < text.size() && (text[index] == '+' || text[index] == '-')) { ++index; }
        if (index >= text.size() || text[index] < '0' || text[index] > '9') {
            throw JsonWalkError{};
        }
        while (index < text.size() && text[index] >= '0' && text[index] <= '9') { ++index; }
    }
    const auto number = text.substr(start, index - start);
    if (qwen4) {
        append_qwen4_number(out, number);
    } else {
        out += number;
    }
}

std::string tojson_text(const OrderedJson& value) {
    if (value.is_array()) {
        std::string rendered = "[";
        for (std::size_t index = 0; index < value.size(); ++index) {
            if (index != 0) { rendered += ", "; }
            rendered += tojson_text(value[index]);
        }
        rendered += ']';
        return rendered;
    }
    if (value.is_object()) {
        std::string rendered = "{";
        std::size_t index    = 0;
        for (auto it = value.begin(); it != value.end(); ++it, ++index) {
            if (index != 0) { rendered += ", "; }
            rendered += OrderedJson(it.key()).dump();
            rendered += ": ";
            rendered += tojson_text(it.value());
        }
        rendered += '}';
        return rendered;
    }
    return value.dump();
}

std::string tojson_text_from_json(std::string_view json) {
    try {
        std::size_t index = 0;
        std::string out;
        out.reserve(json.size() + json.size() / 8);
        append_tojson_value(out, json, index);
        skip_json_ws(json, index);
        if (index != json.size()) { throw JsonWalkError{}; }
        return out;
    } catch (const JsonWalkError&) { return tojson_text(OrderedJson::parse(json)); }
}

std::string parameter_text(const OrderedJson& value) {
    if (value.is_string()) { return value.get<std::string>(); }
    return tojson_text(value);
}

// Tool-call markup is structural; the function name, parameter keys and values came from the
// client and stay literal.
void render_tool_call_from_json(RenderBuffer& out, const ToolCall& call) {
    std::size_t index = 0;
    skip_json_ws(call.arguments_json, index);
    if (index >= call.arguments_json.size() || call.arguments_json[index] != '{') {
        throw JsonWalkError{};
    }
    ++index;
    RenderBuffer rendered;
    rendered.markup("<tool_call>\n<function=");
    rendered.literal(call.name);
    rendered.markup(">\n");
    skip_json_ws(call.arguments_json, index);
    bool first = true;
    while (index < call.arguments_json.size() && call.arguments_json[index] != '}') {
        if (!first) {
            if (call.arguments_json[index] != ',') { throw JsonWalkError{}; }
            ++index;
            skip_json_ws(call.arguments_json, index);
            if (index < call.arguments_json.size() && call.arguments_json[index] == '}') {
                throw JsonWalkError{};
            }
        }
        first                 = false;
        const std::string key = decode_json_string(call.arguments_json, index);
        skip_json_ws(call.arguments_json, index);
        if (index >= call.arguments_json.size() || call.arguments_json[index] != ':') {
            throw JsonWalkError{};
        }
        ++index;
        skip_json_ws(call.arguments_json, index);
        std::string value;
        if (index < call.arguments_json.size() && call.arguments_json[index] == '"') {
            value = decode_json_string(call.arguments_json, index);
        } else {
            append_tojson_value(value, call.arguments_json, index);
        }
        rendered.markup("<parameter=");
        rendered.literal(key);
        rendered.markup(">\n");
        rendered.literal(value);
        rendered.markup("\n</parameter>\n");
        skip_json_ws(call.arguments_json, index);
    }
    if (index >= call.arguments_json.size() || call.arguments_json[index] != '}') {
        throw JsonWalkError{};
    }
    ++index;
    skip_json_ws(call.arguments_json, index);
    if (index != call.arguments_json.size()) { throw JsonWalkError{}; }
    rendered.markup("</function>\n</tool_call>");
    out.append(std::move(rendered).take());
}

void render_tool_call(RenderBuffer& out, const ToolCall& call, bool allow_empty_arguments) {
    if (allow_empty_arguments && call.arguments_json.empty()) {
        out.markup("<tool_call>\n<function=");
        out.literal(call.name);
        out.markup(">\n</function>\n</tool_call>");
        return;
    }
    try {
        render_tool_call_from_json(out, call);
    } catch (const JsonWalkError&) {
        OrderedJson args = OrderedJson::parse(call.arguments_json);
        if (!args.is_object()) {
            throw std::invalid_argument("tool call arguments must be a JSON object");
        }
        out.markup("<tool_call>\n<function=");
        out.literal(call.name);
        out.markup(">\n");
        for (auto it = args.begin(); it != args.end(); ++it) {
            out.markup("<parameter=");
            out.literal(it.key());
            out.markup(">\n");
            out.literal(parameter_text(it.value()));
            out.markup("\n</parameter>\n");
        }
        out.markup("</function>\n</tool_call>");
    }
}

void render_tools_system_block(RenderBuffer& out, const std::vector<std::string>& tool_jsons,
                               const RenderedFragment& leading_instruction,
                               std::string_view reasoning_instructions) {
    out.markup("<|im_start|>system\n");
    if (!reasoning_instructions.empty()) {
        out.markup(reasoning_instructions);
        out.markup("\n\n");
    }
    out.markup("# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for (const std::string& tool : tool_jsons) {
        out.markup("\n");
        out.literal(tojson_text_from_json(tool));
    }
    out.markup("\n</tools>");
    out.markup(kToolInstructions);
    if (!leading_instruction.text.empty()) {
        out.markup("\n\n");
        out.append(leading_instruction);
    }
    out.markup("<|im_end|>\n");
}

std::string_view resolve_reasoning_instructions(ChatTemplateSemantics semantics,
                                                const ChatRenderOptions& options) {
    if (semantics == ChatTemplateSemantics::ThinkingToggle) {
        if (options.reasoning_effort) {
            throw std::invalid_argument("loaded chat template does not support reasoning effort");
        }
        return {};
    }
    if (!options.enable_thinking) {
        if (options.reasoning_effort) {
            throw std::invalid_argument(
                "reasoning effort cannot be combined with disabled thinking");
        }
        return {};
    }

    switch (options.reasoning_effort.value_or(ReasoningEffort::XHigh)) {
    case ReasoningEffort::Low:
        return kLowReasoningInstructions;
    case ReasoningEffort::Medium:
        return {};
    case ReasoningEffort::XHigh:
        return kXHighReasoningInstructions;
    }
    throw std::invalid_argument("invalid reasoning effort");
}

void append_rendered_messages(RenderBuffer& rendered, const std::vector<ChatMessage>& messages,
                              std::size_t begin, const ChatRenderOptions& options,
                              bool effort_template, bool preserve_thinking, long last_query_index,
                              int& image_count, int& video_count,
                              std::optional<RewriteCheckpointByteSpec>* rewrite_checkpoint,
                              std::vector<std::size_t>* turn_closure_offsets,
                              std::optional<std::size_t>* final_assistant_byte_begin,
                              std::optional<bool>* latest_assistant_has_reasoning = nullptr,
                              std::optional<std::size_t>* system_prompt_end       = nullptr) {
    bool leading_instructions = true;
    for (std::size_t i = begin; i < messages.size(); ++i) {
        const ChatMessage& message = messages[i];
        if (is_instruction_role(message.role)) { validate_instruction_message(message); }
        const RenderedFragment content = trim_ascii_whitespace(
            message.rendered_content(options.add_vision_id, &image_count, &video_count));
        if (is_instruction_role(message.role)) {
            rendered.markup("<|im_start|>system\n");
            rendered.append(content);
            rendered.markup("<|im_end|>\n");
            if (leading_instructions && system_prompt_end) { *system_prompt_end = rendered.size(); }
            continue;
        }
        leading_instructions = false;
        if (message.role == ChatRole::User) {
            rendered.markup("<|im_start|>user\n");
            rendered.append(content);
            rendered.markup("<|im_end|>\n");
            continue;
        }
        if (message.role == ChatRole::Tool) {
            const bool opens_group = i > 0 && messages[i - 1].role != ChatRole::Tool;
            const bool closes_group =
                i + 1 == messages.size() || messages[i + 1].role != ChatRole::Tool;
            if (opens_group) { rendered.markup("<|im_start|>user"); }
            rendered.markup("\n<tool_response>\n");
            rendered.append(content);
            rendered.markup("\n</tool_response>");
            if (closes_group) { rendered.markup("<|im_end|>\n"); }
            continue;
        }

        if (message.role != ChatRole::Assistant) {
            throw std::invalid_argument("unsupported chat role value");
        }

        RenderedFragment reasoning;
        RenderedFragment body = content;
        if (!message.reasoning_content.empty()) {
            reasoning.text = message.reasoning_content;
            reasoning.literal_spans.push_back(
                ByteSpan{.begin = 0, .end = message.reasoning_content.size()});
        } else if (!effort_template) {
            const ThinkSplit split = derive_think_split(content.text);
            reasoning = slice_fragment(content, split.reasoning_begin, split.reasoning_end);
            body      = slice_fragment(content, split.content_begin, content.text.size());
        }
        reasoning = trim_ascii_whitespace(reasoning);
        if (latest_assistant_has_reasoning != nullptr) {
            *latest_assistant_has_reasoning = !reasoning.text.empty();
        }

        const bool keep_thinking = preserve_thinking || (static_cast<long>(i) > last_query_index);
        rendered.markup("<|im_start|>assistant\n");
        if (final_assistant_byte_begin != nullptr && !options.add_generation_prompt &&
            i + 1 == messages.size()) {
            *final_assistant_byte_begin = rendered.size();
        }
        if (!preserve_thinking && turn_closure_offsets != nullptr) {
            turn_closure_offsets->push_back(rendered.size());
        }
        if (rewrite_checkpoint != nullptr && !preserve_thinking &&
            !rewrite_checkpoint->has_value() && static_cast<long>(i) > last_query_index) {
            *rewrite_checkpoint = RewriteCheckpointByteSpec{
                .kind = RewriteCheckpointKind::TurnClosure, .offset = rendered.size()};
        }
        // Official Qwen3.8 Jinja still wraps whenever keep_thinking. The C++ clone
        // omits an empty reasoning wrapper so history does not inject the
        // no-thinking cue `<think>\n\n</think>\n\n`.
        if (keep_thinking && !(effort_template && reasoning.text.empty())) {
            rendered.markup("<think>\n");
            rendered.append(reasoning);
            rendered.markup("\n</think>\n\n");
        }
        rendered.append(body);
        if (!message.tool_calls.empty()) {
            const bool body_has_text = !trim_ascii_whitespace(body.text).empty();
            for (std::size_t call_index = 0; call_index < message.tool_calls.size(); ++call_index) {
                if (call_index == 0) {
                    if (body_has_text) { rendered.markup("\n\n"); }
                } else {
                    rendered.markup("\n");
                }
                render_tool_call(rendered, message.tool_calls[call_index], effort_template);
            }
        }
        rendered.markup("<|im_end|>\n");
    }
}

// Qwen4 follows encoding_qwen4.py, not the Jinja compatibility approximation.
std::string_view qwen4_effort(const ChatRenderOptions& options) {
    if (!options.enable_thinking) {
        if (options.reasoning_effort) {
            throw std::invalid_argument(
                "reasoning effort cannot be combined with disabled thinking");
        }
        return "off";
    }
    if (!options.reasoning_effort) { return "high"; }
    switch (*options.reasoning_effort) {
    case ReasoningEffort::Low:
        return "low";
    case ReasoningEffort::XHigh:
        return "xhigh";
    case ReasoningEffort::Medium:
        throw std::invalid_argument(
            "the Qwen4 chat template supports low, xhigh, or omitted effort, not medium");
    }
    throw std::invalid_argument("invalid reasoning effort");
}

// Python str.strip() uses Unicode whitespace plus these control separators.
std::string_view qwen4_strip(std::string_view text, bool left = true, bool right = true) {
    const auto points   = text::unicode_internal::utf8_codepoints(text, "Qwen4 chat text");
    const auto is_space = [](const auto& point) {
        const auto value = point.value;
        return text::unicode_internal::is_whitespace(value) || (value >= 0x1C && value <= 0x1F) ||
               value == 0x85;
    };
    auto begin = points.begin();
    auto end   = points.end();
    if (left) {
        while (begin != end && is_space(*begin)) { ++begin; }
    }
    if (right) {
        while (begin != end && is_space(end[-1])) { --end; }
    }
    if (begin == end) { return {}; }
    return text.substr(begin->offset, end[-1].offset + end[-1].length - begin->offset);
}

void append_qwen4_content(RenderBuffer& out, const ChatMessage& message, bool trim) {
    std::vector<std::string_view> parts;
    parts.reserve(message.parts.size());
    for (const auto& part : message.parts) {
        if (part.kind != ChatPartKind::Text) {
            throw std::invalid_argument("Qwen4 only supports text content");
        }
        parts.push_back(part.text);
    }
    if (trim) {
        for (auto& part : parts) {
            part = qwen4_strip(part, true, false);
            if (!part.empty()) { break; }
        }
        for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
            *it = qwen4_strip(*it, false, true);
            if (!it->empty()) { break; }
        }
    }
    for (const auto part : parts) { out.segment(part); }
}

std::string qwen4_tool_schema(std::string_view source) {
    try {
        std::size_t pos = 0;
        const auto tool = qwen4_json_object(source, pos);
        skip_json_ws(source, pos);
        if (pos != source.size()) { throw JsonWalkError{}; }
        const auto function = tool.find("function");
        std::string rendered;
        if (function != tool.end() && tool.value("type", "") == "\"function\"") {
            append_qwen4_json_object(rendered, tool);
        } else {
            rendered = "{\"type\": \"function\", \"function\": ";
            if (function == tool.end()) {
                append_qwen4_json_object(rendered, tool);
            } else {
                rendered += function->get_ref<const std::string&>();
            }
            rendered += '}';
        }
        return rendered;
    } catch (const JsonWalkError&) {
        throw std::invalid_argument("tool declaration must be a valid JSON object");
    }
}

std::string qwen4_tool_call_body(const ToolCall& call) {
    std::string body = "<function=" + call.name + ">\n";
    const auto args  = qwen4_strip(call.arguments_json);
    if (args.empty() || args == "null") { return body + "</function>\n"; }
    std::size_t pos    = 0;
    const auto consume = [&](char expected) {
        skip_json_ws(args, pos);
        if (pos == args.size() || args[pos] != expected) { return false; }
        ++pos;
        return true;
    };
    const auto append_object = [&] {
        const auto object = qwen4_json_object(args, pos);
        for (auto it = object.begin(); it != object.end(); ++it) {
            const auto& value = it.value().get_ref<const std::string&>();
            body += "<parameter=" + it.key() + ">\n";
            if (value.front() == '"') {
                std::size_t string_pos = 0;
                body += decode_json_string(value, string_pos);
            } else {
                body += value;
            }
            body += "\n</parameter>\n";
        }
    };
    try {
        if (consume('[')) {
            if (!consume(']')) {
                do { append_object(); } while (consume(','));
                if (!consume(']')) { throw JsonWalkError{}; }
            }
        } else {
            append_object();
        }
        skip_json_ws(args, pos);
        if (pos != args.size()) { throw JsonWalkError{}; }
    } catch (const JsonWalkError&) {
        throw std::invalid_argument(
            "tool call arguments must be a JSON object or array of objects");
    }
    return body + "</function>\n";
}

std::vector<std::size_t> qwen4_message_order(const std::vector<ChatMessage>& messages) {
    std::vector<std::size_t> order;
    order.reserve(messages.size());
    std::unordered_map<std::string_view, std::size_t> calls;
    for (std::size_t i = 0; i < messages.size();) {
        const auto& message = messages[i];
        if (message.role == ChatRole::Assistant) {
            calls.clear();
            for (std::size_t j = 0; j < message.tool_calls.size(); ++j) {
                const auto& id = message.tool_calls[j].id;
                if (!id.empty()) { calls.try_emplace(id, j); }
            }
        }
        if (message.role != ChatRole::Tool) {
            order.push_back(i++);
            continue;
        }
        // An unresolved ID leaves the whole run in input order.
        const auto begin = order.size();
        bool resolved    = true;
        do {
            resolved = resolved && calls.contains(messages[i].tool_call_id);
            order.push_back(i++);
        } while (i < messages.size() && messages[i].role == ChatRole::Tool);
        if (resolved) {
            std::stable_sort(order.begin() + static_cast<std::ptrdiff_t>(begin), order.end(),
                             [&](std::size_t a, std::size_t b) {
                                 return calls.at(messages[a].tool_call_id) <
                                        calls.at(messages[b].tool_call_id);
                             });
        }
    }
    return order;
}

void append_qwen4_messages(RenderBuffer& out, const std::vector<ChatMessage>& messages,
                           bool preserve, RenderedChat& result, bool track_system_prompt,
                           bool completed_prompt) {
    std::size_t drop_before = 0;
    if (!preserve) {
        for (std::size_t i = 0; i < messages.size(); ++i) {
            if (messages[i].role == ChatRole::User) { drop_before = i; }
        }
    }
    for (const auto i : qwen4_message_order(messages)) {
        const auto& message = messages[i];
        switch (message.role) {
        case ChatRole::System:
        case ChatRole::Developer:
            validate_instruction_message(message);
            out.markup("<|im_start|>system\n");
            append_qwen4_content(out, message, false);
            out.markup("<|im_end|>\n");
            if (track_system_prompt) { result.system_prompt_end = out.size(); }
            continue;
        case ChatRole::User:
            out.markup("<|im_start|>user\n");
            append_qwen4_content(out, message, false);
            break;
        case ChatRole::Tool:
            out.markup("<|im_start|>tool\n");
            append_qwen4_content(out, message, false);
            // Split the closer's newline from the role header even with an empty result.
            out.segment("\n");
            break;
        case ChatRole::Assistant:
            out.markup("<|im_start|>assistant\n");
            if (completed_prompt && i + 1 == messages.size()) {
                result.final_assistant_byte_begin = out.size();
            }
            out.markup("<think>");
            if (!preserve) {
                result.turn_closure_offsets.push_back(out.size());
                if (!result.rewrite_checkpoint && i >= drop_before) {
                    result.rewrite_checkpoint = RewriteCheckpointByteSpec{
                        .kind = RewriteCheckpointKind::TurnClosure, .offset = out.size()};
                }
            }
            if (i >= drop_before) { out.segment(qwen4_strip(message.reasoning_content)); }
            out.markup("</think>");
            append_qwen4_content(out, message, true);
            for (const auto& call : message.tool_calls) {
                out.markup("<tool_call>\n");
                out.segment(qwen4_tool_call_body(call));
                out.markup("</tool_call>");
            }
            break;
        default:
            throw std::invalid_argument("unsupported chat role value");
        }
        out.markup("<|im_end|>\n");
        track_system_prompt = false;
    }
}

RenderedChat render_qwen4(const std::vector<ChatMessage>& messages,
                          const ChatRenderOptions& options) {
    if (options.add_vision_id) { throw std::invalid_argument("Qwen4 does not number media items"); }
    const auto effort = qwen4_effort(options);
    RenderBuffer out;
    out.markup("<|im_start|>system\n");
    out.segment("Reasoning effort is set to " + std::string(effort) + ".");
    if (!options.tool_jsons.empty()) {
        out.markup(
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n");
        for (const auto& tool : options.tool_jsons) {
            out.segment(qwen4_tool_schema(tool));
            out.markup("\n");
        }
        out.markup("</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                   "<tool_call>\n");
        out.segment("<function={function-name}>\n<parameter={parameter-name}>\n"
                    "{parameter-value}\n</parameter>\n</function>\n");
        out.markup("</tool_call>");
    }
    out.markup("<|im_end|>\n");
    RenderedChat result;
    if (options.mark_system_prompt) { result.system_prompt_end = out.size(); }
    const bool preserve = options.preserve_thinking.value_or(true);
    append_qwen4_messages(out, messages, preserve, result, options.mark_system_prompt,
                          !options.add_generation_prompt);
    if (options.add_generation_prompt) {
        out.markup("<|im_start|>assistant\n<think>");
        const auto opener = out.size();
        if (effort == "off") { out.markup("</think>"); }
        if (preserve) {
            result.rewrite_checkpoint = RewriteCheckpointByteSpec{
                .kind = RewriteCheckpointKind::ResponseReplay, .offset = out.size()};
        } else {
            result.turn_closure_offsets.push_back(opener);
            if (!result.rewrite_checkpoint) {
                result.rewrite_checkpoint =
                    RewriteCheckpointByteSpec{.kind   = RewriteCheckpointKind::TurnClosure,
                                              .offset = opener,
                                              .generation_opener = true};
            }
        }
    }
    auto fragment        = std::move(out).take();
    result.text          = std::move(fragment.text);
    result.literal_spans = std::move(fragment.literal_spans);
    return result;
}

} // namespace

bool ChatMessage::has_media() const noexcept {
    for (const ChatPart& part : parts) {
        if (part.kind != ChatPartKind::Text) { return true; }
    }
    return false;
}

RenderedFragment ChatMessage::rendered_content(bool add_vision_id, int* image_count,
                                               int* video_count) const {
    int local_images = 0;
    int local_videos = 0;
    int& images      = image_count == nullptr ? local_images : *image_count;
    int& videos      = video_count == nullptr ? local_videos : *video_count;
    RenderBuffer out;
    for (const ChatPart& part : parts) {
        switch (part.kind) {
        case ChatPartKind::Text:
            out.literal(part.text);
            break;
        case ChatPartKind::Image:
            ++images;
            if (add_vision_id) { out.markup("Picture " + std::to_string(images) + ": "); }
            out.markup("<|vision_start|><|image_pad|><|vision_end|>");
            break;
        case ChatPartKind::Video:
            ++videos;
            if (add_vision_id) { out.markup("Video " + std::to_string(videos) + ": "); }
            out.markup("<|vision_start|><|video_pad|><|vision_end|>");
            break;
        }
    }
    return std::move(out).take();
}

CompiledChatTemplate CompiledChatTemplate::resolve(std::string_view source) {
    const Sha256Digest digest = sha256(source);
    if (digest == kThinkingToggleTemplateDigest) {
        return CompiledChatTemplate(ChatTemplateSemantics::ThinkingToggle);
    }
    if (digest == kReasoningEffortTemplateDigest) {
        return CompiledChatTemplate(ChatTemplateSemantics::ReasoningEffort);
    }
    if (digest == kQwen4TemplateDigest) {
        return CompiledChatTemplate(ChatTemplateSemantics::Qwen4);
    }
    throw std::invalid_argument("unsupported frontend/chat_template.jinja (sha256 " +
                                sha256_hex(digest) + ")");
}

PromptCapabilities CompiledChatTemplate::capabilities() const noexcept {
    PromptCapabilities result;
    result.enable_thinking = true;
    if (semantics_ == ChatTemplateSemantics::ReasoningEffort) {
        result.reasoning_effort.low            = true;
        result.reasoning_effort.medium         = true;
        result.reasoning_effort.xhigh          = true;
        result.reasoning_effort.default_effort = RenderedReasoningEffort::XHigh;
    }
    if (semantics_ == ChatTemplateSemantics::Qwen4) {
        // Default high is internal; it has no public enum value.
        result.reasoning_effort.low            = true;
        result.reasoning_effort.xhigh          = true;
        result.reasoning_effort.default_effort = RenderedReasoningEffort::High;
        result.reasoning_effort.renders_off    = true;
    }
    return result;
}

GenerationFraming CompiledChatTemplate::generation_framing() const noexcept {
    if (semantics_ == ChatTemplateSemantics::Qwen4) {
        return {"<|im_start|>assistant\n<think>", "<|im_start|>assistant\n<think></think>",
                "</think><|im_end|>\n", "<|im_end|>\n"};
    }
    return {kRecoveryThinkingPrologue, kRecoveryNonThinkingPrologue, kRecoveryTurnClose,
            kRecoveryContentTurnClose};
}

RenderedChat CompiledChatTemplate::render(const std::vector<ChatMessage>& messages,
                                          const ChatRenderOptions& options) const {
    if (messages.empty()) { throw std::invalid_argument("chat messages must not be empty"); }
    if (semantics_ == ChatTemplateSemantics::Qwen4) { return render_qwen4(messages, options); }

    const bool effort_template = semantics_ == ChatTemplateSemantics::ReasoningEffort;
    std::optional<std::size_t> final_assistant_byte_begin;
    const std::string_view reasoning_instructions =
        resolve_reasoning_instructions(semantics_, options);

    std::size_t message_begin = 0;
    RenderedFragment leading_instruction;
    if (is_instruction_role(messages[0].role)) {
        validate_instruction_message(messages[0]);
        leading_instruction = trim_ascii_whitespace(messages[0].rendered_content());
        message_begin       = 1;
    }

    RenderBuffer rendered;
    const bool has_tools = !options.tool_jsons.empty();
    if (has_tools) {
        render_tools_system_block(rendered, options.tool_jsons, leading_instruction,
                                  reasoning_instructions);
    } else if (message_begin == 1) {
        if (!effort_template || !leading_instruction.text.empty() ||
            !reasoning_instructions.empty()) {
            rendered.markup("<|im_start|>system\n");
            if (!reasoning_instructions.empty()) {
                rendered.markup(reasoning_instructions);
                if (!leading_instruction.text.empty()) { rendered.markup("\n\n"); }
            }
            rendered.append(leading_instruction);
            rendered.markup("<|im_end|>\n");
        }
    } else if (!reasoning_instructions.empty()) {
        rendered.markup("<|im_start|>system\n");
        rendered.markup(reasoning_instructions);
        rendered.markup("<|im_end|>\n");
    }

    auto system_prompt_end       = options.mark_system_prompt && rendered.size() != 0
                                       ? std::optional<std::size_t>(rendered.size())
                                       : std::nullopt;
    const long last_query_index  = last_real_user_query(messages);
    const bool preserve_thinking = options.preserve_thinking.value_or(effort_template);
    std::optional<RewriteCheckpointByteSpec> rewrite_checkpoint;
    std::vector<std::size_t> turn_closure_offsets;
    std::optional<bool> latest_assistant_has_reasoning;

    int image_count = 0;
    int video_count = 0;
    append_rendered_messages(
        rendered, messages, message_begin, options, effort_template, preserve_thinking,
        last_query_index, image_count, video_count, &rewrite_checkpoint,
        preserve_thinking ? nullptr : &turn_closure_offsets, &final_assistant_byte_begin,
        &latest_assistant_has_reasoning, options.mark_system_prompt ? &system_prompt_end : nullptr);

    if (options.add_generation_prompt) {
        rendered.markup("<|im_start|>assistant\n");
        const std::size_t generation_opener = rendered.size();
        if (!preserve_thinking) { turn_closure_offsets.push_back(generation_opener); }
        if (!preserve_thinking && !rewrite_checkpoint) {
            rewrite_checkpoint =
                RewriteCheckpointByteSpec{.kind              = RewriteCheckpointKind::TurnClosure,
                                          .offset            = rendered.size(),
                                          .generation_opener = true};
        }
        if (options.enable_thinking) {
            rendered.markup("<think>\n");
        } else {
            rendered.markup("<think>\n\n</think>\n\n");
        }
        if (preserve_thinking) {
            // Response replay normally retains the deterministic generation prologue: that is
            // the prompt frontier, so capturing it does not split off a tiny final prefill unit.
            // When the latest assistant turn carries no reasoning, the client drops it, so this
            // response will re-render with empty reasoning: the effort template omits the
            // wrapper and the toggle template's `<think>\n\n` tokenizes differently, so both
            // diverge at most one token past the opener. Its checkpoint sits at the opener (one
            // extra short prefill unit). A first turn keeps the prompt frontier, which exact
            // replays and recovery retries resume from.
            // The complete rendered prefix is tokenized independently below.
            const bool replay_at_opener = options.enable_thinking &&
                                          latest_assistant_has_reasoning.has_value() &&
                                          !*latest_assistant_has_reasoning;
            rewrite_checkpoint          = RewriteCheckpointByteSpec{
                .kind   = RewriteCheckpointKind::ResponseReplay,
                .offset = replay_at_opener ? generation_opener : rendered.size()};
        }
    }
    RenderedFragment fragment = std::move(rendered).take();
    return RenderedChat{.text                       = std::move(fragment.text),
                        .literal_spans              = std::move(fragment.literal_spans),
                        .rewrite_checkpoint         = rewrite_checkpoint,
                        .final_assistant_byte_begin = final_assistant_byte_begin,
                        .turn_closure_offsets       = std::move(turn_closure_offsets),
                        .system_prompt_end          = system_prompt_end};
}

RenderedFragment CompiledChatTemplate::render_fragment(const std::vector<ChatMessage>& messages,
                                                       const ChatRenderOptions& options) const {
    if (messages.empty()) { return {}; }
    if (semantics_ == ChatTemplateSemantics::Qwen4) {
        RenderBuffer rendered;
        RenderedChat unused;
        append_qwen4_messages(rendered, messages, true, unused, false, false);
        return std::move(rendered).take();
    }
    const bool effort_template   = semantics_ == ChatTemplateSemantics::ReasoningEffort;
    const bool preserve_thinking = options.preserve_thinking.value_or(effort_template);
    RenderBuffer rendered;
    int image_count = 0;
    int video_count = 0;
    // A fragment is appended after the closed conversation, so each assistant
    // sits past the last user query. last_query_index -1 is that suffix.
    append_rendered_messages(rendered, messages, 0, options, effort_template, preserve_thinking, -1,
                             image_count, video_count, nullptr, nullptr, nullptr);
    return std::move(rendered).take();
}

} // namespace ninfer::targets::qwen3::frontend_internal
