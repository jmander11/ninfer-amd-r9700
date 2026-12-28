#pragma once

#include "ninfer/types.h"
#include "targets/qwen3/impl/frontend/tokenizer.h"

#include <nlohmann/json.hpp>
#include <xgrammar/xgrammar.h>

#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::qwen3 {

struct TokenGrammarData {
    struct Definition {
        std::string name;
        nlohmann::ordered_json parameters;
        std::optional<xgrammar::CompiledGrammar> arguments_validator;
    };

    // Tool grammars have declarations; response grammars have no tool-publication metadata.
    std::vector<Definition> definitions;
    xgrammar::CompiledGrammar compiled;
    ConstraintStats constraint;
    bool starts_in_reasoning = false;
    // A max_tokens/max_chars rule (user EBNF only) can rewrite parser state that Rollback does
    // not restore; such grammars keep forked previews and draft-mask nodes.
    bool budget_rules = false;
    bool qwen4        = false;
    [[nodiscard]] std::optional<ToolCall> decode_call(std::string_view text) const;
};

namespace frontend_internal {

// The OutputSession owns this state. One matcher holds the committed parse; previews and
// draft-mask walks advance it and roll back, so per-round work is independent of the
// committed length. Forking copies the whole Earley history, so only grammars with budget
// rules (TokenGrammarData::budget_rules) fork per preview and per draft node.
class TokenGrammarState {
public:
    static constexpr std::size_t mask_words = (248077 + 31) / 32;
    explicit TokenGrammarState(std::shared_ptr<const TokenGrammarData> grammar,
                               std::vector<TokenId> ignored_model_stops = {});
    void preview(std::span<const TokenId> tokens,
                 std::span<const std::uint8_t> ignored_framing  = {},
                 std::span<const std::uint8_t> reasoning_closes = {});
    void commit_preview() noexcept;
    void discard_preview() noexcept;
    [[nodiscard]] ConstraintStats constraint_stats() const noexcept;
    void record_upload(std::size_t bytes) const noexcept;

    // Node zero is the committed root; its token/parent are ignored. Each other
    // node consumes its draft token from an earlier parent. Output is node-major,
    // including the final bonus column. Unreachable nodes have an unrestricted
    // mask, not an empty sampling domain: their parent forbids their acceptance.
    // The tree is walked depth-first on the committed matcher, which is restored on return;
    // callers must not preview, commit or fill concurrently on the same state.
    void fill_masks(std::span<const TokenId> tokens, std::span<const std::int32_t> parents,
                    std::span<std::uint32_t> words, TokenId replay_close = -1,
                    std::span<const std::uint8_t> replay_close_allowed    = {},
                    std::span<const std::uint8_t> reasoning_close_allowed = {});

private:
    // Commit replays `tokens` on committed_, or moves in `replacement`: the matcher a reasoning
    // close restarted, or the validated fork of a budget-rule grammar.
    struct Preview {
        std::vector<TokenId> tokens;
        std::optional<xgrammar::GrammarMatcher> replacement;
    };

    // An ignored model stop is validated and leaves the matcher unchanged.
    bool advance(xgrammar::GrammarMatcher& matcher, TokenId token, int& history) const;
    std::shared_ptr<const TokenGrammarData> grammar_;
    std::vector<TokenId> ignored_model_stops_;
    xgrammar::GrammarMatcher committed_;
    std::optional<Preview> preview_;
    bool committed_complete_   = false;
    bool committed_terminated_ = false;
    mutable ConstraintStats work_;
};

// Compilers belong to the resident frontend. Request grammars are immutable;
// mutable matching/publication state belongs to the request's OutputSession.
class TokenGrammarCompiler {
public:
    explicit TokenGrammarCompiler(std::shared_ptr<const Tokenizer> tokenizer, bool qwen4 = false);
    [[nodiscard]] std::shared_ptr<const TokenGrammarData>
    compile(std::span<const std::string> tools, bool starts_in_reasoning,
            bool require_tool_call                            = false,
            const std::optional<OutputConstraint>& constraint = std::nullopt);

private:
    std::shared_ptr<const Tokenizer> tokenizer_;
    bool qwen4_;
    std::mutex mutex_;
    std::optional<xgrammar::GrammarCompiler> compiler_;
    // Qwen4 tools and structured answers use distinct decoded vocabularies.
    std::optional<xgrammar::GrammarCompiler> native_tool_compiler_;
    // Completed-call validation consumes UTF-8 bytes and needs no vocabulary token masks.
    std::optional<xgrammar::GrammarCompiler> arguments_compiler_;
};

} // namespace frontend_internal
} // namespace ninfer::targets::qwen3
