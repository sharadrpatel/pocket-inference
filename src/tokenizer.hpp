#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pocket {

class Reader;

// Byte-level BPE, as used by GPT-2 and SmolLM2.
class Tokenizer {
public:
    void load(Reader& in, uint32_t vocab_size);

    // Text can never produce control tokens such as <|im_start|>, so a user cannot forge
    // a system message by typing one. The chat template inserts those by id.
    std::vector<int> encode(std::string_view text) const;
    std::string decode(int token) const { return special_[token] ? "" : pieces_[token]; }

private:
    using Ranges = std::vector<std::pair<uint32_t, uint32_t>>;
    enum Class : uint8_t { Other, Letter, Number, Space };
    struct Char {
        uint32_t code;
        uint32_t begin; // byte offset in the text
        Class cls;
    };
    struct Merge {
        uint32_t rank;
        int result;
    };

    std::vector<Char> split_chars(std::string_view text) const;
    void encode_piece(std::string_view piece, std::vector<int>& out) const;

    std::vector<std::string> pieces_;
    std::vector<bool> special_;
    int byte_token_[256];
    std::unordered_map<uint64_t, Merge> merges_;
    Ranges letters_, numbers_, spaces_;
};

} // namespace pocket
