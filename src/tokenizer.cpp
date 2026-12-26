#include "tokenizer.hpp"
#include "reader.hpp"

#include <algorithm>

namespace pocket {
namespace {

uint64_t pair_key(uint32_t a, uint32_t b) { return uint64_t(a) << 32 | b; }

bool contains(const std::vector<std::pair<uint32_t, uint32_t>>& ranges, uint32_t c) {
    auto it = std::upper_bound(ranges.begin(), ranges.end(), c, [](uint32_t v, const auto& r) { return v < r.first; });
    return it != ranges.begin() && c <= std::prev(it)->second;
}

} // namespace

void Tokenizer::load(Reader& in, uint32_t vocab_size) {
    std::fill(std::begin(byte_token_), std::end(byte_token_), -1);
    pieces_.resize(vocab_size);
    special_.resize(vocab_size);
    for (uint32_t i = 0; i < vocab_size; ++i) {
        special_[i] = in.get<uint8_t>();
        const uint16_t len = in.get<uint16_t>();
        pieces_[i].assign(in.take(len), len);
        if (len == 1 && !special_[i]) byte_token_[static_cast<uint8_t>(pieces_[i][0])] = static_cast<int>(i);
    }
    const uint32_t num_merges = in.get<uint32_t>();
    for (uint32_t rank = 0; rank < num_merges; ++rank) {
        const uint32_t a = in.get<uint32_t>(), b = in.get<uint32_t>(), result = in.get<uint32_t>();
        if (result >= vocab_size) throw std::runtime_error("model file has a bad merge table");
        merges_.try_emplace(pair_key(a, b), Merge{rank, static_cast<int>(result)});
    }
    for (Ranges* r : {&letters_, &numbers_, &spaces_}) {
        const uint32_t n = in.get<uint32_t>();
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t lo = in.get<uint32_t>(), hi = in.get<uint32_t>();
            r->emplace_back(lo, hi);
        }
    }
}

std::vector<Tokenizer::Char> Tokenizer::split_chars(std::string_view text) const {
    std::vector<Char> out;
    for (size_t i = 0; i < text.size();) {
        const uint8_t lead = text[i];
        size_t len = lead < 0x80 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
        uint32_t code = len == 1 ? lead : lead & (0xFF >> (len + 1));
        len = std::min(len, text.size() - i);
        for (size_t k = 1; k < len; ++k) code = code << 6 | (text[i + k] & 0x3F);
        const Class cls = contains(letters_, code)   ? Letter
                          : contains(numbers_, code) ? Number
                          : contains(spaces_, code)  ? Space
                                                     : Other;
        out.push_back({code, static_cast<uint32_t>(i), cls});
        i += len;
    }
    return out;
}

// Splits text the way the model's training tokenizer did, then runs BPE on each piece.
// This is a hand-written equivalent of: first isolate every digit, then apply GPT-2's
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
std::vector<int> Tokenizer::encode(std::string_view text) const {
    const std::vector<Char> ch = split_chars(text);
    std::vector<int> out;
    auto offset = [&](size_t i) { return i < ch.size() ? ch[i].begin : text.size(); };
    auto emit = [&](size_t a, size_t b) { encode_piece(text.substr(offset(a), offset(b) - offset(a)), out); };

    for (size_t start = 0; start < ch.size();) {
        if (ch[start].cls == Number) {
            emit(start, start + 1);
            ++start;
            continue;
        }
        size_t stop = start; // the segment [start, stop) contains no digits
        while (stop < ch.size() && ch[stop].cls != Number) ++stop;

        for (size_t i = start; i < stop;) {
            size_t end = i;
            if (ch[i].code == '\'') {
                const std::string_view rest = text.substr(offset(i) + 1, offset(stop) - offset(i) - 1);
                for (std::string_view suffix : {"s", "t", "re", "ve", "m", "ll", "d"})
                    if (rest.substr(0, suffix.size()) == suffix) {
                        end = i + 1 + suffix.size();
                        break;
                    }
            }
            if (end == i) {
                const size_t body = i + (ch[i].code == ' ' && i + 1 < stop && ch[i + 1].cls != Space);
                if (ch[body].cls != Space) {
                    end = body;
                    while (end < stop && ch[end].cls == ch[body].cls) ++end;
                } else {
                    while (end < stop && ch[end].cls == Space) ++end;
                    // Leave the last space to attach to the following word.
                    if (end < stop && end - i > 1) --end;
                }
            }
            emit(i, end);
            i = end;
        }
        start = stop;
    }
    return out;
}

// Start with single bytes and repeatedly apply the best-ranked merge.
void Tokenizer::encode_piece(std::string_view piece, std::vector<int>& out) const {
    std::vector<int> t;
    for (char c : piece)
        if (const int id = byte_token_[static_cast<uint8_t>(c)]; id >= 0) t.push_back(id);
    while (t.size() > 1) {
        const Merge* best = nullptr;
        size_t at = 0;
        for (size_t i = 0; i + 1 < t.size(); ++i) {
            auto it = merges_.find(pair_key(t[i], t[i + 1]));
            if (it != merges_.end() && (!best || it->second.rank < best->rank)) best = &it->second, at = i;
        }
        if (!best) break;
        t[at] = best->result;
        t.erase(t.begin() + static_cast<long>(at) + 1);
    }
    out.insert(out.end(), t.begin(), t.end());
}

} // namespace pocket
