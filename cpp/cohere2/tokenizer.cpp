// tokenizer.cpp — SentencePiece-style detokenizer + alignment BPE vocab loader
// for Cohere Transcribe 2.
#include "tokenizer.hpp"

#include <cstdlib>

namespace starling::ggml::cohere2 {

namespace {

static constexpr unsigned char kMetaSpace[3] = {0xE2, 0x96, 0x81};  // U+2581 '▁'
static constexpr const char* kReplacementChar = "\xEF\xBF\xBD";     // U+FFFD

// Parse SentencePiece byte-fallback token "<0xXX>".
bool parse_byte_token(const std::string& p, unsigned char& out) {
    if (p.size() != 6 || p[0] != '<' || p[1] != '0' || p[2] != 'x' || p[5] != '>')
        return false;
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        return -1;
    };
    int hi = hex(p[3]), lo = hex(p[4]);
    if (hi < 0 || lo < 0) return false;
    out = (unsigned char)((hi << 4) | lo);
    return true;
}

// Validate a byte-fallback run as UTF-8, replacing malformed sequences with
// U+FFFD and dropping embedded NUL (0x00) bytes so C strings are never
// truncated before subsequent spans.
std::string sanitize_utf8_bytes(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    const size_t n = raw.size();
    for (size_t i = 0; i < n;) {
        unsigned char b0 = (unsigned char)raw[i];
        if (b0 == 0x00) {
            ++i;
            continue;
        }
        if (b0 < 0x80) {
            out.push_back((char)b0);
            ++i;
        } else if (b0 >= 0xC2 && b0 <= 0xDF && i + 1 < n) {
            unsigned char b1 = (unsigned char)raw[i + 1];
            if ((b1 & 0xC0) == 0x80) {
                out.push_back((char)b0);
                out.push_back((char)b1);
                i += 2;
            } else {
                out += kReplacementChar;
                ++i;
            }
        } else if (b0 >= 0xE0 && b0 <= 0xEF && i + 2 < n) {
            unsigned char b1 = (unsigned char)raw[i + 1];
            unsigned char b2 = (unsigned char)raw[i + 2];
            bool ok = ((b1 & 0xC0) == 0x80) && ((b2 & 0xC0) == 0x80) &&
                      !(b0 == 0xE0 && b1 < 0xA0) &&  // overlong
                      !(b0 == 0xED && b1 >= 0xA0);   // UTF-16 surrogate
            if (ok) {
                out.push_back((char)b0);
                out.push_back((char)b1);
                out.push_back((char)b2);
                i += 3;
            } else {
                out += kReplacementChar;
                ++i;
            }
        } else if (b0 >= 0xF0 && b0 <= 0xF4 && i + 3 < n) {
            unsigned char b1 = (unsigned char)raw[i + 1];
            unsigned char b2 = (unsigned char)raw[i + 2];
            unsigned char b3 = (unsigned char)raw[i + 3];
            bool ok = ((b1 & 0xC0) == 0x80) && ((b2 & 0xC0) == 0x80) &&
                      ((b3 & 0xC0) == 0x80) &&
                      !(b0 == 0xF0 && b1 < 0x90) &&  // overlong
                      !(b0 == 0xF4 && b1 >= 0x90);   // > U+10FFFF
            if (ok) {
                out.push_back((char)b0);
                out.push_back((char)b1);
                out.push_back((char)b2);
                out.push_back((char)b3);
                i += 4;
            } else {
                out += kReplacementChar;
                ++i;
            }
        } else {
            out += kReplacementChar;
            ++i;
        }
    }
    return out;
}

}  // namespace

bool Tokenizer::load(const ModelLoader& ml, const Config& cfg, std::string& err) {
    if (!ml.kv_arr_str("tokenizer.ggml.tokens", pieces) ||
        pieces.size() < cfg.decoder.vocab_size) {
        err = "COHERE2 GGUF missing tokenizer.ggml.tokens";
        return false;
    }
    if (std::vector<int64_t> tt; ml.kv_arr_int("tokenizer.ggml.token_type", tt)) {
        token_types.clear();
        token_types.reserve(tt.size());
        for (int64_t v : tt) token_types.push_back((int32_t)v);
    }
    ml.kv_arr_str("cohere2.align.tokens", align_pieces);
    align_vocab.clear();
    align_vocab.reserve(align_pieces.size());
    for (size_t i = 0; i < align_pieces.size(); ++i) {
        align_vocab[align_pieces[i]] = (int32_t)i;
    }
    align_merge_rank.clear();
    if (std::vector<std::string> merges; ml.kv_arr_str("cohere2.align.merges", merges)) {
        align_merge_rank.reserve(merges.size());
        for (size_t i = 0; i < merges.size(); ++i) {
            align_merge_rank[merges[i]] = (int32_t)i;
        }
    }
    // Build alignment CTC ID -> decoder token ID lookup for speculative drafting.
    align_to_decoder.assign(align_pieces.size(), -1);
    if (!align_pieces.empty()) {
        std::unordered_map<std::string, int32_t> dec_exact;
        dec_exact.reserve(pieces.size());
        for (size_t i = 0; i < pieces.size(); ++i) {
            if (i < token_types.size() && token_types[i] == 3) continue;  // skip control
            dec_exact.emplace(pieces[i], (int32_t)i);
        }
        const std::string meta_space(reinterpret_cast<const char*>(kMetaSpace), 3);
        for (size_t i = 0; i < align_pieces.size(); ++i) {
            const std::string& ap = align_pieces[i];
            if (ap.empty()) continue;
            auto it = dec_exact.find(ap);
            if (it != dec_exact.end()) {
                align_to_decoder[i] = it->second;
                continue;
            }
            // Alignment pieces sometimes omit the leading SentencePiece '▁'.
            if (ap.size() < 3 || ap.compare(0, 3, meta_space) != 0) {
                auto it2 = dec_exact.find(meta_space + ap);
                if (it2 != dec_exact.end()) {
                    align_to_decoder[i] = it2->second;
                }
            }
        }
    }
    return true;
}

std::string Tokenizer::decode_with_spans(
    const std::vector<int32_t>& ids,
    std::vector<std::pair<int32_t, int32_t>>& piece_spans) const {
    piece_spans.clear();
    std::string out;
    out.reserve(ids.size() * 4);
    bool stripped_leading = false;
    std::string pending_bytes;

    auto emit_piece = [&](std::string piece) {
        if (!stripped_leading && !piece.empty()) {
            stripped_leading = true;
            if (piece[0] == ' ') piece.erase(0, 1);
        }
        if (piece.empty()) return;
        const int32_t begin = (int32_t)out.size();
        out += piece;
        const int32_t end = (int32_t)out.size();
        piece_spans.push_back({begin, end});
    };

    auto flush_bytes = [&]() {
        if (pending_bytes.empty()) return;
        emit_piece(sanitize_utf8_bytes(pending_bytes));
        pending_bytes.clear();
    };

    for (size_t k = 0; k < ids.size(); ++k) {
        const int32_t id = ids[k];
        if (id < 0 || (size_t)id >= pieces.size()) continue;
        if ((size_t)id < token_types.size() && token_types[(size_t)id] == 3) continue;

        const std::string& p = pieces[(size_t)id];
        unsigned char byte_val = 0;
        if (parse_byte_token(p, byte_val)) {
            pending_bytes.push_back((char)byte_val);
            continue;
        }

        flush_bytes();
        std::string decoded_piece;
        decoded_piece.reserve(p.size());
        for (size_t i = 0; i < p.size();) {
            if (i + 3 <= p.size() &&
                (unsigned char)p[i] == kMetaSpace[0] &&
                (unsigned char)p[i + 1] == kMetaSpace[1] &&
                (unsigned char)p[i + 2] == kMetaSpace[2]) {
                decoded_piece.push_back(' ');
                i += 3;
            } else {
                decoded_piece.push_back(p[i++]);
            }
        }
        emit_piece(std::move(decoded_piece));
    }
    flush_bytes();

    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::vector<std::pair<int32_t, int32_t>> unused;
    return decode_with_spans(ids, unused);
}

}  // namespace starling::ggml::cohere2
