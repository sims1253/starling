// alignment.cpp — Forced CTC Viterbi alignment + DP word boundary refinement.
#include "alignment.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace starling::ggml::cohere2 {

namespace {

// Decode one UTF-8 codepoint starting at s[pos], advancing pos.
uint32_t next_utf8(const std::string& s, size_t& pos) {
    unsigned char c = (unsigned char)s[pos];
    if (c < 0x80) { ++pos; return c; }
    if ((c & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        uint32_t cp = ((uint32_t)(c & 0x1F) << 6) | ((unsigned char)s[pos + 1] & 0x3F);
        pos += 2;
        return cp;
    }
    if ((c & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        uint32_t cp = ((uint32_t)(c & 0x0F) << 12) |
                      (((unsigned char)s[pos + 1] & 0x3F) << 6) |
                      ((unsigned char)s[pos + 2] & 0x3F);
        pos += 3;
        return cp;
    }
    if ((c & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        uint32_t cp = ((uint32_t)(c & 0x07) << 18) |
                      (((unsigned char)s[pos + 1] & 0x3F) << 12) |
                      (((unsigned char)s[pos + 2] & 0x3F) << 6) |
                      ((unsigned char)s[pos + 3] & 0x3F);
        pos += 4;
        return cp;
    }
    ++pos;
    return c;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

// Append Unicode case-folded (plus common NFKC fullwidth) form of `cp` to `out`.
// Covers multi-character folds like German ß/ẞ -> "ss", Greek final sigma ς -> σ,
// fullwidth ASCII letters/digits, and all 14 Cohere Transcribe 2 languages.
void append_casefold_nfkc(std::vector<uint32_t>& out, uint32_t cp) {
    // Fullwidth ASCII (NFKC): ０-９, Ａ-Ｚ, ａ-ｚ, fullwidth punct
    if (cp >= 0xFF01 && cp <= 0xFF5E) cp = cp - 0xFF01 + 0x21;
    // Multi-char Unicode casefolds
    if (cp == 0x00DF || cp == 0x1E9E) {  // ß, ẞ -> ss
        out.push_back('s');
        out.push_back('s');
        return;
    }
    if (cp == 0x0130) {  // İ -> i + U+0307 combining dot above (Unicode full casefold)
        out.push_back('i');
        out.push_back(0x0307);
        return;
    }
    if (cp == 0x03C2) {  // ς (final sigma) -> σ
        out.push_back(0x03C3);
        return;
    }
    if (cp >= 'A' && cp <= 'Z') { out.push_back(cp + 32); return; }
    // Latin-1 Supplement: À-Ö, Ø-Þ
    if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00DE)) {
        out.push_back(cp + 32);
        return;
    }
    // Latin Extended-A
    if (cp >= 0x0100 && cp <= 0x0136 && (cp % 2 == 0)) { out.push_back(cp + 1); return; }
    if (cp >= 0x0139 && cp <= 0x0147 && (cp % 2 == 1)) { out.push_back(cp + 1); return; }
    if (cp >= 0x014A && cp <= 0x0176 && (cp % 2 == 0)) { out.push_back(cp + 1); return; }
    if (cp >= 0x0179 && cp <= 0x017D && (cp % 2 == 1)) { out.push_back(cp + 1); return; }
    if (cp == 0x0178) { out.push_back(0x00FF); return; }
    // Greek uppercase
    if (cp >= 0x0391 && cp <= 0x03AB && cp != 0x03A2) { out.push_back(cp + 32); return; }
    if (cp == 0x0386) { out.push_back(0x03AC); return; }
    if (cp >= 0x0388 && cp <= 0x038A) { out.push_back(cp + 37); return; }
    if (cp == 0x038C) { out.push_back(0x03CC); return; }
    if (cp == 0x038E) { out.push_back(0x03CD); return; }
    if (cp == 0x038F) { out.push_back(0x03CE); return; }
    // Latin Extended Additional (Vietnamese etc.)
    if (cp >= 0x1E00 && cp <= 0x1EFE && (cp % 2 == 0)) { out.push_back(cp + 1); return; }
    out.push_back(cp);
}

bool is_digit_cp(uint32_t cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 0x0660 && cp <= 0x0669);
}

bool is_punct_or_symbol_or_ctrl(uint32_t cp) {
    if (cp <= 0x20 || cp == 0x7F) return true;
    if (cp < 0x80) {
        return !((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') ||
                 (cp >= '0' && cp <= '9'));
    }
    // Common Unicode punctuation/symbol blocks (excluding Lm/Lo/Nl characters
    // like 々 U+3005, 〆 U+3006, 〇 U+3007, 〻 U+303B, ー U+30FC).
    if ((cp >= 0x00A0 && cp <= 0x00BF) || cp == 0x00D7 || cp == 0x00F7) return true;
    if (cp >= 0x2000 && cp <= 0x206F) return true;  // General punctuation (‘’“”—–…)
    if (cp >= 0x2190 && cp <= 0x27BF) return true;  // Arrows, math, symbols
    if (cp >= 0x3000 && cp <= 0x303F &&
        cp != 0x3005 && cp != 0x3006 && cp != 0x3007 &&
        !(cp >= 0x3021 && cp <= 0x3029) && cp != 0x3031 && cp != 0x3032 &&
        cp != 0x3033 && cp != 0x3034 && cp != 0x3035 &&
        !(cp >= 0x3038 && cp <= 0x303C)) return true;  // CJK punctuation (。、「」)
    if (cp == 0x30A0 || cp == 0x30FB) return true;  // Katakana double hyphen / middle dot (・)
    if (cp >= 0xFE30 && cp <= 0xFE6F) return true;  // CJK compatibility punct
    if (cp >= 0xFF01 && cp <= 0xFF0F) return true;  // Fullwidth punct
    if (cp >= 0xFF1A && cp <= 0xFF20) return true;
    if (cp >= 0xFF3B && cp <= 0xFF40) return true;
    if (cp >= 0xFF5B && cp <= 0xFF65) return true;
    if (cp == 0x060C || cp == 0x061B || cp == 0x061F || cp == 0x066A) return true;
    return false;
}

bool is_cjk_or_kana_cp(uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) ||
           (cp >= 0x3400 && cp <= 0x4DBF) ||
           (cp >= 0x20000 && cp <= 0x2A6DF) ||
           (cp >= 0x2A700 && cp <= 0x2B73F) ||
           (cp >= 0x2B740 && cp <= 0x2B81F) ||
           (cp >= 0x2B820 && cp <= 0x2CEAF) ||
           (cp >= 0xF900 && cp <= 0xFAFF) ||
           (cp >= 0x2F800 && cp <= 0x2FA1F) ||
           (cp >= 0x3040 && cp <= 0x30FF) ||
           (cp >= 0x31F0 && cp <= 0x31FF) ||
           (cp >= 0xFF66 && cp <= 0xFF9F);
}

bool is_chinese_or_japanese_script(const std::string& text) {
    size_t letters = 0, cjk = 0;
    for (size_t pos = 0; pos < text.size();) {
        uint32_t cp = next_utf8(text, pos);
        if (is_punct_or_symbol_or_ctrl(cp) || is_digit_cp(cp)) continue;
        ++letters;
        if (is_cjk_or_kana_cp(cp)) ++cjk;
    }
    return letters > 0 && 2 * cjk > letters;
}

// Mirror alignment_tokenizer normalizer + casefold:
//   - Case-fold letters
//   - Drop punctuation, symbols, control characters (including apostrophes)
//   - Keep '.' (or Arabic U+066B mapped to '.') only when between two digits
std::string normalize_word_for_align(const std::string& w) {
    std::vector<uint32_t> cps;
    cps.reserve(w.size());
    for (size_t pos = 0; pos < w.size();) {
        append_casefold_nfkc(cps, next_utf8(w, pos));
    }
    std::string out;
    out.reserve(w.size());
    for (size_t i = 0; i < cps.size(); ++i) {
        uint32_t cp = cps[i];
        if ((cp == '.' || cp == 0x066B) && i > 0 && i + 1 < cps.size() &&
            is_digit_cp(cps[i - 1]) && is_digit_cp(cps[i + 1])) {
            out.push_back('.');
            continue;
        }
        if (is_punct_or_symbol_or_ctrl(cp)) continue;
        append_utf8(out, cp);
    }
    return out;
}

// BPE encode `norm_word` using `tok.align_vocab` and `tok.align_merge_rank`,
// prepending '▁' and filtering out `blank_id` (mirroring alignment_tokenizer).
std::vector<int32_t> tokenize_align_word(
    const std::string& norm_word,
    const Tokenizer& tok,
    int32_t blank_id) {
    std::vector<int32_t> ids;
    if (norm_word.empty()) return ids;

    // Split "▁" + norm_word into UTF-8 character symbols
    std::vector<std::string> syms;
    syms.push_back("\xE2\x96\x81");
    for (size_t pos = 0; pos < norm_word.size();) {
        size_t start = pos;
        next_utf8(norm_word, pos);
        syms.push_back(norm_word.substr(start, pos - start));
    }

    // Iteratively merge the lowest-rank adjacent pair present in align_merge_rank
    if (!tok.align_merge_rank.empty()) {
        while (syms.size() >= 2) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_idx = syms.size();
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                auto it = tok.align_merge_rank.find(syms[i] + " " + syms[i + 1]);
                if (it != tok.align_merge_rank.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx >= syms.size()) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + (ptrdiff_t)best_idx + 1);
        }
    }

    // Map each merged symbol to vocab ID (with <0xXX> byte fallback), dropping blank_id
    for (const auto& sym : syms) {
        auto it = tok.align_vocab.find(sym);
        if (it != tok.align_vocab.end()) {
            if (it->second != blank_id) ids.push_back(it->second);
        } else {
            for (unsigned char b : sym) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "<0x%02X>", (unsigned)b);
                auto bit = tok.align_vocab.find(buf);
                if (bit != tok.align_vocab.end() && bit->second != blank_id) {
                    ids.push_back(bit->second);
                }
            }
        }
    }
    return ids;
}

// CTC Viterbi forced alignment over T frames (optionally repeated by `frame_scale`
// = 2 for fast speech when T < L). Scores raw logits directly because any per-frame
// log-softmax normalizer cancels across all candidate paths.
// Returns per-label (start_frame, end_frame_exclusive) in original encoder-frame units.
std::vector<std::pair<float, float>> ctc_forced_align(
    const float* logits, int T, int V, int blank_id,
    const std::vector<int32_t>& targets, int frame_scale) {
    const int L = (int)targets.size();
    const int T_eff = T * frame_scale;
    if (T <= 0 || L <= 0 || T_eff < L) return {};

    const int S = 2 * L + 1;
    std::vector<int32_t> states(S, blank_id);
    for (int i = 0; i < L; ++i) states[2 * i + 1] = targets[(size_t)i];

    auto score = [&](int t_eff, int s) -> float {
        int t = t_eff / frame_scale;
        return logits[(size_t)t * V + states[s]];
    };

    const float kNegInf = -1e30f;
    std::vector<float> prev(S, kNegInf), curr(S, kNegInf);
    std::vector<uint8_t> bp((size_t)T_eff * S, 0);

    prev[0] = score(0, 0);
    if (S > 1) prev[1] = score(0, 1);

    for (int t = 1; t < T_eff; ++t) {
        std::fill(curr.begin(), curr.end(), kNegInf);
        for (int s = 0; s < S; ++s) {
            float best = prev[s];
            uint8_t from = 0;
            if (s > 0 && prev[s - 1] > best) {
                best = prev[s - 1];
                from = 1;
            }
            if (s > 1 && states[s] != blank_id && states[s] != states[s - 2] &&
                prev[s - 2] > best) {
                best = prev[s - 2];
                from = 2;
            }
            if (best > kNegInf * 0.5f) {
                curr[s] = best + score(t, s);
                bp[(size_t)t * S + s] = from;
            }
        }
        prev.swap(curr);
    }

    int s = (S > 1 && prev[S - 1] < prev[S - 2]) ? (S - 2) : (S - 1);
    if (prev[s] < kNegInf * 0.5f) return {};

    std::vector<int> path(T_eff);
    for (int t = T_eff - 1; t >= 0; --t) {
        path[t] = s;
        if (t > 0) s -= bp[(size_t)t * S + s];
    }

    std::vector<std::pair<float, float>> spans(L, {-1.0f, -1.0f});
    const float inv_scale = 1.0f / (float)frame_scale;
    for (int t = 0; t < T_eff; ++t) {
        if (path[t] % 2 == 1) {
            int idx = path[t] / 2;
            if (spans[idx].first < 0.0f) spans[idx].first = (float)t * inv_scale;
            spans[idx].second = (float)(t + 1) * inv_scale;
        }
    }
    return spans;
}

// Mirror CohereAsrV2Processor._place_word_boundaries DP exactly.
std::vector<std::pair<int, int>> place_word_boundaries(
    const std::vector<float>& start_scores,
    const std::vector<float>& end_scores,
    const std::vector<std::pair<float, float>>& anchors,
    int window, float penalty, int min_duration) {
    if (anchors.empty()) return {};
    const int N = (int)start_scores.size();
    const int B = 2 * (int)anchors.size();
    const double kUnreach = -1e18;

    int prev_start = 0;
    std::vector<double> prev_vals, prev_best;
    std::vector<int> prev_best_idx;
    std::vector<std::pair<int, std::vector<int>>> back(B);

    for (int b = 0; b < B; ++b) {
        float anchor = (b % 2 == 0) ? anchors[b / 2].first : anchors[b / 2].second;
        int low = std::max(0, (int)std::floor(anchor - (float)window));
        int high = std::min(N - 1, (int)std::ceil(anchor + (float)window));
        if (low > high) return {};
        const int len = high - low + 1;
        const auto& sc_src = (b % 2 == 0) ? start_scores : end_scores;

        std::vector<double> vals(len, kUnreach);
        double mx_val = kUnreach;
        if (b == 0) {
            for (int i = 0; i < len; ++i) {
                int pos = low + i;
                vals[i] = (double)sc_src[pos] - (double)penalty * std::abs((double)pos - (double)anchor);
                mx_val = std::max(mx_val, vals[i]);
            }
        } else {
            const int gap = (b % 2 == 1) ? min_duration : 0;
            const int prev_len = (int)prev_vals.size();
            back[b].first = prev_start;
            back[b].second.assign(len, 0);
            for (int i = 0; i < len; ++i) {
                int pos = low + i;
                int latest = std::min(pos - gap, prev_start + prev_len - 1) - prev_start;
                if (latest >= 0 && prev_best[latest] > kUnreach * 0.5) {
                    double sc = (double)sc_src[pos] - (double)penalty * std::abs((double)pos - (double)anchor);
                    vals[i] = sc + prev_best[latest];
                    back[b].second[i] = prev_best_idx[latest];
                    mx_val = std::max(mx_val, vals[i]);
                }
            }
        }
        if (mx_val < kUnreach * 0.5) return {};

        prev_start = low;
        prev_vals = std::move(vals);
        prev_best.resize(len);
        prev_best_idx.resize(len);
        prev_best[0] = prev_vals[0];
        prev_best_idx[0] = 0;
        for (int i = 1; i < len; ++i) {
            if (prev_vals[i] >= prev_best[i - 1]) {
                prev_best[i] = prev_vals[i];
                prev_best_idx[i] = i;
            } else {
                prev_best[i] = prev_best[i - 1];
                prev_best_idx[i] = prev_best_idx[i - 1];
            }
        }
    }

    int best_i = 0;
    for (int i = 1; i < (int)prev_vals.size(); ++i) {
        if (prev_vals[i] > prev_vals[best_i]) best_i = i;
    }
    std::vector<int> path(B);
    int pos = prev_start + best_i;
    int win_start = prev_start;
    path[B - 1] = pos;
    for (int b = B - 1; b > 0; --b) {
        int idx = back[b].second[pos - win_start];
        pos = back[b].first + idx;
        win_start = back[b].first;
        path[b - 1] = pos;
    }

    std::vector<std::pair<int, int>> out(anchors.size());
    for (size_t w = 0; w < anchors.size(); ++w) {
        out[w] = {path[2 * w], path[2 * w + 1]};
    }
    return out;
}

float log_sigmoid(float x) {
    if (x >= 0.0f) return -std::log1p(std::exp(-x));
    return x - std::log1p(std::exp(x));
}

}  // namespace

bool align_chunk_words(const Cohere2Model& model, const Tokenizer& tok,
                       const EncoderOutput& enc, const std::string& text,
                       const std::vector<std::pair<int32_t, int32_t>>& piece_spans,
                       const std::string& language,
                       int32_t text_offset, float chunk_offset_s,
                       float chunk_duration_s,
                       std::vector<starling_ggml_word>& out_words) {
    if (text.empty()) return true;
    if (enc.word_timestamp_logits.empty() || enc.valid_frames <= 0) return false;

    struct RawWord {
        int32_t begin;
        int32_t end;
        std::string str;
        std::vector<int32_t> ctc_ids;
        int label_start = 0;
        int label_count = 0;
    };
    std::vector<RawWord> words;

    // 1. Split into tokenizer pieces for Chinese/Japanese, else whitespace-separated words
    const bool cjk_mode =
        (language == "ja" || language == "zh" ||
         (language.empty() && is_chinese_or_japanese_script(text)));

    if (cjk_mode && !piece_spans.empty()) {
        for (const auto& [b, e] : piece_spans) {
            if (b < 0 || e <= b || (size_t)e > text.size()) continue;
            // Trim surrounding ASCII whitespace inside a piece span
            int32_t tb = b, te = e;
            while (tb < te && std::isspace((unsigned char)text[(size_t)tb])) ++tb;
            while (te > tb && std::isspace((unsigned char)text[(size_t)(te - 1)])) --te;
            if (tb >= te) continue;
            words.push_back({text_offset + tb, text_offset + te,
                             text.substr((size_t)tb, (size_t)(te - tb)), {}, 0, 0});
        }
    } else {
        for (size_t i = 0; i < text.size();) {
            if (std::isspace((unsigned char)text[i])) { ++i; continue; }
            size_t b = i;
            while (i < text.size() && !std::isspace((unsigned char)text[i])) ++i;
            words.push_back({text_offset + (int32_t)b, text_offset + (int32_t)i,
                             text.substr(b, i - b), {}, 0, 0});
        }
    }
    if (words.empty()) return true;

    const auto& fe = model.config.frontend;
    const auto& ec = model.config.encoder;
    const auto& ac = model.config.align;
    const int32_t blank_id = (int32_t)ac.blank_id;

    std::vector<int32_t> flat_targets;
    for (auto& w : words) {
        w.ctc_ids = tokenize_align_word(normalize_word_for_align(w.str), tok, blank_id);
        w.label_start = (int)flat_targets.size();
        w.label_count = (int)w.ctc_ids.size();
        flat_targets.insert(flat_targets.end(), w.ctc_ids.begin(), w.ctc_ids.end());
    }
    if (flat_targets.empty()) return true;

    // 2. CTC forced alignment (retry with 2x frame split on fast speech)
    std::vector<std::pair<float, float>> label_spans = ctc_forced_align(
        enc.word_timestamp_logits.data(), enc.valid_frames, enc.align_vocab,
        blank_id, flat_targets, /*frame_scale=*/1);
    if (label_spans.empty()) {
        label_spans = ctc_forced_align(
            enc.word_timestamp_logits.data(), enc.valid_frames, enc.align_vocab,
            blank_id, flat_targets, /*frame_scale=*/2);
    }
    if (label_spans.empty()) return false;

    // 3. Collect per-word anchors in mel-frame units
    std::vector<size_t> timed_word_indices;
    std::vector<std::pair<float, float>> anchors;
    const float sub_f = (float)ec.subsampling_factor;
    for (size_t wi = 0; wi < words.size(); ++wi) {
        const auto& w = words[wi];
        if (w.label_count <= 0) continue;
        float f0 = label_spans[w.label_start].first;
        float f1 = label_spans[w.label_start + w.label_count - 1].second;
        if (f0 >= 0.0f && f1 > f0) {
            timed_word_indices.push_back(wi);
            anchors.push_back({f0 * sub_f, f1 * sub_f});
        }
    }
    if (timed_word_indices.empty()) return false;

    // 4. Optional boundary refinement using word_boundary_logits (10 ms mel frames)
    std::vector<std::pair<int, int>> refined;
    if (!enc.word_boundary_logits.empty() && enc.mel_frames > 0) {
        const int Tm = enc.mel_frames;
        std::vector<float> start_sc(Tm), end_sc(Tm);
        for (int t = 0; t < Tm; ++t) {
            start_sc[t] = log_sigmoid(enc.word_boundary_logits[(size_t)t * 2 + 0]);
            end_sc[t] = log_sigmoid(enc.word_boundary_logits[(size_t)t * 2 + 1]);
        }
        refined = place_word_boundaries(
            start_sc, end_sc, anchors,
            (int)ac.boundary_window_frames,
            ac.boundary_penalty,
            (int)ac.boundary_min_duration_frames);
    }

    // 5. Emit starling_ggml_word entries
    const float mel_frame_s = (float)fe.hop_length / (float)fe.sample_rate;
    if (refined.size() == timed_word_indices.size()) {
        for (size_t k = 0; k < timed_word_indices.size(); ++k) {
            const auto& w = words[timed_word_indices[k]];
            float s0 = std::min(chunk_duration_s, refined[k].first * mel_frame_s);
            float s1 = std::min(chunk_duration_s, refined[k].second * mel_frame_s);
            out_words.push_back({w.begin, w.end, chunk_offset_s + s0, chunk_offset_s + std::max(s0, s1)});
        }
    } else {
        for (size_t k = 0; k < timed_word_indices.size(); ++k) {
            const auto& w = words[timed_word_indices[k]];
            float s0 = std::min(chunk_duration_s, anchors[k].first * mel_frame_s);
            float s1 = std::min(chunk_duration_s, anchors[k].second * mel_frame_s);
            out_words.push_back({w.begin, w.end, chunk_offset_s + s0, chunk_offset_s + std::max(s0, s1)});
        }
    }
    return true;
}

}  // namespace starling::ggml::cohere2
