//! Forced CTC Viterbi alignment and DP word-boundary refinement for Cohere Transcribe 2.
//! Mirrors `cpp/cohere2/alignment.cpp`.

use crate::cohere2::tokenizer::Cohere2Tokenizer;
use crate::traits::WordSpan;

/// Alignment head hyperparameters.
#[derive(Debug, Clone)]
pub struct AlignmentConfig {
    pub word_timestamp_layer: usize,
    pub vocab_size: usize,
    pub word_boundary_layer: usize,
    pub hidden_size: usize,
    pub kernel_size: usize,
    pub dilations: Vec<usize>,
    pub boundary_window_frames: usize,
    pub boundary_penalty: f32,
    pub boundary_min_duration_frames: usize,
    pub blank_id: u32,
}

impl Default for AlignmentConfig {
    fn default() -> Self {
        Self {
            word_timestamp_layer: 8,
            vocab_size: 14_965,
            word_boundary_layer: 18,
            hidden_size: 256,
            kernel_size: 5,
            dilations: vec![1, 2, 4, 8],
            boundary_window_frames: 48,
            boundary_penalty: 0.05,
            boundary_min_duration_frames: 6,
            blank_id: 0,
        }
    }
}

fn append_casefold_nfkc(out: &mut Vec<char>, mut ch: char) {
    let cp = ch as u32;
    if (0xFF01..=0xFF5E).contains(&cp)
        && let Some(mapped) = char::from_u32(cp - 0xFF01 + 0x21)
    {
        ch = mapped;
    }
    match ch {
        'ß' | 'ẞ' => {
            out.push('s');
            out.push('s');
        }
        'İ' => {
            out.push('i');
            out.push('\u{0307}');
        }
        'ς' => out.push('σ'),
        _ => {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        }
    }
}

fn is_digit_cp(cp: u32) -> bool {
    (b'0' as u32..=b'9' as u32).contains(&cp) || (0x0660..=0x0669).contains(&cp)
}

fn is_punct_or_symbol_or_ctrl(cp: u32) -> bool {
    if cp <= 0x20 || cp == 0x7F {
        return true;
    }
    if cp < 0x80 {
        return !((b'a' as u32..=b'z' as u32).contains(&cp)
            || (b'A' as u32..=b'Z' as u32).contains(&cp)
            || (b'0' as u32..=b'9' as u32).contains(&cp));
    }
    if (0x00A0..=0x00BF).contains(&cp) || cp == 0x00D7 || cp == 0x00F7 {
        return true;
    }
    if (0x2000..=0x206F).contains(&cp) || (0x2190..=0x27BF).contains(&cp) {
        return true;
    }
    if (0x3000..=0x303F).contains(&cp)
        && cp != 0x3005
        && cp != 0x3006
        && cp != 0x3007
        && !(0x3021..=0x3029).contains(&cp)
        && !(0x3031..=0x3035).contains(&cp)
        && !(0x3038..=0x303C).contains(&cp)
    {
        return true;
    }
    if cp == 0x30A0 || cp == 0x30FB {
        return true;
    }
    if (0xFE30..=0xFE6F).contains(&cp)
        || (0xFF01..=0xFF0F).contains(&cp)
        || (0xFF1A..=0xFF20).contains(&cp)
        || (0xFF3B..=0xFF40).contains(&cp)
        || (0xFF5B..=0xFF65).contains(&cp)
    {
        return true;
    }
    matches!(cp, 0x060C | 0x061B | 0x061F | 0x066A)
}

fn is_cjk_or_kana(cp: u32) -> bool {
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x20000..=0x2A6DF).contains(&cp)
        || (0x2A700..=0x2B73F).contains(&cp)
        || (0x2B740..=0x2B81F).contains(&cp)
        || (0x2B820..=0x2CEAF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x2F800..=0x2FA1F).contains(&cp)
        || (0x3040..=0x30FF).contains(&cp)
        || (0x31F0..=0x31FF).contains(&cp)
        || (0xFF66..=0xFF9F).contains(&cp)
}

fn is_cjk_script(text: &str) -> bool {
    let mut letters = 0usize;
    let mut cjk = 0usize;
    for ch in text.chars() {
        let cp = ch as u32;
        if is_punct_or_symbol_or_ctrl(cp) || is_digit_cp(cp) {
            continue;
        }
        letters += 1;
        if is_cjk_or_kana(cp) {
            cjk += 1;
        }
    }
    letters > 0 && 2 * cjk > letters
}

pub fn normalize_word_for_align(w: &str) -> String {
    let mut chars = Vec::with_capacity(w.len());
    for ch in w.chars() {
        append_casefold_nfkc(&mut chars, ch);
    }
    let mut out = String::with_capacity(w.len());
    for (i, &ch) in chars.iter().enumerate() {
        let cp = ch as u32;
        if (ch == '.' || cp == 0x066B)
            && i > 0
            && i + 1 < chars.len()
            && is_digit_cp(chars[i - 1] as u32)
            && is_digit_cp(chars[i + 1] as u32)
        {
            out.push('.');
            continue;
        }
        if is_punct_or_symbol_or_ctrl(cp) {
            continue;
        }
        out.push(ch);
    }
    out
}

fn tokenize_align_word(norm_word: &str, tok: &Cohere2Tokenizer, blank_id: i32) -> Vec<i32> {
    if norm_word.is_empty() {
        return Vec::new();
    }
    let mut syms = Vec::with_capacity(norm_word.len() + 1);
    syms.push("▁".to_owned());
    for ch in norm_word.chars() {
        syms.push(ch.to_string());
    }
    if !tok.align_merge_rank.is_empty() {
        while syms.len() >= 2 {
            let mut best_rank = i32::MAX;
            let mut best_idx = syms.len();
            for i in 0..syms.len() - 1 {
                let key = format!("{} {}", syms[i], syms[i + 1]);
                if let Some(&rank) = tok.align_merge_rank.get(&key)
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_idx = i;
                }
            }
            if best_idx >= syms.len() {
                break;
            }
            let rhs = syms.remove(best_idx + 1);
            syms[best_idx].push_str(&rhs);
        }
    }
    let mut ids = Vec::new();
    for sym in syms {
        if let Some(&id) = tok.align_vocab.get(&sym) {
            if id != blank_id {
                ids.push(id);
            }
        } else {
            for &b in sym.as_bytes() {
                let key = format!("<0x{b:02X}>");
                if let Some(&id) = tok.align_vocab.get(&key)
                    && id != blank_id
                {
                    ids.push(id);
                }
            }
        }
    }
    ids
}

/// CTC Viterbi forced alignment over `t_frames` frames (optionally repeated by
/// `frame_scale` = 2 for fast speech when `t_frames < targets.len()`).
pub fn ctc_forced_align(
    logits: &[f32],
    t_frames: usize,
    vocab: usize,
    blank_id: i32,
    targets: &[i32],
    frame_scale: usize,
) -> Vec<(f32, f32)> {
    let l = targets.len();
    if frame_scale == 0 || t_frames == 0 || vocab == 0 || l == 0 {
        return Vec::new();
    }
    let Some(t_eff) = t_frames.checked_mul(frame_scale) else {
        return Vec::new();
    };
    let Some(expected_logits) = t_frames.checked_mul(vocab) else {
        return Vec::new();
    };
    if logits.len() < expected_logits || t_eff < l {
        return Vec::new();
    }
    if blank_id < 0 || blank_id as usize >= vocab {
        return Vec::new();
    }
    if targets.iter().any(|&t| t < 0 || t as usize >= vocab) {
        return Vec::new();
    }
    let s = 2 * l + 1;
    let mut states = vec![blank_id; s];
    for i in 0..l {
        states[2 * i + 1] = targets[i];
    }

    let score = |t_e: usize, st: usize| -> f32 {
        let t = t_e / frame_scale;
        logits[t * vocab + states[st] as usize]
    };

    const NEG_INF: f32 = -1e30;
    let mut prev = vec![NEG_INF; s];
    let mut curr = vec![NEG_INF; s];
    let mut bp = vec![0u8; t_eff * s];

    prev[0] = score(0, 0);
    if s > 1 {
        prev[1] = score(0, 1);
    }

    for t in 1..t_eff {
        curr.fill(NEG_INF);
        for st in 0..s {
            let mut best = prev[st];
            let mut from = 0u8;
            if st > 0 && prev[st - 1] > best {
                best = prev[st - 1];
                from = 1;
            }
            if st > 1
                && states[st] != blank_id
                && states[st] != states[st - 2]
                && prev[st - 2] > best
            {
                best = prev[st - 2];
                from = 2;
            }
            if best > NEG_INF * 0.5 {
                curr[st] = best + score(t, st);
                bp[t * s + st] = from;
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let mut st = if s > 1 && prev[s - 1] < prev[s - 2] {
        s - 2
    } else {
        s - 1
    };
    if prev[st] < NEG_INF * 0.5 {
        return Vec::new();
    }
    let mut path = vec![0usize; t_eff];
    for t in (0..t_eff).rev() {
        path[t] = st;
        if t > 0 {
            st -= bp[t * s + st] as usize;
        }
    }

    let mut spans = vec![(-1.0f32, -1.0f32); l];
    let inv_scale = 1.0 / frame_scale as f32;
    for (t, &p) in path.iter().enumerate() {
        if p % 2 == 1 {
            let idx = p / 2;
            if spans[idx].0 < 0.0 {
                spans[idx].0 = t as f32 * inv_scale;
            }
            spans[idx].1 = (t + 1) as f32 * inv_scale;
        }
    }
    spans
}

fn place_word_boundaries(
    start_scores: &[f32],
    end_scores: &[f32],
    anchors: &[(f32, f32)],
    window: usize,
    penalty: f32,
    min_duration: usize,
) -> Vec<(usize, usize)> {
    if anchors.is_empty() {
        return Vec::new();
    }
    let n = start_scores.len();
    let b_count = 2 * anchors.len();
    const UNREACH: f64 = -1e18;

    let mut prev_start = 0isize;
    let mut prev_vals: Vec<f64> = Vec::new();
    let mut prev_best: Vec<f64> = Vec::new();
    let mut prev_best_idx: Vec<usize> = Vec::new();
    let mut back: Vec<(isize, Vec<usize>)> = vec![(0, Vec::new()); b_count];

    for b in 0..b_count {
        let anchor = if b % 2 == 0 {
            anchors[b / 2].0
        } else {
            anchors[b / 2].1
        };
        let low = (anchor - window as f32).floor().max(0.0) as isize;
        let high = (anchor + window as f32).ceil().min((n as f32) - 1.0) as isize;
        if low > high {
            return Vec::new();
        }
        let len = (high - low + 1) as usize;
        let src = if b % 2 == 0 { start_scores } else { end_scores };
        let mut vals = vec![UNREACH; len];
        let mut mx_val = UNREACH;

        if b == 0 {
            for i in 0..len {
                let pos = low + i as isize;
                vals[i] =
                    src[pos as usize] as f64 - penalty as f64 * (pos as f64 - anchor as f64).abs();
                mx_val = mx_val.max(vals[i]);
            }
        } else {
            let gap = if b % 2 == 1 { min_duration as isize } else { 0 };
            let prev_len = prev_vals.len() as isize;
            back[b].0 = prev_start;
            back[b].1.resize(len, 0);
            for i in 0..len {
                let pos = low + i as isize;
                let latest = (pos - gap).min(prev_start + prev_len - 1) - prev_start;
                if latest >= 0 && prev_best[latest as usize] > UNREACH * 0.5 {
                    let sc = src[pos as usize] as f64
                        - penalty as f64 * (pos as f64 - anchor as f64).abs();
                    vals[i] = sc + prev_best[latest as usize];
                    back[b].1[i] = prev_best_idx[latest as usize];
                    mx_val = mx_val.max(vals[i]);
                }
            }
        }
        if mx_val < UNREACH * 0.5 {
            return Vec::new();
        }
        prev_start = low;
        prev_vals = vals;
        prev_best.resize(len, 0.0);
        prev_best_idx.resize(len, 0);
        prev_best[0] = prev_vals[0];
        prev_best_idx[0] = 0;
        for i in 1..len {
            if prev_vals[i] >= prev_best[i - 1] {
                prev_best[i] = prev_vals[i];
                prev_best_idx[i] = i;
            } else {
                prev_best[i] = prev_best[i - 1];
                prev_best_idx[i] = prev_best_idx[i - 1];
            }
        }
    }

    let mut best_i = 0usize;
    for i in 1..prev_vals.len() {
        if prev_vals[i] > prev_vals[best_i] {
            best_i = i;
        }
    }
    let mut path = vec![0usize; b_count];
    let mut pos = prev_start + best_i as isize;
    let mut win_start = prev_start;
    path[b_count - 1] = pos as usize;
    for b in (1..b_count).rev() {
        let idx = back[b].1[(pos - win_start) as usize];
        pos = back[b].0 + idx as isize;
        win_start = back[b].0;
        path[b - 1] = pos as usize;
    }

    (0..anchors.len())
        .map(|w| (path[2 * w], path[2 * w + 1]))
        .collect()
}

#[inline]
fn log_sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        -(-x).exp().ln_1p()
    } else {
        x - x.exp().ln_1p()
    }
}

/// Aligns recognized chunk words to mel timestamps using CTC logits and optional
/// word-boundary refinement logits.
#[allow(clippy::too_many_arguments)]
pub fn align_chunk_words(
    cfg: &AlignmentConfig,
    subsampling_factor: usize,
    hop_length: usize,
    sample_rate: u32,
    tok: &Cohere2Tokenizer,
    ctc_logits: &[f32],
    valid_enc_frames: usize,
    boundary_logits: Option<&[f32]>,
    mel_frames: usize,
    text: &str,
    piece_spans: &[(usize, usize)],
    language: Option<&str>,
    text_offset: usize,
    chunk_offset_s: f32,
    chunk_duration_s: f32,
    out_words: &mut Vec<WordSpan>,
) -> bool {
    if text.is_empty() {
        return true;
    }
    if ctc_logits.is_empty()
        || valid_enc_frames == 0
        || cfg.vocab_size == 0
        || ctc_logits.len() < valid_enc_frames.saturating_mul(cfg.vocab_size)
    {
        return false;
    }

    struct RawWord<'a> {
        begin: usize,
        end: usize,
        s: &'a str,
        label_start: usize,
        label_count: usize,
    }
    let mut words = Vec::new();
    let cjk =
        matches!(language, Some("ja") | Some("zh")) || (language.is_none() && is_cjk_script(text));
    if cjk && !piece_spans.is_empty() {
        for &(b, e) in piece_spans {
            if e <= b || e > text.len() || !text.is_char_boundary(b) || !text.is_char_boundary(e) {
                continue;
            }
            let slice = text[b..e].trim_matches(|c: char| c.is_ascii_whitespace());
            if slice.is_empty() {
                continue;
            }
            let trim_start = b + (slice.as_ptr() as usize - text[b..e].as_ptr() as usize);
            words.push(RawWord {
                begin: text_offset + trim_start,
                end: text_offset + trim_start + slice.len(),
                s: slice,
                label_start: 0,
                label_count: 0,
            });
        }
    } else {
        let bytes = text.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i].is_ascii_whitespace() {
                i += 1;
                continue;
            }
            let b = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            words.push(RawWord {
                begin: text_offset + b,
                end: text_offset + i,
                s: &text[b..i],
                label_start: 0,
                label_count: 0,
            });
        }
    }
    if words.is_empty() {
        return true;
    }

    let blank_id = cfg.blank_id as i32;
    let mut flat_targets = Vec::new();
    for w in &mut words {
        let ids = tokenize_align_word(&normalize_word_for_align(w.s), tok, blank_id);
        w.label_start = flat_targets.len();
        w.label_count = ids.len();
        flat_targets.extend(ids);
    }
    if flat_targets.is_empty() {
        return true;
    }

    let mut label_spans = ctc_forced_align(
        ctc_logits,
        valid_enc_frames,
        cfg.vocab_size,
        blank_id,
        &flat_targets,
        1,
    );
    if label_spans.is_empty() {
        label_spans = ctc_forced_align(
            ctc_logits,
            valid_enc_frames,
            cfg.vocab_size,
            blank_id,
            &flat_targets,
            2,
        );
    }
    if label_spans.is_empty() {
        return false;
    }

    let mut timed = Vec::new();
    let mut anchors = Vec::new();
    let sub_f = subsampling_factor as f32;
    for (wi, w) in words.iter().enumerate() {
        if w.label_count == 0 {
            continue;
        }
        let f0 = label_spans[w.label_start].0;
        let f1 = label_spans[w.label_start + w.label_count - 1].1;
        if f0 >= 0.0 && f1 > f0 {
            timed.push(wi);
            anchors.push((f0 * sub_f, f1 * sub_f));
        }
    }
    if timed.is_empty() {
        return false;
    }

    let refined = if let Some(blogits) = boundary_logits
        && mel_frames > 0
        && blogits.len() >= mel_frames * 2
    {
        let start_sc: Vec<f32> = (0..mel_frames)
            .map(|t| log_sigmoid(blogits[t * 2]))
            .collect();
        let end_sc: Vec<f32> = (0..mel_frames)
            .map(|t| log_sigmoid(blogits[t * 2 + 1]))
            .collect();
        place_word_boundaries(
            &start_sc,
            &end_sc,
            &anchors,
            cfg.boundary_window_frames,
            cfg.boundary_penalty,
            cfg.boundary_min_duration_frames,
        )
    } else {
        Vec::new()
    };

    let mel_frame_s = hop_length as f32 / sample_rate as f32;
    if refined.len() == timed.len() {
        for (k, &wi) in timed.iter().enumerate() {
            let w = &words[wi];
            let s0 = (refined[k].0 as f32 * mel_frame_s).min(chunk_duration_s);
            let s1 = (refined[k].1 as f32 * mel_frame_s).min(chunk_duration_s);
            out_words.push(WordSpan {
                byte_start: w.begin,
                byte_end: w.end,
                start_s: chunk_offset_s + s0,
                end_s: chunk_offset_s + s0.max(s1),
            });
        }
    } else {
        for (k, &wi) in timed.iter().enumerate() {
            let w = &words[wi];
            let s0 = (anchors[k].0 * mel_frame_s).min(chunk_duration_s);
            let s1 = (anchors[k].1 * mel_frame_s).min(chunk_duration_s);
            out_words.push(WordSpan {
                byte_start: w.begin,
                byte_end: w.end,
                start_s: chunk_offset_s + s0,
                end_s: chunk_offset_s + s0.max(s1),
            });
        }
    }
    true
}
