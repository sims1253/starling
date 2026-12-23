//! SentencePiece detokenizer with byte-fallback (`<0xXX>`) UTF-8 sanitization
//! and alignment BPE vocabulary for Cohere Transcribe 2.

use crate::loader::WeightSource;
use crate::{EngineError, Result};
use std::collections::HashMap;
use std::path::Path;

const META_SPACE: &[u8; 3] = b"\xE2\x96\x81"; // U+2581 '▁'

/// Parses SentencePiece byte-fallback token `"<0xXX>"`.
fn parse_byte_token(p: &str) -> Option<u8> {
    let b = p.as_bytes();
    if b.len() != 6 || b[0] != b'<' || b[1] != b'0' || b[2] != b'x' || b[5] != b'>' {
        return None;
    }
    let hex = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'A'..=b'F' => Some(c - b'A' + 10),
            b'a'..=b'f' => Some(c - b'a' + 10),
            _ => None,
        }
    };
    Some((hex(b[3])? << 4) | hex(b[4])?)
}

/// Validates raw byte-fallback run as UTF-8, dropping embedded NUL bytes and
/// replacing malformed sequences with U+FFFD (`\u{FFFD}`), matching `tokenizer.cpp`.
fn sanitize_utf8_bytes(raw: &[u8]) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut i = 0;
    let n = raw.len();
    while i < n {
        let b0 = raw[i];
        if b0 == 0x00 {
            i += 1;
            continue;
        }
        if b0 < 0x80 {
            out.push(b0 as char);
            i += 1;
        } else if (0xC2..=0xDF).contains(&b0) && i + 1 < n {
            let b1 = raw[i + 1];
            if (b1 & 0xC0) == 0x80 {
                if let Ok(s) = std::str::from_utf8(&raw[i..i + 2]) {
                    out.push_str(s);
                } else {
                    out.push('\u{FFFD}');
                }
                i += 2;
            } else {
                out.push('\u{FFFD}');
                i += 1;
            }
        } else if (0xE0..=0xEF).contains(&b0) && i + 2 < n {
            let b1 = raw[i + 1];
            let b2 = raw[i + 2];
            let ok = (b1 & 0xC0) == 0x80
                && (b2 & 0xC0) == 0x80
                && !(b0 == 0xE0 && b1 < 0xA0)
                && !(b0 == 0xED && b1 >= 0xA0);
            if ok && let Ok(s) = std::str::from_utf8(&raw[i..i + 3]) {
                out.push_str(s);
                i += 3;
            } else {
                out.push('\u{FFFD}');
                i += 1;
            }
        } else if (0xF0..=0xF4).contains(&b0) && i + 3 < n {
            let b1 = raw[i + 1];
            let b2 = raw[i + 2];
            let b3 = raw[i + 3];
            let ok = (b1 & 0xC0) == 0x80
                && (b2 & 0xC0) == 0x80
                && (b3 & 0xC0) == 0x80
                && !(b0 == 0xF0 && b1 < 0x90)
                && !(b0 == 0xF4 && b1 >= 0x90);
            if ok && let Ok(s) = std::str::from_utf8(&raw[i..i + 4]) {
                out.push_str(s);
                i += 4;
            } else {
                out.push('\u{FFFD}');
                i += 1;
            }
        } else {
            out.push('\u{FFFD}');
            i += 1;
        }
    }
    out
}

/// Builds an alignment CTC vocab ID -> decoder token ID lookup table for
/// zero-cost CTC self-speculative drafting (`-1` when unmapped).
fn build_align_to_decoder(
    pieces: &[String],
    token_types: &[i32],
    align_pieces: &[String],
) -> Vec<i32> {
    let mut align_to_decoder = vec![-1i32; align_pieces.len()];
    if align_pieces.is_empty() {
        return align_to_decoder;
    }
    let mut dec_exact: HashMap<&str, i32> = HashMap::with_capacity(pieces.len());
    for (i, p) in pieces.iter().enumerate() {
        if i < token_types.len() && token_types[i] == 3 {
            continue; // skip control tokens
        }
        dec_exact.entry(p.as_str()).or_insert(i as i32);
    }
    let meta_space = std::str::from_utf8(META_SPACE).expect("U+2581 is valid UTF-8");
    for (i, ap) in align_pieces.iter().enumerate() {
        if ap.is_empty() {
            continue;
        }
        if let Some(&dec_id) = dec_exact.get(ap.as_str()) {
            align_to_decoder[i] = dec_id;
            continue;
        }
        // Alignment pieces sometimes omit the leading SentencePiece '▁'.
        if !ap.starts_with(meta_space) {
            let mut prefixed = String::with_capacity(meta_space.len() + ap.len());
            prefixed.push_str(meta_space);
            prefixed.push_str(ap);
            if let Some(&dec_id) = dec_exact.get(prefixed.as_str()) {
                align_to_decoder[i] = dec_id;
            }
        }
    }
    align_to_decoder
}

/// Loaded Cohere2 detokenizer and optional forced-alignment BPE vocabulary.
#[derive(Debug, Clone, Default)]
pub struct Cohere2Tokenizer {
    pub pieces: Vec<String>,
    pub token_types: Vec<i32>,
    pub align_vocab: HashMap<String, i32>,
    pub align_merge_rank: HashMap<String, i32>,
    pub align_blank_id: u32,
    /// Direct map from alignment CTC vocab ID -> decoder vocab ID (`-1` if none).
    pub align_to_decoder: Vec<i32>,
}

impl Cohere2Tokenizer {
    /// Loads tokenizer tables from GGUF metadata keys.
    pub fn from_gguf(src: &dyn WeightSource, vocab_size: usize) -> Result<Self> {
        let pieces = src.meta_str_array("tokenizer.ggml.tokens").ok_or_else(|| {
            EngineError::Format("COHERE2 GGUF missing tokenizer.ggml.tokens".into())
        })?;
        if pieces.len() < vocab_size {
            return Err(EngineError::Format(format!(
                "tokenizer.ggml.tokens has {} entries, expected >= {vocab_size}",
                pieces.len()
            )));
        }
        let token_types: Vec<i32> = src
            .meta_i64_array("tokenizer.ggml.token_type")
            .map(|v| v.into_iter().map(|x| x as i32).collect())
            .unwrap_or_default();

        let align_pieces = src
            .meta_str_array("cohere2.align.tokens")
            .unwrap_or_default();
        let vocab_limit = vocab_size.min(pieces.len());
        let align_to_decoder =
            build_align_to_decoder(&pieces[..vocab_limit], &token_types, &align_pieces);
        let mut align_vocab = HashMap::with_capacity(align_pieces.len());
        for (i, sym) in align_pieces.into_iter().enumerate() {
            align_vocab.insert(sym, i as i32);
        }
        let mut align_merge_rank = HashMap::new();
        if let Some(merges) = src.meta_str_array("cohere2.align.merges") {
            align_merge_rank.reserve(merges.len());
            for (i, m) in merges.into_iter().enumerate() {
                align_merge_rank.insert(m, i as i32);
            }
        }
        let align_blank_id = src.meta_u32("cohere2.align.blank_id").unwrap_or(0);
        Ok(Self {
            pieces,
            token_types,
            align_vocab,
            align_merge_rank,
            align_blank_id,
            align_to_decoder,
        })
    }

    /// Loads tokenizer tables directly from HuggingFace `tokenizer.json` and optional
    /// `alignment_tokenizer/tokenizer.json`.
    pub fn from_hf_json(
        tokenizer_json: &Path,
        align_tokenizer_json: Option<&Path>,
        vocab_size: usize,
    ) -> Result<Self> {
        let val: serde_json::Value = serde_json::from_slice(&std::fs::read(tokenizer_json)?)?;
        let mut pieces = vec![String::new(); vocab_size];
        let mut token_types = vec![0i32; vocab_size];
        if let Some(vocab) = val.pointer("/model/vocab").and_then(|v| v.as_object()) {
            for (sym, idv) in vocab {
                if let Some(id) = idv.as_u64()
                    && (id as usize) < vocab_size
                {
                    pieces[id as usize] = sym.clone();
                }
            }
        }
        if let Some(added) = val.get("added_tokens").and_then(|v| v.as_array()) {
            for item in added {
                if let (Some(id), Some(content)) = (
                    item.get("id").and_then(|v| v.as_u64()),
                    item.get("content").and_then(|v| v.as_str()),
                ) && (id as usize) < vocab_size
                {
                    pieces[id as usize] = content.to_owned();
                    if item
                        .get("special")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false)
                    {
                        token_types[id as usize] = 3; // CONTROL
                    }
                }
            }
        }

        let mut align_vocab = HashMap::new();
        let mut align_merge_rank = HashMap::new();
        let mut align_blank_id = 0u32;
        if let Some(ap) = align_tokenizer_json
            && ap.exists()
        {
            let av: serde_json::Value = serde_json::from_slice(&std::fs::read(ap)?)?;
            if let Some(vocab) = av.pointer("/model/vocab").and_then(|v| v.as_object()) {
                for (sym, idv) in vocab {
                    if let Some(id) = idv.as_u64() {
                        align_vocab.insert(sym.clone(), id as i32);
                        if sym == "▁" {
                            align_blank_id = id as u32;
                        }
                    }
                }
            }
            if let Some(added) = av.get("added_tokens").and_then(|v| v.as_array()) {
                for item in added {
                    if let (Some(id), Some(content)) = (
                        item.get("id").and_then(|v| v.as_u64()),
                        item.get("content").and_then(|v| v.as_str()),
                    ) {
                        align_vocab.insert(content.to_owned(), id as i32);
                    }
                }
            }
            if let Some(merges) = av.pointer("/model/merges").and_then(|v| v.as_array()) {
                for (rank, m) in merges.iter().enumerate() {
                    let key = if let Some(s) = m.as_str() {
                        Some(s.to_owned())
                    } else if let Some(arr) = m.as_array()
                        && arr.len() == 2
                        && let (Some(a), Some(b)) = (arr[0].as_str(), arr[1].as_str())
                    {
                        Some(format!("{a} {b}"))
                    } else {
                        None
                    };
                    if let Some(k) = key {
                        align_merge_rank.insert(k, rank as i32);
                    }
                }
            }
        }

        let mut align_pieces: Vec<String> = Vec::new();
        const MAX_ALIGN_VOCAB_ID: i32 = 1_000_000;
        if !align_vocab.is_empty()
            && let Some(max_id) = align_vocab
                .values()
                .copied()
                .filter(|&id| id >= 0 && id <= MAX_ALIGN_VOCAB_ID)
                .max()
        {
            align_pieces.resize(max_id as usize + 1, String::new());
            for (sym, &id) in &align_vocab {
                if id >= 0 && id <= MAX_ALIGN_VOCAB_ID {
                    align_pieces[id as usize] = sym.clone();
                }
            }
        }
        let vocab_limit = vocab_size.min(pieces.len());
        let align_to_decoder =
            build_align_to_decoder(&pieces[..vocab_limit], &token_types, &align_pieces);

        Ok(Self {
            pieces,
            token_types,
            align_vocab,
            align_merge_rank,
            align_blank_id,
            align_to_decoder,
        })
    }

    /// Decodes token IDs into UTF-8 text and returns per-piece `[byte_start, byte_end)` spans.
    pub fn decode_with_spans(&self, ids: &[i32]) -> (String, Vec<(usize, usize)>) {
        let mut out = String::with_capacity(ids.len() * 4);
        let mut spans = Vec::with_capacity(ids.len());
        let mut stripped_leading = false;
        let mut pending_bytes: Vec<u8> = Vec::new();

        let mut emit_piece = |mut piece: String| {
            if !stripped_leading && !piece.is_empty() {
                stripped_leading = true;
                if piece.starts_with(' ') {
                    piece.remove(0);
                }
            }
            if piece.is_empty() {
                return;
            }
            let begin = out.len();
            out.push_str(&piece);
            spans.push((begin, out.len()));
        };

        for &id in ids {
            if id < 0 || id as usize >= self.pieces.len() {
                continue;
            }
            if (id as usize) < self.token_types.len() && self.token_types[id as usize] == 3 {
                continue;
            }
            let p = &self.pieces[id as usize];
            if let Some(b) = parse_byte_token(p) {
                pending_bytes.push(b);
                continue;
            }
            if !pending_bytes.is_empty() {
                emit_piece(sanitize_utf8_bytes(&pending_bytes));
                pending_bytes.clear();
            }
            let pb = p.as_bytes();
            let mut decoded = String::with_capacity(p.len());
            let mut i = 0;
            while i < pb.len() {
                if i + 3 <= pb.len() && &pb[i..i + 3] == META_SPACE {
                    decoded.push(' ');
                    i += 3;
                } else {
                    let ch = p[i..].chars().next().unwrap();
                    decoded.push(ch);
                    i += ch.len_utf8();
                }
            }
            emit_piece(decoded);
        }

        if !pending_bytes.is_empty() {
            emit_piece(sanitize_utf8_bytes(&pending_bytes));
        }

        (out, spans)
    }

    /// SentencePiece BPE encoder (merge-by-lowest-token-ID) for lossless speculative drafting.
    ///
    /// Converts `text` into decoder token IDs (`' '` -> `'▁'` with a leading `'▁'`
    /// matching [`Self::decode_with_spans`], applying lowest-ID BPE merges per word
    /// piece and falling back to `<0xXX>` byte tokens). Because speculative verification
    /// checks every token against greedy target logits, any rare subword difference
    /// only affects draft acceptance rate — never output accuracy.
    pub fn encode_for_draft(&self, text: &str) -> Vec<i32> {
        let trimmed = text.trim();
        if trimmed.is_empty() || self.pieces.is_empty() {
            return Vec::new();
        }
        let mut piece_to_id: HashMap<&str, i32> = HashMap::with_capacity(self.pieces.len());
        let mut byte_tokens = [-1i32; 256];
        let mut max_piece_bytes = 0usize;
        for (id, p) in self.pieces.iter().enumerate() {
            if p.is_empty() || (id < self.token_types.len() && self.token_types[id] == 3) {
                continue;
            }
            if let Some(b) = parse_byte_token(p) {
                if byte_tokens[b as usize] < 0 {
                    byte_tokens[b as usize] = id as i32;
                }
                continue;
            }
            piece_to_id.entry(p.as_str()).or_insert(id as i32);
            max_piece_bytes = max_piece_bytes.max(p.len());
        }
        if max_piece_bytes == 0 {
            return Vec::new();
        }

        let mut ids = Vec::with_capacity(trimmed.len() / 3 + 4);
        let mut syms: Vec<String> = Vec::with_capacity(32);
        let mut merged_buf = String::with_capacity(64);

        // Split on ASCII spaces so each word chunk starts with `'▁'` (O(word_len^2) BPE).
        for word in trimmed.split(' ') {
            if word.is_empty() {
                // Consecutive spaces: emit standalone `'▁'` or space byte fallback.
                if let Some(&id) = piece_to_id.get("\u{2581}") {
                    ids.push(id);
                } else if byte_tokens[b' ' as usize] >= 0 {
                    ids.push(byte_tokens[b' ' as usize]);
                }
                continue;
            }
            syms.clear();
            syms.push("\u{2581}".to_owned());
            for ch in word.chars() {
                let mut s = String::with_capacity(ch.len_utf8());
                s.push(ch);
                syms.push(s);
            }
            // Repeatedly merge the adjacent pair whose concatenation has the lowest token ID
            // (matching SentencePiece BPE merge rank order in Cohere2 vocabularies).
            loop {
                let mut best_rank = i32::MAX;
                let mut best_idx = usize::MAX;
                for i in 0..syms.len().saturating_sub(1) {
                    if syms[i].len() + syms[i + 1].len() > max_piece_bytes {
                        continue;
                    }
                    merged_buf.clear();
                    merged_buf.push_str(&syms[i]);
                    merged_buf.push_str(&syms[i + 1]);
                    if let Some(&tid) = piece_to_id.get(merged_buf.as_str())
                        && tid < best_rank
                    {
                        best_rank = tid;
                        best_idx = i;
                    }
                }
                if best_idx == usize::MAX {
                    break;
                }
                let right = syms.remove(best_idx + 1);
                syms[best_idx].push_str(&right);
            }
            // Emit final BPE pieces; if any symbol is missing from `piece_to_id` (e.g. a
            // synthetic vocab without intermediate single-char merges), apply greedy
            // longest-match over the unmapped span before `<0xXX>` byte fallback.
            let mut si = 0usize;
            while si < syms.len() {
                if let Some(&tid) = piece_to_id.get(syms[si].as_str()) {
                    ids.push(tid);
                    si += 1;
                    continue;
                }
                let mut span = String::new();
                while si < syms.len() && !piece_to_id.contains_key(syms[si].as_str()) {
                    span.push_str(&syms[si]);
                    si += 1;
                }
                let mut pos = 0usize;
                let slen = span.len();
                while pos < slen {
                    let mut end = (pos + max_piece_bytes).min(slen);
                    let mut matched = false;
                    while end > pos {
                        if span.is_char_boundary(end)
                            && let Some(&tid) = piece_to_id.get(&span[pos..end])
                        {
                            ids.push(tid);
                            pos = end;
                            matched = true;
                            break;
                        }
                        end -= 1;
                    }
                    if !matched {
                        let ch = span[pos..].chars().next().unwrap();
                        if ch == '\u{2581}' {
                            if byte_tokens[b' ' as usize] >= 0 {
                                ids.push(byte_tokens[b' ' as usize]);
                            }
                        } else {
                            let mut buf = [0u8; 4];
                            for &b in ch.encode_utf8(&mut buf).as_bytes() {
                                if byte_tokens[b as usize] >= 0 {
                                    ids.push(byte_tokens[b as usize]);
                                }
                            }
                        }
                        pos += ch.len_utf8();
                    }
                }
            }
        }
        ids
    }
}
