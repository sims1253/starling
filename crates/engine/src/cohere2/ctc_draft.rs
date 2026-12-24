//! Zero-cost CTC self-speculative drafter for Cohere Transcribe 2.
//!
//! Port of `cpp/cohere2/ctc_draft.hpp` and `cpp/s1/copy_draft.hpp`.
//!
//! Cohere Transcribe 2 already carries a CTC word-timestamp projection head at
//! encoder layer 8 (`align.ctc`). Taking the per-frame argmax, collapsing CTC
//! repeats/blanks, mapping alignment BPE pieces to decoder token IDs, and
//! feeding the result into [`CopyDrafter`] yields a draft stream for batched
//! K-token speculative verification in [`super::decoder::Cohere2Decoder::decode_speculative`]
//! — 100% bit-exact to greedy decoding with zero extra model weights.

/// Computes NaN-safe per-frame argmax token IDs from CTC logits `[valid_frames, vocab_size]`.
///
/// Returns an empty vector if inputs are empty, overflow, or `logits` is shorter than
/// `valid_frames * vocab_size`.
pub fn ctc_argmax_ids_from_logits(
    logits: &[f32],
    valid_frames: usize,
    vocab_size: usize,
) -> Vec<i32> {
    if valid_frames == 0 || vocab_size == 0 {
        return Vec::new();
    }
    let Some(needed) = valid_frames.checked_mul(vocab_size) else {
        return Vec::new();
    };
    if logits.len() < needed {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(valid_frames);
    for t in 0..valid_frames {
        let row = &logits[t * vocab_size..(t + 1) * vocab_size];
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (v, &val) in row.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_id = v;
            }
        }
        out.push(if best_val.is_finite() {
            best_id as i32
        } else {
            -1
        });
    }
    out
}

/// Collapses per-frame CTC argmax IDs (dropping `blank_id` and consecutive duplicates)
/// and maps each alignment vocab ID to a decoder vocab ID using `align_to_decoder`
/// (entries `< 0` are skipped; [`CopyDrafter`] re-syncs across gaps via `max_skip`).
pub fn collapse_ctc_to_decoder_ids(
    ctc_argmax_ids: &[i32],
    blank_id: i32,
    align_to_decoder: &[i32],
) -> Vec<i32> {
    let mut out = Vec::with_capacity(ctc_argmax_ids.len() / 3 + 4);
    let mut prev = -1i32;
    for &aid in ctc_argmax_ids {
        if aid == prev {
            continue;
        }
        prev = aid;
        if aid == blank_id || aid < 0 {
            continue;
        }
        let Some(&dec_id) = align_to_decoder.get(aid as usize) else {
            continue;
        };
        if dec_id >= 0 {
            out.push(dec_id);
        }
    }
    out
}

/// Token-only draft proposer that copies from a source token stream and falls back
/// to recent n-gram repetition lookup when the source diverges.
///
/// The source and the verified output prefix are its only inputs; no target logits
/// or future output IDs are visible.
#[derive(Debug, Clone)]
pub struct CopyDrafter {
    source: Vec<i32>,
    last_draft: Vec<i32>,
    position: usize,
    observed: usize,
    max_k: usize,
    k: usize,
    max_skip: usize,
    misses: usize,
}

impl CopyDrafter {
    /// Creates a new [`CopyDrafter`] bounded by `max_k` (clamped to `1..=16`).
    pub fn new(source: Vec<i32>, max_k: usize, max_skip: usize) -> Self {
        Self::with_initial_k(source, 2, max_k, max_skip)
    }

    /// Creates a [`CopyDrafter`] with an explicit starting speculation depth `initial_k`.
    pub fn with_initial_k(
        source: Vec<i32>,
        initial_k: usize,
        max_k: usize,
        max_skip: usize,
    ) -> Self {
        let max_k = max_k.clamp(1, 16);
        let k = initial_k.clamp(1, max_k);
        Self {
            source,
            last_draft: Vec::new(),
            position: 0,
            observed: 0,
            max_k,
            k,
            max_skip,
            misses: 0,
        }
    }

    /// Creates a [`CopyDrafter`] tuned for high-overlap live-preview / sliding-window
    /// re-transcriptions: starts at `k = 12.min(max_k)` and allows wide initial window
    /// alignment (`max_skip = 128`) so sliding preview windows lock onto the matching
    /// phrase immediately.
    pub fn with_overlap_defaults(source: Vec<i32>, max_k: usize) -> Self {
        let max_k = max_k.clamp(1, 15);
        Self::with_initial_k(source, 12.min(max_k), max_k, 128)
    }

    /// Proposes up to `cap` draft tokens following the verified `prefix`.
    pub fn propose(&mut self, prefix: &[i32], cap: usize) -> Vec<i32> {
        if prefix.len() < self.observed {
            self.position = 0;
            self.observed = 0;
            self.misses = 0;
            self.k = 2.min(self.max_k);
            self.last_draft.clear();
            return Vec::new();
        }
        if cap < 1 {
            return Vec::new();
        }
        if !self.last_draft.is_empty() && prefix.len() > self.observed {
            let emitted = prefix.len() - self.observed;
            let mut accepted = 0usize;
            while accepted < emitted
                && accepted < self.last_draft.len()
                && prefix[self.observed + accepted] == self.last_draft[accepted]
            {
                accepted += 1;
            }
            if accepted == self.last_draft.len() {
                let next_k = if self.max_k >= 8 {
                    (self.k * 2).max(self.k + 2)
                } else {
                    self.k + 1
                };
                self.k = self.max_k.min(next_k);
            } else {
                self.k = 1.max(self.k / 2);
            }
        }
        for &tok in &prefix[self.observed..] {
            self.observe(tok);
        }
        self.observed = prefix.len();

        let count = cap.min(self.k);
        if self.misses >= 3 || self.position >= self.source.len() {
            self.last_draft = Self::lookup(prefix, count);
        } else {
            self.last_draft.clear();
        }
        if self.last_draft.is_empty() && self.misses < 3 {
            let end = self.source.len().min(self.position.saturating_add(count));
            if self.position < end {
                self.last_draft = self.source[self.position..end].to_vec();
            }
        }
        self.last_draft.clone()
    }

    fn observe(&mut self, emitted: i32) {
        let end = self.source.len().min(
            self.position
                .saturating_add(self.max_skip)
                .saturating_add(1),
        );
        for i in self.position..end {
            if self.source[i] == emitted {
                self.position = i + 1;
                self.misses = 0;
                return;
            }
        }
        self.misses += 1;
    }

    fn lookup(prefix: &[i32], k: usize) -> Vec<i32> {
        if prefix.len() < 2 || k == 0 {
            return Vec::new();
        }
        for n in (1..=4.min(prefix.len() - 1)).rev() {
            let earliest = prefix.len().saturating_sub(512);
            let mut i = prefix.len() - n;
            while i > earliest {
                i -= 1;
                if prefix[i..i + n] == prefix[prefix.len() - n..] {
                    let end = prefix.len().min(i + n + k);
                    return prefix[i + n..end].to_vec();
                }
            }
        }
        Vec::new()
    }
    pub fn with_ctc_defaults(draft_source: Vec<i32>) -> Self {
        Self::new(draft_source, 6, 16)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collapse_drops_blanks_repeats_and_unmapped_ids() {
        let align_to_dec = [-1, 10, 20, -1, 30];
        let frames = [0, 0, 1, 1, 0, 2, 2, 2, 3, 4, 4, 0, 1];
        let collapsed = collapse_ctc_to_decoder_ids(&frames, 0, &align_to_dec);
        assert_eq!(collapsed, vec![10, 20, 30, 10]);
    }

    #[test]
    fn ctc_argmax_handles_nan_and_bounds() {
        let logits = [0.1, 0.9, 0.2, f32::NAN, 0.5, 0.3];
        assert_eq!(ctc_argmax_ids_from_logits(&logits, 2, 3), vec![1, 1]);
        assert_eq!(
            ctc_argmax_ids_from_logits(&[f32::NAN, f32::NAN], 1, 2),
            vec![-1]
        );
        assert!(ctc_argmax_ids_from_logits(&logits, 3, 3).is_empty());
        assert!(ctc_argmax_ids_from_logits(&logits, 0, 3).is_empty());
    }

    #[test]
    fn copy_drafter_resets_on_shrunk_prefix_and_uses_ngram_fallback() {
        let mut d = CopyDrafter::new(vec![1, 2, 3, 4], 4, 1);
        assert_eq!(d.propose(&[1], 3), vec![2, 3]);
        assert_eq!(d.propose(&[1, 2, 3], 3), vec![4]);
        // Shrunk prefix resets internal state.
        assert!(d.propose(&[1], 3).is_empty());
        // Diverging tokens trigger misses >= 3, then n-gram lookup matches repeated prefix.
        let _ = d.propose(&[90, 91, 92, 93], 2);
        assert_eq!(d.propose(&[90, 91, 92, 93, 90, 91], 2), vec![92, 93]);
    }
}
