//! Non-destructive transcript cleanup pipeline:
//!
//! - **Raw**: untouched engine output (always stored permanently).
//! - **Polish**: deterministic local processing via `starling-processing`
//!   (spoken commands + user dictionary replacements + whitespace cleanup).
//!
//! Requests for `CleanupTier::Enhanced` (retained on the IPC wire enum for
//! schema stability) fall back cleanly to **Polish** (or **Raw** on empty input).

use starling_processing::contract::Snippet;
use starling_processing::transforms;

use crate::protocol::{CleanupTier, DictionaryEntryDto};

/// Complete non-destructive result of applying cleanup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CleanupOutput {
    pub raw_text: String,
    pub polish_text: String,
    pub selected_text: String,
    pub requested_tier: CleanupTier,
    pub used_tier: CleanupTier,
    pub fallback_reason: Option<String>,
}

/// Deterministic cleanup configuration injected into `starlingd`.
#[derive(Clone, Debug)]
pub struct CleanupConfig {
    pub spoken_commands: bool,
}

impl Default for CleanupConfig {
    fn default() -> Self {
        Self {
            spoken_commands: true,
        }
    }
}

/// Runs non-destructive cleanup over `raw_text`.
pub fn run_cleanup(
    raw_text: &str,
    requested_tier: CleanupTier,
    dictionary: &[DictionaryEntryDto],
    language: Option<&str>,
    config: &CleanupConfig,
) -> CleanupOutput {
    let raw = raw_text.to_string();
    let polish = apply_polish(&raw, dictionary, config.spoken_commands, language);

    match requested_tier {
        CleanupTier::Raw => CleanupOutput {
            selected_text: raw.clone(),
            raw_text: raw,
            polish_text: polish,
            requested_tier,
            used_tier: CleanupTier::Raw,
            fallback_reason: None,
        },
        CleanupTier::Polish => CleanupOutput {
            selected_text: polish.clone(),
            raw_text: raw,
            polish_text: polish,
            requested_tier,
            used_tier: CleanupTier::Polish,
            fallback_reason: None,
        },
        CleanupTier::Enhanced => {
            let (selected_text, used_tier, reason) = if polish.trim().is_empty() {
                (
                    polish.clone(),
                    CleanupTier::Polish,
                    "empty input; skipped enhanced cleanup",
                )
            } else {
                (
                    polish.clone(),
                    CleanupTier::Polish,
                    "no enhanced provider configured",
                )
            };
            CleanupOutput {
                selected_text,
                raw_text: raw,
                polish_text: polish,
                requested_tier,
                used_tier,
                fallback_reason: Some(reason.to_string()),
            }
        }
    }
}

/// Deterministic local Polish pass reusing `starling-processing::transforms::apply`.
pub fn apply_polish(
    raw: &str,
    dictionary: &[DictionaryEntryDto],
    spoken_commands: bool,
    language: Option<&str>,
) -> String {
    let snippets: Vec<Snippet> = dictionary
        .iter()
        .filter(|e| !e.word.trim().is_empty())
        .map(|e| Snippet {
            spoken: e.word.clone(),
            expansion: e.replacement.clone(),
        })
        .collect();
    let transformed = transforms::apply(raw, language, spoken_commands, &snippets);
    normalize_whitespace(&transformed)
}

fn normalize_whitespace(text: &str) -> String {
    let lines: Vec<String> = text
        .lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    lines.join("\n").trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polish_applies_dictionary_entries_without_mutating_raw() {
        let dict = vec![DictionaryEntryDto {
            word: "cube cl".into(),
            replacement: "CubeCL".into(),
        }];
        let out = run_cleanup(
            "running on cube cl today",
            CleanupTier::Polish,
            &dict,
            Some("en"),
            &CleanupConfig::default(),
        );
        assert_eq!(out.raw_text, "running on cube cl today");
        assert_eq!(out.polish_text, "running on CubeCL today");
        assert_eq!(out.selected_text, "running on CubeCL today");
        assert_eq!(out.used_tier, CleanupTier::Polish);
        assert!(out.fallback_reason.is_none());
    }

    #[test]
    fn enhanced_falls_back_to_polish_deterministically() {
        let out = run_cleanup(
            "hello   world",
            CleanupTier::Enhanced,
            &[],
            Some("en"),
            &CleanupConfig::default(),
        );
        assert_eq!(out.used_tier, CleanupTier::Polish);
        assert_eq!(out.selected_text, "hello world");
        assert_eq!(
            out.fallback_reason.as_deref(),
            Some("no enhanced provider configured")
        );
    }
}
