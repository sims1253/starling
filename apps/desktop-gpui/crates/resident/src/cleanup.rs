//! 3-tier non-destructive transcript cleanup pipeline:
//!
//! - **Raw**: untouched engine output (always stored permanently).
//! - **Polish**: deterministic local processing via `starling-processing`
//!   (spoken commands + user dictionary replacements + whitespace cleanup).
//! - **Enhanced**: optional provider step via `starling-processing` with a
//!   strict timeout and cancellation token; automatically falls back to
//!   **Polish** (or **Raw**) on timeout, error, or missing provider.

use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use starling_processing::contract::{RequestContext, Snippet, TransformRequest};
use starling_processing::providers::Provider;
use starling_processing::transforms;
use starling_processing::CancelToken as ProcessingCancelToken;

use crate::protocol::{CleanupTier, DictationMode, DictionaryEntryDto};

/// Default wall-clock budget for optional Enhanced provider cleanup.
pub const DEFAULT_ENHANCED_TIMEOUT: Duration = Duration::from_secs(3);

/// Complete non-destructive result of applying the 3-tier cleanup pipeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CleanupOutput {
    pub raw_text: String,
    pub polish_text: String,
    pub enhanced_text: Option<String>,
    pub selected_text: String,
    pub requested_tier: CleanupTier,
    pub used_tier: CleanupTier,
    pub fallback_reason: Option<String>,
}

/// Optional Enhanced provider configuration injected into `starlingd`.
#[derive(Clone)]
pub struct CleanupConfig {
    pub enhanced_provider: Option<Arc<dyn Provider>>,
    pub enhanced_timeout: Duration,
    pub spoken_commands: bool,
}

impl Default for CleanupConfig {
    fn default() -> Self {
        Self {
            enhanced_provider: None,
            enhanced_timeout: DEFAULT_ENHANCED_TIMEOUT,
            spoken_commands: true,
        }
    }
}

/// Runs non-destructive 3-tier cleanup over `raw_text`.
pub fn run_cleanup(
    raw_text: &str,
    requested_tier: CleanupTier,
    dictionary: &[DictionaryEntryDto],
    mode: DictationMode,
    language: Option<&str>,
    config: &CleanupConfig,
    cancel: &ProcessingCancelToken,
) -> CleanupOutput {
    let raw = raw_text.to_string();
    let polish = apply_polish(&raw, dictionary, config.spoken_commands, language);

    match requested_tier {
        CleanupTier::Raw => CleanupOutput {
            selected_text: raw.clone(),
            raw_text: raw,
            polish_text: polish,
            enhanced_text: None,
            requested_tier,
            used_tier: CleanupTier::Raw,
            fallback_reason: None,
        },
        CleanupTier::Polish => CleanupOutput {
            selected_text: polish.clone(),
            raw_text: raw,
            polish_text: polish,
            enhanced_text: None,
            requested_tier,
            used_tier: CleanupTier::Polish,
            fallback_reason: None,
        },
        CleanupTier::Enhanced => {
            if polish.trim().is_empty() {
                return CleanupOutput {
                    selected_text: polish.clone(),
                    raw_text: raw,
                    polish_text: polish,
                    enhanced_text: None,
                    requested_tier,
                    used_tier: CleanupTier::Polish,
                    fallback_reason: Some("empty input; skipped enhanced cleanup".to_string()),
                };
            }
            let Some(provider) = config.enhanced_provider.clone() else {
                let (fallback_text, used_tier) = if !polish.trim().is_empty() {
                    (polish.clone(), CleanupTier::Polish)
                } else {
                    (raw.clone(), CleanupTier::Raw)
                };
                return CleanupOutput {
                    selected_text: fallback_text,
                    raw_text: raw,
                    polish_text: polish,
                    enhanced_text: None,
                    requested_tier,
                    used_tier,
                    fallback_reason: Some("no enhanced provider configured".to_string()),
                };
            };

            match run_enhanced_with_timeout(
                provider,
                &polish,
                mode.as_str(),
                language.map(str::to_string),
                config.enhanced_timeout,
                cancel,
            ) {
                Ok(enhanced) => CleanupOutput {
                    selected_text: enhanced.clone(),
                    raw_text: raw,
                    polish_text: polish,
                    enhanced_text: Some(enhanced),
                    requested_tier,
                    used_tier: CleanupTier::Enhanced,
                    fallback_reason: None,
                },
                Err(reason) => CleanupOutput {
                    selected_text: polish.clone(),
                    raw_text: raw,
                    polish_text: polish,
                    enhanced_text: None,
                    requested_tier,
                    used_tier: CleanupTier::Polish,
                    fallback_reason: Some(reason),
                },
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

fn run_enhanced_with_timeout(
    provider: Arc<dyn Provider>,
    input: &str,
    mode_name: &str,
    language: Option<String>,
    timeout: Duration,
    outer_cancel: &ProcessingCancelToken,
) -> Result<String, String> {
    if outer_cancel.is_cancelled() {
        return Err("cancelled before enhanced cleanup".to_string());
    }
    let decl = provider.declaration().clone();
    let req = TransformRequest {
        schema_version: 1,
        request_id: format!("req_{}", uuid::Uuid::new_v4().simple()),
        retry_of: None,
        draft_id: "resident".to_string(),
        capture_id: "resident".to_string(),
        base_revision: 0,
        source_attempt_ids: Vec::new(),
        mode_id: mode_name.to_string(),
        mode_version: 1,
        prompt_version: Some(starling_processing::prompt::PROMPT_VERSION.to_string()),
        kinds: decl.transform_kinds.clone(),
        language,
        input: input.to_string(),
        instruction: None,
        style: None,
        context: RequestContext::default(),
        provider: decl.reference(),
        local_only: false,
        deadline_ms: timeout.as_millis() as u64,
        max_output_chars: 16_000,
    };

    let worker_cancel = ProcessingCancelToken::new();
    let wc = worker_cancel.clone();
    let (tx, rx) = mpsc::channel();
    static IN_FLIGHT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    if IN_FLIGHT.fetch_add(1, std::sync::atomic::Ordering::SeqCst) >= 2 {
        IN_FLIGHT.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        return Err("enhanced cleanup busy; fell back to polish".to_string());
    }
    struct InFlightGuard;
    impl Drop for InFlightGuard {
        fn drop(&mut self) {
            IN_FLIGHT.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
    if let Err(e) = std::thread::Builder::new()
        .name("starling-enhanced-cleanup".into())
        .spawn(move || {
            let _g = InFlightGuard;
            let mut sink = |_delta: &str| {};
            let res = provider.run(&req, &mut sink, &wc);
            let _ = tx.send(res);
        })
    {
        IN_FLIGHT.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        return Err(format!("failed to spawn enhanced cleanup worker: {e}"));
    }

    let deadline = Instant::now() + timeout;
    loop {
        if outer_cancel.is_cancelled() {
            worker_cancel.cancel();
            return Err("cancelled during enhanced cleanup".to_string());
        }
        let now = Instant::now();
        if now >= deadline {
            worker_cancel.cancel();
            return Err(format!(
                "enhanced cleanup timed out after {} ms; fell back to polish",
                timeout.as_millis()
            ));
        }
        let wait = deadline.saturating_duration_since(now).min(Duration::from_millis(50));
        match rx.recv_timeout(wait) {
            Ok(Ok(text)) => {
                let trimmed = text.trim();
                if trimmed.is_empty() {
                    return Err("enhanced provider returned empty text; fell back to polish".to_string());
                }
                return Ok(trimmed.to_string());
            }
            Ok(Err(failure)) => {
                return Err(format!(
                    "enhanced cleanup failed ({}): {}; fell back to polish",
                    failure.reason.as_str(),
                    failure.detail
                ));
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err("enhanced cleanup worker exited unexpectedly".to_string());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use starling_processing::contract::{Failure, Locality, ProviderDecl, ProviderKind, TransformKind};

    struct SlowProvider {
        delay: Duration,
        reply: String,
        decl: ProviderDecl,
    }

    impl SlowProvider {
        fn new(delay: Duration, reply: impl Into<String>) -> Self {
            Self {
                delay,
                reply: reply.into(),
                decl: ProviderDecl {
                    schema_version: 1,
                    id: "test-enhanced".into(),
                    route: "local-test".into(),
                    kind: ProviderKind::OpenaiCompatible,
                    locality: Locality::Local,
                    transform_kinds: vec![TransformKind::Clean],
                    languages: vec!["en".into()],
                    instructions: false,
                    context_fields: Vec::new(),
                    model: "test".into(),
                    artifact: None,
                    max_input_chars: 16_000,
                },
            }
        }
    }

    impl Provider for SlowProvider {
        fn declaration(&self) -> &ProviderDecl {
            &self.decl
        }

        fn run(
            &self,
            _request: &TransformRequest,
            _on_delta: &mut dyn FnMut(&str),
            cancel: &ProcessingCancelToken,
        ) -> Result<String, Failure> {
            let start = Instant::now();
            while start.elapsed() < self.delay {
                if cancel.is_cancelled() {
                    return Err(Failure::new(
                        starling_processing::contract::FailureReason::Cancelled,
                        false,
                        "cancelled",
                    ));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Ok(self.reply.clone())
        }
    }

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
            DictationMode::Direct,
            Some("en"),
            &CleanupConfig::default(),
            &ProcessingCancelToken::new(),
        );
        assert_eq!(out.raw_text, "running on cube cl today");
        assert_eq!(out.polish_text, "running on CubeCL today");
        assert_eq!(out.selected_text, "running on CubeCL today");
        assert_eq!(out.used_tier, CleanupTier::Polish);
        assert!(out.fallback_reason.is_none());
    }

    #[test]
    fn enhanced_falls_back_to_polish_on_timeout() {
        let cfg = CleanupConfig {
            enhanced_provider: Some(Arc::new(SlowProvider::new(Duration::from_secs(2), "Enhanced!"))),
            enhanced_timeout: Duration::from_millis(60),
            ..Default::default()
        };
        let out = run_cleanup(
            "hello   world",
            CleanupTier::Enhanced,
            &[],
            DictationMode::Clean,
            Some("en"),
            &cfg,
            &ProcessingCancelToken::new(),
        );
        assert_eq!(out.used_tier, CleanupTier::Polish);
        assert_eq!(out.selected_text, "hello world");
        assert!(out.fallback_reason.as_deref().unwrap().contains("timed out"));
    }

    #[test]
    fn enhanced_succeeds_within_budget() {
        let cfg = CleanupConfig {
            enhanced_provider: Some(Arc::new(SlowProvider::new(Duration::from_millis(15), "Hello, world!"))),
            enhanced_timeout: Duration::from_secs(1),
            ..Default::default()
        };
        let out = run_cleanup(
            "hello world",
            CleanupTier::Enhanced,
            &[],
            DictationMode::Clean,
            Some("en"),
            &cfg,
            &ProcessingCancelToken::new(),
        );
        assert_eq!(out.used_tier, CleanupTier::Enhanced);
        assert_eq!(out.selected_text, "Hello, world!");
        assert_eq!(out.raw_text, "hello world");
    }
}
