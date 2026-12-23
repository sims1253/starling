//! Pure-Rust `starling-engine` worker with demand-loading, idle eviction,
//! cooperative cancellation, `verbatim`/`clean` mode mapping, and live
//! chunked preview stability tracking.
//!
//! Zero GGML and zero subprocess sidecar: consumes `starling-engine`'s public
//! Rust API directly (`Cohere2Model`, `AsrProvider`, `CancelToken`, `BackendKind`).

use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use starling_engine::backend::{create_backend_for_device, default_backend};
use starling_engine::cohere2::Cohere2Model;
use starling_engine::{AsrOptions, AsrProvider, BackendKind, CancelToken, ComputeBackend, TranscriptMode};

use crate::protocol::DictationMode;
use crate::models::{backend_kind_str, BackendPreference};

/// Default idle duration before an inactive ASR model is evicted from RAM/VRAM.
pub const DEFAULT_IDLE_EVICT_AFTER: Duration = Duration::from_secs(5 * 60);

/// Handle to one loaded pure-Rust ASR model and its actual active compute backend.
pub struct LoadedAsr {
    pub model_id: String,
    pub provider: Arc<dyn AsrProvider>,
    pub backend_kind: BackendKind,
    pub device_name: String,
}

/// Pluggable loader constructing a [`LoadedAsr`] for `(model_id, path, backend_pref)`.
/// Production uses [`CubeclAsrLoader`]; tests inject deterministic fake providers.
pub trait AsrLoader: Send + Sync {
    fn load(
        &self,
        model_id: &str,
        path: &Path,
        backend_pref: BackendPreference,
    ) -> Result<LoadedAsr, String>;
}

/// Production loader running `Cohere2Model` (450M nano & 2B) directly on
/// `cubecl` GPU kernels with automatic pure-Rust SIMD CPU fallback.
#[derive(Default)]
pub struct CubeclAsrLoader;

impl CubeclAsrLoader {
    fn resolve_backend(pref: &BackendPreference) -> Result<(Arc<dyn ComputeBackend>, String), String> {
        if pref.is_cpu() {
            let b: Arc<dyn ComputeBackend> =
                Arc::new(starling_engine::backend::CpuSimdBackend::new());
            let name = b.device_name().to_string();
            return Ok((b, name));
        }
        if !pref.is_auto() {
            // Probe explicit GPU backends/devices in the isolated child process first
            // so a flaky driver cannot crash or wedge `starlingd`.
            let probe = crate::gpu_probe::probe_gpu_cached(pref);
            if !probe.available {
                let detail = probe
                    .error
                    .unwrap_or_else(|| "adapter unavailable".to_string());
                return Err(format!(
                    "requested backend {} failed isolated probe: {detail}",
                    pref.as_str()
                ));
            }
            let b = create_backend_for_device(pref.as_str()).map_err(|err| {
                format!(
                    "requested backend {} is unavailable: {err}",
                    pref.as_str()
                )
            })?;
            let name = b.device_name().to_string();
            return Ok((b, name));
        }
        // `default_backend()` prefers a device-resident CubeCL GPU backend with
        // automatic CPU SIMD fallback. Probe in a short-lived child process first
        // so a flaky Vulkan/CUDA/Metal driver can never crash or wedge `starlingd`.
        let probe = crate::gpu_probe::cached_gpu_probe();
        if !probe.available {
            if let Some(reason) = &probe.error {
                log::warn!("GPU probe failed ({reason}); falling back to CPU SIMD");
            }
            let b: Arc<dyn ComputeBackend> =
                Arc::new(starling_engine::backend::CpuSimdBackend::new());
            let name = b.device_name().to_string();
            return Ok((b, name));
        }
        let backend = default_backend();
        let name = backend.device_name().to_string();
        Ok((backend, name))
    }
}

impl AsrLoader for CubeclAsrLoader {
    fn load(
        &self,
        model_id: &str,
        path: &Path,
        backend_pref: BackendPreference,
    ) -> Result<LoadedAsr, String> {
        let (backend, device_name) = Self::resolve_backend(&backend_pref)?;
        let backend_kind = backend.kind();
        let model = if path.is_dir() {
            Cohere2Model::load_hf_snapshot(path, Some(backend))
                .map_err(|e| format!("failed to load HF snapshot {}: {e}", path.display()))?
        } else {
            Cohere2Model::load_gguf(path, Some(backend))
                .map_err(|e| format!("failed to load checkpoint {}: {e}", path.display()))?
        };
        Ok(LoadedAsr {
            model_id: model_id.to_string(),
            provider: Arc::new(model),
            backend_kind,
            device_name,
        })
    }
}

/// Snapshot of the engine worker's residency and active backend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineRuntimeStatus {
    pub loaded: bool,
    pub model_id: Option<String>,
    pub backend: String,
    pub device: Option<String>,
}

struct ResidentSlot {
    generation: u64,
    loaded: LoadedAsr,
    path: std::path::PathBuf,
    backend_pref: BackendPreference,
    last_used: Instant,
    in_flight: usize,
}

/// Thread-safe demand-loading manager for `starling-engine`.
pub struct EngineWorker {
    loader: Arc<dyn AsrLoader>,
    idle_evict_after: Duration,
    /// Serializes cold loads so concurrent callers never duplicate multi-GB allocations.
    load_mu: Mutex<()>,
    slot: Mutex<Option<ResidentSlot>>,
}

impl EngineWorker {
    pub fn new(loader: Arc<dyn AsrLoader>, idle_evict_after: Duration) -> Self {
        Self {
            loader,
            idle_evict_after,
            load_mu: Mutex::new(()),
            slot: Mutex::new(None),
        }
    }

    pub fn production() -> Self {
        Self::new(Arc::new(CubeclAsrLoader), DEFAULT_IDLE_EVICT_AFTER)
    }

    pub fn status(&self) -> EngineRuntimeStatus {
        let guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        match guard.as_ref() {
            Some(s) => EngineRuntimeStatus {
                loaded: true,
                model_id: Some(s.loaded.model_id.clone()),
                backend: backend_kind_str(s.loaded.backend_kind).to_string(),
                device: Some(s.loaded.device_name.clone()),
            },
            None => EngineRuntimeStatus {
                loaded: false,
                model_id: None,
                backend: "unloaded".to_string(),
                device: None,
            },
        }
    }

    /// Returns a lease only if the matching model is **already** resident in memory
    /// (never triggers a cold disk load). Used by live chunked previews.
    pub fn try_acquire_loaded(
        &self,
        model_id: &str,
        path: &Path,
        backend_pref: &BackendPreference,
    ) -> Option<EngineLease<'_>> {
        let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        let s = guard.as_mut()?;
        if s.loaded.model_id == model_id && s.path == path && &s.backend_pref == backend_pref {
            s.in_flight += 1;
            s.last_used = Instant::now();
            return Some(EngineLease {
                worker: self,
                generation: s.generation,
                provider: Arc::clone(&s.loaded.provider),
                model_id: s.loaded.model_id.clone(),
                backend: backend_kind_str(s.loaded.backend_kind).to_string(),
                device: s.loaded.device_name.clone(),
            });
        }
        None
    }

    /// Demand-loads `(model_id, path, backend_pref)` if not already resident,
    /// returning a leased reference tied to a monotonic slot generation.
    pub fn acquire(
        &self,
        model_id: &str,
        path: &Path,
        backend_pref: BackendPreference,
    ) -> Result<EngineLease<'_>, String> {
        if let Some(lease) = self.try_acquire_loaded(model_id, path, &backend_pref) {
            return Ok(lease);
        }

        // Serialize cold loads and double-check slot after acquiring `load_mu`.
        let _load_guard = self.load_mu.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(lease) = self.try_acquire_loaded(model_id, path, &backend_pref) {
            return Ok(lease);
        }

        let loaded = self.loader.load(model_id, path, backend_pref.clone())?;
        let provider = Arc::clone(&loaded.provider);
        let backend = backend_kind_str(loaded.backend_kind).to_string();
        let device = loaded.device_name.clone();
        let model_id_owned = loaded.model_id.clone();

        let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        let next_gen = guard.as_ref().map(|s| s.generation + 1).unwrap_or(1);
        *guard = Some(ResidentSlot {
            generation: next_gen,
            loaded,
            path: path.to_path_buf(),
            backend_pref,
            last_used: Instant::now(),
            in_flight: 1,
        });

        Ok(EngineLease {
            worker: self,
            generation: next_gen,
            provider,
            model_id: model_id_owned,
            backend,
            device,
        })
    }

    /// Explicitly loads a model without running transcription (warm-up).
    pub fn preload(
        &self,
        model_id: &str,
        path: &Path,
        backend_pref: BackendPreference,
    ) -> Result<EngineRuntimeStatus, String> {
        let _lease = self.acquire(model_id, path, backend_pref)?;
        Ok(self.status())
    }

    /// Evicts the resident model if no inference is currently in flight.
    /// Returns `true` if a model was actually unloaded.
    pub fn unload_if_idle(&self) -> bool {
        let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(s) = guard.as_ref() {
            if s.in_flight == 0 {
                *guard = None;
                return true;
            }
        }
        false
    }

    /// Evicts the resident model if it has been idle for at least `idle_evict_after`.
    /// Returns `true` if evicted.
    pub fn evict_expired(&self) -> bool {
        let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(s) = guard.as_ref() {
            if s.in_flight == 0 && s.last_used.elapsed() >= self.idle_evict_after {
                *guard = None;
                return true;
            }
        }
        false
    }

    fn release_lease(&self, generation: u64) {
        let mut guard = self.slot.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(s) = guard.as_mut() {
            if s.generation == generation {
                s.in_flight = s.in_flight.saturating_sub(1);
                s.last_used = Instant::now();
            }
        }
    }
}

/// Active hold on a loaded pure-Rust ASR model; prevents idle eviction while transcribing.
pub struct EngineLease<'a> {
    worker: &'a EngineWorker,
    generation: u64,
    provider: Arc<dyn AsrProvider>,
    pub model_id: String,
    pub backend: String,
    pub device: String,
}

impl<'a> EngineLease<'a> {
    pub fn transcribe(
        &self,
        pcm_16k: &[f32],
        mode: DictationMode,
        language: Option<String>,
        cancel: &CancelToken,
    ) -> Result<String, String> {
        self.transcribe_with_draft(pcm_16k, mode, language, None, cancel)
    }

    /// Transcribes `pcm_16k`, optionally passing a prior live-preview transcript as a
    /// lossless speculative decoding draft (`AsrOptions::draft_text`).
    pub fn transcribe_with_draft(
        &self,
        pcm_16k: &[f32],
        mode: DictationMode,
        language: Option<String>,
        draft_text: Option<String>,
        cancel: &CancelToken,
    ) -> Result<String, String> {
        let opts = AsrOptions {
            language,
            mode: transcript_mode(mode),
            punctuation: true,
            word_timestamps: false,
            draft_text,
        };
        self.provider
            .transcribe(pcm_16k, &opts, cancel)
            .map(|t| t.text)
            .map_err(|e| e.to_string())
    }
}

impl Drop for EngineLease<'_> {
    fn drop(&mut self) {
        self.worker.release_lease(self.generation);
    }
}

/// Maps dictation modes to Cohere2 native `<|verbatim|>` vs `<|clean|>` prompt tokens.
fn transcript_mode(mode: DictationMode) -> TranscriptMode {
    match mode {
        DictationMode::Direct => TranscriptMode::Verbatim,
        DictationMode::Clean => TranscriptMode::Clean,
    }
}

/// Computes the count of stable leading words agreed between the previous
/// preview transcript and the latest chunked preview transcript.
pub fn compute_stable_words(prev: &str, next: &str) -> usize {
    prev.split_whitespace()
        .zip(next.split_whitespace())
        .take_while(|(a, b)| a == b)
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use starling_engine::{EngineError, Transcript};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FakeAsrProvider {
        reply: String,
    }

    impl AsrProvider for FakeAsrProvider {
        fn model_name(&self) -> &str {
            "fake-cohere2-nano"
        }
        fn sample_rate(&self) -> u32 {
            16_000
        }
        fn supported_languages(&self) -> &[String] {
            &[]
        }
        fn supports_word_timestamps(&self) -> bool {
            false
        }
        fn transcribe(
            &self,
            _pcm: &[f32],
            opts: &AsrOptions,
            cancel: &CancelToken,
        ) -> Result<Transcript, EngineError> {
            cancel.check()?;
            let tag = match opts.mode {
                TranscriptMode::Verbatim => "verbatim",
                TranscriptMode::Clean => "clean",
            };
            let draft_tag = opts
                .draft_text
                .as_deref()
                .map(|d| format!(" draft={d}"))
                .unwrap_or_default();
            Ok(Transcript {
                text: format!("[{tag}{draft_tag}] {}", self.reply),
                words: None,
            })
        }
    }

    struct CountingLoader(AtomicUsize);

    impl AsrLoader for CountingLoader {
        fn load(
            &self,
            model_id: &str,
            _path: &Path,
            _backend_pref: BackendPreference,
        ) -> Result<LoadedAsr, String> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(LoadedAsr {
                model_id: model_id.to_string(),
                provider: Arc::new(FakeAsrProvider {
                    reply: "hello world".to_string(),
                }),
                backend_kind: BackendKind::CpuSimd,
                device_name: "cpu-simd (test)".to_string(),
            })
        }
    }

    #[test]
    fn demand_loads_reuses_cancels_and_evicts_after_idle() {
        let loader = Arc::new(CountingLoader(AtomicUsize::new(0)));
        let worker = EngineWorker::new(loader.clone(), Duration::from_millis(30));
        assert!(!worker.status().loaded);

        let path = Path::new("/nonexistent/test.gguf");
        let cancel = CancelToken::new();
        {
            let lease = worker.acquire("cohere2-nano", path, BackendPreference::Auto).unwrap();
            assert_eq!(loader.0.load(Ordering::SeqCst), 1);
            assert!(worker.status().loaded);
            assert_eq!(
                lease.transcribe(&[0.0; 1600], DictationMode::Direct, None, &cancel).unwrap(),
                "[verbatim] hello world"
            );
            assert_eq!(
                lease.transcribe(&[0.0; 1600], DictationMode::Clean, None, &cancel).unwrap(),
                "[clean] hello world"
            );
            assert_eq!(
                lease
                    .transcribe_with_draft(
                        &[0.0; 1600],
                        DictationMode::Direct,
                        None,
                        Some("hello".to_string()),
                        &cancel,
                    )
                    .unwrap(),
                "[verbatim draft=hello] hello world"
            );
            // Lease held -> cannot evict.
            assert!(!worker.unload_if_idle());
            cancel.cancel();
            assert!(lease.transcribe(&[0.0; 1600], DictationMode::Direct, None, &cancel).is_err());
        }

        // Reuse loaded model without reloading.
        {
            let _lease2 = worker.acquire("cohere2-nano", path, BackendPreference::Auto).unwrap();
            assert_eq!(loader.0.load(Ordering::SeqCst), 1);
        }

        std::thread::sleep(Duration::from_millis(45));
        assert!(worker.evict_expired());
        assert!(!worker.status().loaded);
    }

    #[test]
    fn stable_words_tracks_shared_prefix() {
        assert_eq!(compute_stable_words("the quick brown", "the quick fox"), 2);
        assert_eq!(compute_stable_words("", "hello"), 0);
        assert_eq!(compute_stable_words("hello world", "hello world again"), 2);
    }
}
