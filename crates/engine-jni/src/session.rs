//! Thread-safe pure-Rust session wrapper backing `libstarling_jni`.
//!
//! Kept free of JNI types so lifecycle, cancellation, telemetry, memory-gate
//! sizing, and GPU->CPU fallback semantics are directly unit-testable on host.

use serde::Serialize;
use starling_engine::backend::{BackendKind, BackendPreference};
use starling_engine::cohere2::Cohere2Model;
use starling_engine::loader::CheckpointFile;
use starling_engine::vad::{SileroVad, SileroWeights, VadConfig};
use starling_engine::{
    AsrOptions, AsrProvider, CancelToken, EngineError, TranscriptMode, VadProvider, WordSpan,
};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// ABI version matching `StarlingNative.EXPECTED_ABI_VERSION` and `cpp/include/starling_ggml.h`.
pub const ABI_VERSION: i32 = 12;

/// Model kind IDs matching `ModelKind.kt`.
pub const MODEL_KIND_PARAKEET: i32 = 1;
pub const MODEL_KIND_MOSS: i32 = 2;
pub const MODEL_KIND_ARK: i32 = 3;
pub const MODEL_KIND_GRANITE: i32 = 6;
pub const MODEL_KIND_QWEN3: i32 = 7;
pub const MODEL_KIND_COHERE2: i32 = 13;

/// Error string reported by `lastError(handle)` when a call is cancelled.
/// Must match `StarlingNative.CANCELLED_ERROR` in Kotlin.
pub const CANCELLED_ERROR: &str = "cancelled";

const PARAKEET_WORKING_SET_BYTES: u64 = 128 * 1024 * 1024;
/// Pure-Rust CPU Cohere2 holds repacked owned weights (~1-2x file size depending
/// on quant format) plus encoder/decoder activations and KV cache.
const COHERE2_CPU_WORKING_SET_BYTES: u64 = 512 * 1024 * 1024;
/// Pure-Rust GPU Cohere2 keeps host weights plus device-resident weights
/// (FP16 encoder / Q8 decoder or expanded F32) and staging buffers.
const COHERE2_GPU_WORKING_SET_BYTES: u64 = 768 * 1024 * 1024;

/// Process-wide latch set after a genuine GPU initialization or runtime failure
/// so subsequent `Auto` loads skip the broken mobile Vulkan driver and start
/// directly on CPU SIMD without re-wedging the driver.
static GPU_WEDGED: AtomicBool = AtomicBool::new(false);
static GPU_WEDGED_REASON: OnceLock<Mutex<Option<String>>> = OnceLock::new();

fn gpu_wedged_reason_slot() -> &'static Mutex<Option<String>> {
    GPU_WEDGED_REASON.get_or_init(|| Mutex::new(None))
}

pub fn is_gpu_wedged() -> bool {
    GPU_WEDGED.load(Ordering::Acquire)
}

pub fn mark_gpu_wedged(reason: String) {
    if let Ok(mut slot) = gpu_wedged_reason_slot().lock() {
        *slot = Some(reason);
    }
    GPU_WEDGED.store(true, Ordering::Release);
}

pub fn clear_gpu_wedged() {
    GPU_WEDGED.store(false, Ordering::Release);
    if let Ok(mut slot) = gpu_wedged_reason_slot().lock() {
        *slot = None;
    }
}

pub fn gpu_wedged_reason() -> Option<String> {
    gpu_wedged_reason_slot().lock().ok().and_then(|s| s.clone())
}

/// Maps `STARLING_BACKEND` (preferred) and legacy Android `STARLING_ENGINE`
/// (`auto` / `ggml`) to `(preference, is_explicit_override)`.
pub fn parse_backend_preference(
    starling_backend: Option<&str>,
    starling_engine: Option<&str>,
) -> (BackendPreference, bool) {
    if let Some(raw) = starling_backend {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let parsed = BackendPreference::parse(trimmed).unwrap_or(BackendPreference::Auto);
            return (parsed, parsed != BackendPreference::Auto);
        }
    }
    if let Some(raw) = starling_engine {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => return (BackendPreference::Auto, false),
            "ggml" | "cpu" | "cpu-simd" | "simd" => return (BackendPreference::Cpu, true),
            "gpu" | "cubecl" | "fast" => return (BackendPreference::Gpu, true),
            "vulkan" => return (BackendPreference::Specific(BackendKind::CubeclVulkan), true),
            "wgpu" => return (BackendPreference::Specific(BackendKind::CubeclWgpu), true),
            _ => return (BackendPreference::Auto, false),
        }
    }
    (BackendPreference::Auto, false)
}

/// Reads backend preference from the process environment, honoring the
/// process-wide GPU wedge latch for `Auto`.
pub fn resolve_env_backend_preference() -> (BackendPreference, bool) {
    let sb = std::env::var("STARLING_BACKEND").ok();
    let se = std::env::var("STARLING_ENGINE").ok();
    let (pref, explicit) = parse_backend_preference(sb.as_deref(), se.as_deref());
    if !explicit && pref == BackendPreference::Auto && is_gpu_wedged() {
        (BackendPreference::Cpu, false)
    } else {
        (pref, explicit)
    }
}

/// Validates whether a speech model kind ID is supported by `starling-engine`.
pub fn validate_model_kind(kind: i32) -> Result<(), String> {
    match kind {
        MODEL_KIND_COHERE2 => Ok(()),
        MODEL_KIND_PARAKEET | MODEL_KIND_MOSS | MODEL_KIND_ARK | MODEL_KIND_GRANITE
        | MODEL_KIND_QWEN3 => Err(format!(
            "model kind {kind} is not yet supported by the pure-Rust engine (currently supported: Cohere Transcribe 2, kind {MODEL_KIND_COHERE2})"
        )),
        other => Err(format!("unsupported model kind {other}")),
    }
}

/// Estimates peak RAM required to load `model_bytes` of `kind` under the
/// pure-Rust engine (owned repacked host weights; GPU additionally holds a
/// device-resident copy plus upload staging buffers on unified mobile memory).
pub fn recommended_memory_bytes_for_mode(model_bytes: i64, kind: i32, use_gpu: bool) -> i64 {
    let base = model_bytes.max(0) as u64;
    let total = match (kind, use_gpu) {
        (MODEL_KIND_PARAKEET, _) => base.saturating_add(PARAKEET_WORKING_SET_BYTES),
        (MODEL_KIND_COHERE2, true) => base
            .saturating_mul(3)
            .saturating_add(COHERE2_GPU_WORKING_SET_BYTES),
        (MODEL_KIND_COHERE2, false) => base
            .saturating_mul(2)
            .saturating_add(COHERE2_CPU_WORKING_SET_BYTES),
        (_, true) => base
            .saturating_mul(3)
            .saturating_add(COHERE2_GPU_WORKING_SET_BYTES),
        (_, false) => base
            .saturating_mul(2)
            .saturating_add(COHERE2_CPU_WORKING_SET_BYTES),
    };
    total.min(i64::MAX as u64) as i64
}

/// Estimates peak RAM required to load `model_bytes` of `kind` with the default
/// backend policy (GPU when compiled in and not wedged).
pub fn recommended_memory_bytes(model_bytes: i64, kind: i32) -> i64 {
    let gpu_compiled = cfg!(any(feature = "wgpu", feature = "vulkan"));
    let (pref, _) = resolve_env_backend_preference();
    let use_gpu = gpu_compiled && pref != BackendPreference::Cpu;
    recommended_memory_bytes_for_mode(model_bytes, kind, use_gpu)
}

fn format_panic_payload(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_owned()
    }
}

enum LoadFailure {
    /// Genuine backend/driver initialization, upload, or panic failure.
    Gpu(String),
    /// Checkpoint I/O, format, missing-tensor, shape, or dtype error.
    Other(String),
}

fn load_cohere2_with_pref(
    path: &Path,
    pref: BackendPreference,
) -> Result<Cohere2Model, LoadFailure> {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if path.is_dir() {
            Cohere2Model::load_hf_snapshot_with_preference(path, pref)
        } else {
            Cohere2Model::load_gguf_with_preference(path, pref)
        }
    }));
    match res {
        Ok(Ok(m)) => Ok(m),
        Ok(Err(EngineError::Backend { backend, message })) => {
            Err(LoadFailure::Gpu(format!("{backend}: {message}")))
        }
        Ok(Err(e)) => Err(LoadFailure::Other(e.to_string())),
        Err(p) => {
            let msg = format!("panic while loading model: {}", format_panic_payload(p));
            if pref != BackendPreference::Cpu {
                Err(LoadFailure::Gpu(msg))
            } else {
                Err(LoadFailure::Other(msg))
            }
        }
    }
}

fn backend_kind_label(kind: BackendKind) -> &'static str {
    match kind {
        BackendKind::CpuSimd => "cpu-simd",
        BackendKind::CubeclWgpu => "cubecl-wgpu",
        BackendKind::CubeclVulkan => "cubecl-vulkan",
        BackendKind::CubeclMetal => "cubecl-metal",
        BackendKind::CubeclCuda => "cubecl-cuda",
        BackendKind::CubeclRocm => "cubecl-rocm",
        BackendKind::CubeclCpu => "cubecl-cpu",
    }
}

fn is_gpu_backend(kind: BackendKind) -> bool {
    !matches!(kind, BackendKind::CpuSimd | BackendKind::CubeclCpu)
}

fn format_description(model: &Cohere2Model, cpu_fallback_active: bool) -> String {
    let base = format!(
        "rust-engine {} ({})",
        backend_kind_label(model.active_backend_kind()),
        model.active_device_name()
    );
    if cpu_fallback_active {
        format!("{base} [CPU fallback]")
    } else {
        base
    }
}

#[derive(Debug, Clone, Default)]
struct Telemetry {
    last_transcribe_ms: f64,
    last_audio_ms: f64,
    last_rtf: f64,
    transcriptions_count: u64,
    cancelled_count: u64,
    fallback_count: u64,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TelemetrySnapshot {
    pub engine: &'static str,
    pub backend: &'static str,
    pub device_name: String,
    pub model_name: String,
    pub quant_policy: Option<String>,
    pub supports_word_timestamps: bool,
    pub cpu_fallback_active: bool,
    pub gpu_wedged: bool,
    pub gpu_fallback_reason: Option<String>,
    pub last_transcribe_ms: f64,
    pub last_audio_ms: f64,
    pub last_rtf: f64,
    pub transcriptions_count: u64,
    pub cancelled_count: u64,
    pub fallback_count: u64,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WordSpanJson {
    pub byte_start: usize,
    pub byte_end: usize,
    pub start_s: f32,
    pub end_s: f32,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TranscribeJson {
    pub text: String,
    pub words: Option<Vec<WordSpanJson>>,
    pub backend: &'static str,
    pub elapsed_ms: f64,
    pub audio_ms: f64,
    pub rtf: f64,
    pub cpu_fallback_active: bool,
}

struct EngineState {
    model: Option<Cohere2Model>,
    model_path: PathBuf,
    last_error: Option<String>,
    default_options: AsrOptions,
    allow_cpu_fallback: bool,
    cpu_fallback_active: bool,
    gpu_fallback_reason: Option<String>,
    telemetry: Telemetry,
}

struct ActiveCancelGuard<'a> {
    slot: &'a Mutex<Option<CancelToken>>,
}

impl Drop for ActiveCancelGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.slot.lock() {
            *guard = None;
        }
    }
}

/// Thread-safe handle owned by Android across JNI calls.
///
/// Lock ordering invariant: `state` -> `active_cancel` / `description`.
/// `cancel_active()` and `describe()` never acquire `state`, so neither blocks
/// behind an in-flight transcription.
pub struct EngineHandle {
    state: Mutex<EngineState>,
    active_cancel: Mutex<Option<CancelToken>>,
    description: Mutex<String>,
}

impl EngineHandle {
    /// Loads a model for `kind` from `path` (GGUF file or HF snapshot directory).
    ///
    /// When `BackendPreference::Auto` is active and GPU features are compiled in
    /// (and the GPU wedge latch is clear), probes `BackendPreference::Gpu` first
    /// so adapter/upload failures are observed here, latched accurately, and
    /// reported in fallback telemetry — while non-GPU checkpoint errors (corrupt
    /// GGUF, I/O, missing tensors) fail cleanly without poisoning `GPU_WEDGED`.
    pub fn load(path: PathBuf, kind: i32) -> Result<Self, String> {
        let (pref, explicit) = resolve_env_backend_preference();
        Self::load_with_preference(path, kind, pref, explicit)
    }

    pub fn load_with_preference(
        path: PathBuf,
        kind: i32,
        pref: BackendPreference,
        explicit: bool,
    ) -> Result<Self, String> {
        validate_model_kind(kind)?;
        if !path.exists() {
            return Err(format!("model path does not exist: {}", path.display()));
        }
        let allow_cpu_fallback = !explicit && pref == BackendPreference::Auto;
        let gpu_compiled = cfg!(any(feature = "wgpu", feature = "vulkan"));
        let was_wedged_fallback = allow_cpu_fallback && is_gpu_wedged();
        let mut cpu_fallback_active = was_wedged_fallback;
        let mut gpu_fallback_reason = if was_wedged_fallback {
            gpu_wedged_reason()
        } else {
            None
        };

        // Under Auto (unwedged + GPU compiled), probe Gpu explicitly so clean
        // adapter/upload failures return LoadFailure::Gpu instead of silently
        // falling back inside `starling-engine`.
        let initial_pref = if allow_cpu_fallback && !is_gpu_wedged() && gpu_compiled {
            BackendPreference::Gpu
        } else if allow_cpu_fallback {
            BackendPreference::Cpu
        } else {
            pref
        };

        let model = match load_cohere2_with_pref(&path, initial_pref) {
            Ok(m) => {
                if is_gpu_backend(m.active_backend_kind()) {
                    clear_gpu_wedged();
                }
                m
            }
            Err(LoadFailure::Gpu(err)) if allow_cpu_fallback => {
                let reason = format!("GPU driver init failed: {err}");
                mark_gpu_wedged(reason.clone());
                cpu_fallback_active = true;
                gpu_fallback_reason = Some(reason);
                load_cohere2_with_pref(&path, BackendPreference::Cpu).map_err(|cpu_err| {
                    let msg = match cpu_err {
                        LoadFailure::Gpu(m) | LoadFailure::Other(m) => m,
                    };
                    format!("GPU driver init failed ({err}); CPU fallback failed: {msg}")
                })?
            }
            Err(LoadFailure::Gpu(err)) => {
                let reason = format!("GPU driver init failed: {err}");
                mark_gpu_wedged(reason.clone());
                return Err(reason);
            }
            Err(LoadFailure::Other(err)) => return Err(err),
        };

        let desc = format_description(&model, cpu_fallback_active);
        Ok(Self {
            state: Mutex::new(EngineState {
                model: Some(model),
                model_path: path,
                last_error: None,
                default_options: AsrOptions::default(),
                allow_cpu_fallback,
                cpu_fallback_active,
                gpu_fallback_reason,
                telemetry: Telemetry::default(),
            }),
            active_cancel: Mutex::new(None),
            description: Mutex::new(desc),
        })
    }

    /// Signals cancellation to the currently executing transcription, if any.
    /// Never blocks behind `state`.
    pub fn cancel_active(&self) {
        if let Ok(guard) = self.active_cancel.lock()
            && let Some(ref token) = *guard
        {
            token.cancel();
        }
    }

    /// Updates default decoding options used by `transcribe`.
    pub fn set_decode_options(
        &self,
        language: Option<String>,
        clean_mode: bool,
        punctuation: bool,
        word_timestamps: bool,
    ) -> Result<(), String> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| "engine state lock poisoned".to_owned())?;
        state.default_options = AsrOptions {
            language: language.filter(|s| !s.trim().is_empty()),
            mode: if clean_mode {
                TranscriptMode::Clean
            } else {
                TranscriptMode::Verbatim
            },
            punctuation,
            word_timestamps,
            draft_text: None,
        };
        Ok(())
    }

    /// Records a JNI-layer error on this handle so `lastError(handle)` reflects
    /// the most recent failure rather than a stale prior error.
    pub fn set_last_error(&self, msg: impl Into<String>) {
        if let Ok(mut state) = self.state.lock() {
            state.last_error = Some(msg.into());
        }
    }

    /// Clears the last error recorded on this handle.
    pub fn clear_last_error(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.last_error = None;
        }
    }

    /// Returns the last error recorded on this handle, if any.
    pub fn last_error(&self) -> Option<String> {
        self.state.lock().ok().and_then(|s| s.last_error.clone())
    }

    /// Returns a cached human-readable backend/device description without
    /// blocking on an in-flight transcription.
    pub fn describe(&self) -> String {
        self.description
            .lock()
            .map(|d| d.clone())
            .unwrap_or_else(|_| "rust-engine (unavailable)".to_owned())
    }

    fn update_description(&self, text: String) {
        if let Ok(mut desc) = self.description.lock() {
            *desc = text;
        }
    }

    /// Returns structured telemetry as JSON.
    pub fn telemetry_json(&self) -> Result<String, String> {
        let state = self
            .state
            .lock()
            .map_err(|_| "engine state lock poisoned".to_owned())?;
        let Some(ref model) = state.model else {
            return Err("model is unloaded".to_owned());
        };
        let snapshot = TelemetrySnapshot {
            engine: "starling-engine",
            backend: backend_kind_label(model.active_backend_kind()),
            device_name: model.active_device_name().to_owned(),
            model_name: model.model_name().to_owned(),
            quant_policy: model.active_gpu_quant_policy().map(|p| format!("{p:?}")),
            supports_word_timestamps: model.supports_word_timestamps(),
            cpu_fallback_active: state.cpu_fallback_active,
            gpu_wedged: is_gpu_wedged(),
            gpu_fallback_reason: state.gpu_fallback_reason.clone(),
            last_transcribe_ms: state.telemetry.last_transcribe_ms,
            last_audio_ms: state.telemetry.last_audio_ms,
            last_rtf: state.telemetry.last_rtf,
            transcriptions_count: state.telemetry.transcriptions_count,
            cancelled_count: state.telemetry.cancelled_count,
            fallback_count: state.telemetry.fallback_count,
        };
        serde_json::to_string(&snapshot).map_err(|e| format!("failed to serialize telemetry: {e}"))
    }

    /// Transcribes mono `f32` PCM samples using either `options_override` or the
    /// handle's default options, automatically falling back to CPU SIMD once if
    /// `allow_cpu_fallback` is enabled and a genuine GPU backend failure occurs.
    pub fn transcribe(
        &self,
        samples: &[f32],
        sample_rate: i32,
        options_override: Option<AsrOptions>,
        cancel: CancelToken,
    ) -> Result<TranscribeJson, String> {
        // Acquire `state` FIRST so queued callers never overwrite the active
        // call's cancellation token or clear a successor's token on exit.
        let mut state = self
            .state
            .lock()
            .map_err(|_| "engine state lock poisoned".to_owned())?;

        if let Ok(mut slot) = self.active_cancel.lock() {
            *slot = Some(cancel.clone());
        }
        let _cancel_guard = ActiveCancelGuard {
            slot: &self.active_cancel,
        };

        if cancel.is_cancelled() {
            state.last_error = Some(CANCELLED_ERROR.to_owned());
            state.telemetry.cancelled_count += 1;
            return Err(CANCELLED_ERROR.to_owned());
        }

        if sample_rate <= 0 {
            let msg = format!("invalid sample rate {sample_rate} Hz");
            state.last_error = Some(msg.clone());
            return Err(msg);
        }

        let opts = options_override.unwrap_or_else(|| state.default_options.clone());
        let expected_sr = match state.model.as_ref() {
            Some(m) => m.sample_rate(),
            None => {
                let msg = "model is not loaded".to_owned();
                state.last_error = Some(msg.clone());
                return Err(msg);
            }
        };
        if sample_rate as u32 != expected_sr {
            let msg =
                format!("unsupported sample rate {sample_rate} Hz (expected {expected_sr} Hz)");
            state.last_error = Some(msg.clone());
            return Err(msg);
        }

        let audio_ms = (samples.len() as f64 / expected_sr as f64) * 1000.0;
        let t0 = Instant::now();

        enum RunError {
            Engine(EngineError),
            Panic(String),
        }

        let run_once = |model: &Cohere2Model| -> Result<starling_engine::Transcript, RunError> {
            match catch_unwind(AssertUnwindSafe(|| {
                model.transcribe(samples, &opts, &cancel)
            })) {
                Ok(Ok(t)) => Ok(t),
                Ok(Err(e)) => Err(RunError::Engine(e)),
                Err(p) => Err(RunError::Panic(format!(
                    "internal engine panic during transcription: {}",
                    format_panic_payload(p)
                ))),
            }
        };

        let was_gpu = state
            .model
            .as_ref()
            .map(|m| is_gpu_backend(m.active_backend_kind()))
            .unwrap_or(false);

        let first_result = run_once(state.model.as_ref().expect("checked above"));

        let transcript = match first_result {
            Ok(t) => t,
            Err(RunError::Engine(EngineError::Cancelled)) => {
                state.last_error = Some(CANCELLED_ERROR.to_owned());
                state.telemetry.cancelled_count += 1;
                return Err(CANCELLED_ERROR.to_owned());
            }
            Err(_) if cancel.is_cancelled() => {
                state.last_error = Some(CANCELLED_ERROR.to_owned());
                state.telemetry.cancelled_count += 1;
                return Err(CANCELLED_ERROR.to_owned());
            }
            Err(RunError::Engine(err @ EngineError::Backend { .. }))
                if was_gpu && state.allow_cpu_fallback =>
            {
                let reason = format!("GPU driver failure during transcription: {err}");
                mark_gpu_wedged(reason.clone());
                // Drop GPU model inside catch_unwind BEFORE loading CPU model to
                // avoid doubling peak RAM and prevent driver-teardown panics from
                // poisoning `self.state`.
                let old_model = state.model.take();
                let _ = catch_unwind(AssertUnwindSafe(move || drop(old_model)));
                self.update_description("rust-engine (reloading on CPU fallback)".to_owned());
                let cpu_model =
                    match load_cohere2_with_pref(&state.model_path, BackendPreference::Cpu) {
                        Ok(m) => m,
                        Err(cpu_err) => {
                            let detail = match cpu_err {
                                LoadFailure::Gpu(m) | LoadFailure::Other(m) => m,
                            };
                            let msg = format!("{reason}; CPU fallback failed: {detail}");
                            state.last_error = Some(msg.clone());
                            self.update_description("rust-engine (unloaded)".to_owned());
                            return Err(msg);
                        }
                    };
                state.cpu_fallback_active = true;
                state.gpu_fallback_reason = Some(reason);
                state.telemetry.fallback_count += 1;
                self.update_description(format_description(&cpu_model, true));
                state.model = Some(cpu_model);

                if cancel.is_cancelled() {
                    state.last_error = Some(CANCELLED_ERROR.to_owned());
                    state.telemetry.cancelled_count += 1;
                    return Err(CANCELLED_ERROR.to_owned());
                }

                match run_once(state.model.as_ref().expect("just loaded")) {
                    Ok(t) => t,
                    Err(RunError::Engine(EngineError::Cancelled)) => {
                        state.last_error = Some(CANCELLED_ERROR.to_owned());
                        state.telemetry.cancelled_count += 1;
                        return Err(CANCELLED_ERROR.to_owned());
                    }
                    Err(RunError::Engine(cpu_err)) => {
                        let msg = format!("CPU fallback transcription failed: {cpu_err}");
                        state.last_error = Some(msg.clone());
                        return Err(msg);
                    }
                    Err(RunError::Panic(msg)) => {
                        let full = format!("CPU fallback {msg}");
                        state.last_error = Some(full.clone());
                        return Err(full);
                    }
                }
            }
            Err(RunError::Engine(err @ EngineError::Backend { .. })) if was_gpu => {
                let msg = format!("GPU driver failure: {err}");
                mark_gpu_wedged(msg.clone());
                state.last_error = Some(msg.clone());
                return Err(msg);
            }
            Err(RunError::Engine(err)) => {
                let msg = err.to_string();
                state.last_error = Some(msg.clone());
                return Err(msg);
            }
            Err(RunError::Panic(msg)) => {
                // Keep internal panics distinct from GPU driver failures so a logic
                // bug never poisons GPU_WEDGED or trips ModelLifetime.DriverFailed.
                state.last_error = Some(msg.clone());
                return Err(msg);
            }
        };

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let rtf = if audio_ms > 0.0 {
            elapsed_ms / audio_ms
        } else {
            0.0
        };
        let backend_label = backend_kind_label(
            state
                .model
                .as_ref()
                .expect("model present")
                .active_backend_kind(),
        );
        state.last_error = None;
        state.telemetry.last_transcribe_ms = elapsed_ms;
        state.telemetry.last_audio_ms = audio_ms;
        state.telemetry.last_rtf = rtf;
        state.telemetry.transcriptions_count += 1;

        let words = transcript.words.map(|ws: Vec<WordSpan>| {
            ws.into_iter()
                .map(|w| WordSpanJson {
                    byte_start: w.byte_start,
                    byte_end: w.byte_end,
                    start_s: w.start_s,
                    end_s: w.end_s,
                })
                .collect()
        });

        Ok(TranscribeJson {
            text: transcript.text,
            words,
            backend: backend_label,
            elapsed_ms,
            audio_ms,
            rtf,
            cpu_fallback_active: state.cpu_fallback_active,
        })
    }
}

/// Optional pure-Rust Silero VAD handle exposed over JNI.
pub struct VadHandle {
    vad: Mutex<SileroVad>,
}

impl VadHandle {
    pub fn load(path: &Path) -> Result<Self, String> {
        let ckpt = CheckpointFile::open(path).map_err(|e| e.to_string())?;
        let weights = SileroWeights::from_source(&ckpt).map_err(|e| e.to_string())?;
        Ok(Self {
            vad: Mutex::new(SileroVad::new(weights, VadConfig::default())),
        })
    }

    pub fn process_window(&self, samples: &[f32]) -> Result<f32, String> {
        let mut vad = self
            .vad
            .lock()
            .map_err(|_| "vad lock poisoned".to_owned())?;
        vad.process_window(samples).map_err(|e| e.to_string())
    }

    pub fn reset(&self) {
        if let Ok(mut vad) = self.vad.lock() {
            vad.reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_kind_validation_matches_supported_rust_models() {
        assert!(validate_model_kind(MODEL_KIND_COHERE2).is_ok());
        assert!(validate_model_kind(MODEL_KIND_PARAKEET).is_err());
        assert!(validate_model_kind(MODEL_KIND_MOSS).is_err());
        assert!(validate_model_kind(999).is_err());
    }

    #[test]
    fn backend_preference_maps_android_env_values() {
        assert_eq!(
            parse_backend_preference(None, None),
            (BackendPreference::Auto, false)
        );
        assert_eq!(
            parse_backend_preference(Some("auto"), None),
            (BackendPreference::Auto, false)
        );
        assert_eq!(
            parse_backend_preference(None, Some("ggml")),
            (BackendPreference::Cpu, true)
        );
        assert_eq!(
            parse_backend_preference(None, Some("auto")),
            (BackendPreference::Auto, false)
        );
        assert_eq!(
            parse_backend_preference(Some("cpu"), Some("auto")),
            (BackendPreference::Cpu, true)
        );
        assert_eq!(
            parse_backend_preference(Some("vulkan"), Some("ggml")),
            (BackendPreference::Specific(BackendKind::CubeclVulkan), true)
        );
    }

    #[test]
    fn memory_gate_bytes_reflect_owned_and_gpu_footprints_without_overflow() {
        let mib = 1024 * 1024;
        assert_eq!(
            recommended_memory_bytes_for_mode(600 * mib, MODEL_KIND_PARAKEET, false),
            728 * mib
        );
        assert_eq!(
            recommended_memory_bytes_for_mode(600 * mib, MODEL_KIND_COHERE2, false),
            1712 * mib
        );
        assert_eq!(
            recommended_memory_bytes_for_mode(600 * mib, MODEL_KIND_COHERE2, true),
            2568 * mib
        );
        assert_eq!(
            recommended_memory_bytes_for_mode(-10, MODEL_KIND_COHERE2, false),
            512 * mib
        );
        assert_eq!(
            recommended_memory_bytes_for_mode(i64::MAX, MODEL_KIND_COHERE2, true),
            i64::MAX
        );
    }

    #[test]
    fn malformed_checkpoint_does_not_latch_gpu_wedged_or_emit_driver_error() {
        clear_gpu_wedged();
        let tmp = std::env::temp_dir().join("starling_jni_bad_model.gguf");
        std::fs::write(&tmp, b"not-a-valid-gguf").unwrap();
        let err = EngineHandle::load_with_preference(
            tmp.clone(),
            MODEL_KIND_COHERE2,
            BackendPreference::Auto,
            false,
        )
        .err()
        .expect("corrupt GGUF must fail to load");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            !is_gpu_wedged(),
            "corrupt checkpoint must not latch GPU_WEDGED"
        );
        assert!(
            !err.to_ascii_lowercase().contains("gpu driver"),
            "corrupt checkpoint error must not match GpuFailure: {err}"
        );
    }
}
