//! Pure-Rust engine model catalog, local checkpoint installation, and
//! persisted resident preferences (zero GGML sidecar).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use starling_engine::BackendKind;

use crate::protocol::{CleanupTier, DictionaryEntryDto, ModelInfoDto, ModelInstallDto};

/// Stable model identifiers served by `starling-engine`.
pub const MODEL_COHERE2_NANO: &str = "cohere2-nano";
pub const MODEL_COHERE2_2B: &str = "cohere2-2b";
pub const MODEL_SILERO_VAD: &str = "silero-vad";

/// Static catalog entry for a pure-Rust model supported by `starling-engine`.
#[derive(Clone, Debug)]
pub struct EngineModelEntry {
    pub id: &'static str,
    pub label: &'static str,
    pub family: &'static str,
    pub note: &'static str,
    pub recommended: bool,
    /// Pinned download URL (left `None` until exact revision + SHA-256 are pinned).
    pub download_url: Option<&'static str>,
    pub expected_sha256: Option<&'static str>,
    pub size_bytes: Option<u64>,
    /// HuggingFace cache directory name for zero-copy local discovery.
    pub hf_cache_repo: Option<&'static str>,
}

/// Built-in catalog of pure-Rust models (no GGML sidecar binaries).
pub fn builtin_catalog() -> Vec<EngineModelEntry> {
    vec![
        EngineModelEntry {
            id: MODEL_COHERE2_NANO,
            label: "Cohere 2.0-nano 450M",
            family: "cohere2",
            note: "Light · everyday dictation (pure-Rust CubeCL / SIMD CPU)",
            recommended: true,
            download_url: None,
            expected_sha256: None,
            size_bytes: None,
            hf_cache_repo: Some("models--CohereLabs--cohere-transcribe-2.0-nano"),
        },
        EngineModelEntry {
            id: MODEL_COHERE2_2B,
            label: "Cohere 2.0 2B",
            family: "cohere2",
            note: "Heavy · highest accuracy (pure-Rust CubeCL / SIMD CPU)",
            recommended: false,
            download_url: None,
            expected_sha256: None,
            size_bytes: None,
            hf_cache_repo: Some("models--CohereLabs--cohere-transcribe-2.0"),
        },
        EngineModelEntry {
            id: MODEL_SILERO_VAD,
            label: "Silero VAD v5",
            family: "silero-vad",
            note: "Pure-Rust voice activity detection (zero ONNX Runtime)",
            recommended: true,
            download_url: None,
            expected_sha256: None,
            size_bytes: None,
            hf_cache_repo: None,
        },
    ]
}

pub fn find_catalog_entry(id: &str) -> Option<EngineModelEntry> {
    builtin_catalog().into_iter().find(|e| e.id == id)
}

/// Default per-user data root for `starlingd` (`<data>/starling-resident`).
pub fn default_data_dir() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("starling-resident")
}

/// User-selected compute backend preference persisted across restarts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackendPreference {
    #[default]
    Auto,
    CubeclWgpu,
    CubeclVulkan,
    CubeclMetal,
    CubeclCuda,
    CubeclRocm,
    CpuSimd,
}

impl BackendPreference {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "auto" => Some(Self::Auto),
            "cubecl" | "gpu" | "wgpu" | "cubecl-wgpu" => Some(Self::CubeclWgpu),
            "vulkan" | "cubecl-vulkan" => Some(Self::CubeclVulkan),
            "metal" | "cubecl-metal" => Some(Self::CubeclMetal),
            "cuda" | "cubecl-cuda" => Some(Self::CubeclCuda),
            "rocm" | "cubecl-rocm" => Some(Self::CubeclRocm),
            "cpu" | "cpu-simd" => Some(Self::CpuSimd),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::CubeclWgpu => "cubecl-wgpu",
            Self::CubeclVulkan => "cubecl-vulkan",
            Self::CubeclMetal => "cubecl-metal",
            Self::CubeclCuda => "cubecl-cuda",
            Self::CubeclRocm => "cubecl-rocm",
            Self::CpuSimd => "cpu-simd",
        }
    }

    pub fn to_backend_kind(self) -> Option<BackendKind> {
        match self {
            Self::Auto => None,
            Self::CubeclWgpu => Some(BackendKind::CubeclWgpu),
            Self::CubeclVulkan => Some(BackendKind::CubeclVulkan),
            Self::CubeclMetal => Some(BackendKind::CubeclMetal),
            Self::CubeclCuda => Some(BackendKind::CubeclCuda),
            Self::CubeclRocm => Some(BackendKind::CubeclRocm),
            Self::CpuSimd => Some(BackendKind::CpuSimd),
        }
    }
}

/// Wire string for a `starling_engine::BackendKind`.
pub fn backend_kind_str(kind: BackendKind) -> &'static str {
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

/// Persisted resident settings stored atomically under `<data_dir>/config.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResidentConfigFile {
    #[serde(default)]
    pub active_model_id: Option<String>,
    #[serde(default)]
    pub backend: BackendPreference,
    #[serde(default)]
    pub cleanup_tier: CleanupTier,
    #[serde(default = "default_mode")]
    pub mode: String,
    #[serde(default = "default_true")]
    pub pill_enabled: bool,
    #[serde(default = "default_theme")]
    pub pill_theme: String,
    #[serde(default)]
    pub dictionary: Vec<DictionaryEntryDto>,
    /// Opt-in: attenuate active non-Starling media streams during recording.
    #[serde(default)]
    pub duck_media_during_recording: bool,
    /// Target media ducking attenuation in decibels (default `-15.0 dB`).
    #[serde(default = "default_duck_attenuation_db")]
    pub duck_attenuation_db: f32,
    /// Model id -> verified local checkpoint file (.gguf / .safetensors) or HF snapshot dir.
    #[serde(default)]
    pub model_paths: BTreeMap<String, PathBuf>,
}

fn default_duck_attenuation_db() -> f32 {
    starling_platform::DEFAULT_DUCK_DB
}

fn default_mode() -> String {
    "Direct".to_string()
}

fn default_true() -> bool {
    true
}

fn default_theme() -> String {
    "dark".to_string()
}

impl Default for ResidentConfigFile {
    fn default() -> Self {
        Self {
            active_model_id: Some(MODEL_COHERE2_NANO.to_string()),
            backend: BackendPreference::Auto,
            cleanup_tier: CleanupTier::Polish,
            mode: default_mode(),
            pill_enabled: true,
            pill_theme: default_theme(),
            dictionary: Vec::new(),
            duck_media_during_recording: false,
            duck_attenuation_db: default_duck_attenuation_db(),
            model_paths: BTreeMap::new(),
        }
    }
}

impl ResidentConfigFile {
    pub fn load(data_dir: &Path) -> Self {
        let path = data_dir.join("config.json");
        let Ok(bytes) = std::fs::read(&path) else {
            return Self::default();
        };
        serde_json::from_slice(&bytes).unwrap_or_else(|err| {
            log::warn!("failed to parse {}: {err}; using defaults", path.display());
            Self::default()
        })
    }

    pub fn save(&self, data_dir: &Path) -> Result<(), String> {
        std::fs::create_dir_all(data_dir)
            .map_err(|e| format!("failed to create {}: {e}", data_dir.display()))?;
        let path = data_dir.join("config.json");
        let tmp = data_dir.join(format!("config.json.{}.tmp", uuid::Uuid::new_v4().simple()));
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|e| format!("failed to serialize config: {e}"))?;
        let write_res = (|| -> std::io::Result<()> {
            use std::io::Write;
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&tmp, &path)?;
            #[cfg(unix)]
            if let Ok(dir) = std::fs::File::open(data_dir) {
                let _ = dir.sync_all();
            }
            Ok(())
        })();
        if let Err(err) = write_res {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("failed to persist {}: {err}", path.display()));
        }
        Ok(())
    }
}

/// Validates that a local path looks like a usable checkpoint for `entry`.
pub fn validate_checkpoint_path(entry: &EngineModelEntry, path: &Path) -> Result<PathBuf, String> {
    if !path.exists() {
        return Err(format!("checkpoint path does not exist: {}", path.display()));
    }
    let canon = path
        .canonicalize()
        .map_err(|e| format!("cannot resolve {}: {e}", path.display()))?;
    if entry.family == "silero-vad" {
        if !canon.is_file() {
            return Err(format!(
                "silero-vad checkpoint must be a .safetensors or .gguf file: {}",
                canon.display()
            ));
        }
        let ext = canon
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase);
        if !matches!(ext.as_deref(), Some("safetensors") | Some("gguf")) {
            return Err(format!(
                "unsupported silero-vad file extension for {} (expected .safetensors or .gguf)",
                canon.display()
            ));
        }
        return Ok(canon);
    }
    if canon.is_dir() {
        for required in ["config.json", "processor_config.json", "tokenizer.json", "model.safetensors"] {
            if !canon.join(required).is_file() {
                return Err(format!(
                    "snapshot directory {} is missing {required}",
                    canon.display()
                ));
            }
        }
        return Ok(canon);
    }
    if canon.is_file() {
        let ext = canon
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase);
        if ext.as_deref() == Some("gguf") {
            return Ok(canon);
        }
        return Err(format!(
            "unsupported checkpoint file for {} (expected a .gguf file or an HF snapshot directory containing config.json, processor_config.json, tokenizer.json, and model.safetensors)",
            canon.display()
        ));
    }
    Err(format!("unsupported checkpoint path: {}", canon.display()))
}

/// Resolves the installed checkpoint path for `entry`:
/// 1. Explicit path registered in `config.model_paths`
/// 2. `<models_dir>/<id>` (directory snapshot, `.gguf`, or `.safetensors`)
/// 3. Local HuggingFace hub cache snapshot (when `hf_cache_repo` is set)
pub fn resolve_model_path(
    entry: &EngineModelEntry,
    models_dir: &Path,
    config: &ResidentConfigFile,
) -> Option<PathBuf> {
    if let Some(p) = config.model_paths.get(entry.id) {
        if validate_checkpoint_path(entry, p).is_ok() {
            return Some(p.clone());
        }
    }
    for candidate in [
        models_dir.join(entry.id),
        models_dir.join(format!("{}.gguf", entry.id)),
        models_dir.join(format!("{}.safetensors", entry.id)),
    ] {
        if validate_checkpoint_path(entry, &candidate).is_ok() {
            return Some(candidate);
        }
    }
    if let Some(repo) = entry.hf_cache_repo {
        if let Some(found) = discover_hf_cache_snapshot(repo) {
            if validate_checkpoint_path(entry, &found).is_ok() {
                return Some(found);
            }
        }
    }
    None
}

fn discover_hf_cache_snapshot(repo_dir_name: &str) -> Option<PathBuf> {
    let hf_home = std::env::var_os("HF_HOME")
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|h| h.join(".cache").join("huggingface")))?;
    let snapshots = hf_home.join("hub").join(repo_dir_name).join("snapshots");
    let entries = std::fs::read_dir(snapshots).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.join("config.json").is_file() && p.join("model.safetensors").is_file() {
            return Some(p);
        }
    }
    None
}

/// Builds IPC `ModelInfoDto` list for the full catalog.
pub fn list_model_dtos(
    models_dir: &Path,
    config: &ResidentConfigFile,
    loaded_model_id: Option<&str>,
) -> Vec<ModelInfoDto> {
    builtin_catalog()
        .into_iter()
        .map(|entry| {
            let installed_path = resolve_model_path(&entry, models_dir, config);
            let install = if installed_path.is_some() {
                ModelInstallDto::Installed
            } else {
                ModelInstallDto::NotInstalled
            };
            let active = entry.family != "silero-vad"
                && config.active_model_id.as_deref() == Some(entry.id);
            let loaded = active && loaded_model_id == Some(entry.id);
            ModelInfoDto {
                id: entry.id.to_string(),
                label: entry.label.to_string(),
                family: entry.family.to_string(),
                note: entry.note.to_string(),
                size_bytes: entry.size_bytes,
                recommended: entry.recommended,
                download_available: entry.download_url.is_some(),
                installed_path: installed_path.map(|p| p.display().to_string()),
                install,
                active,
                loaded,
            }
        })
        .collect()
}

/// Copies or registers a local checkpoint path for `model_id`.
/// For files inside `models_dir`, just registers them; for external paths,
/// validates and records the canonical path without duplicating multi-GB weights.
pub fn register_local_model(
    model_id: &str,
    source_path: &Path,
    config: &mut ResidentConfigFile,
    data_dir: &Path,
) -> Result<PathBuf, String> {
    let entry = find_catalog_entry(model_id)
        .ok_or_else(|| format!("unknown model id {model_id:?}"))?;
    let canon = validate_checkpoint_path(&entry, source_path)?;
    if entry.family == "silero-vad" {
        // Parse Silero weights upfront so corrupt/unrelated files fail at install time.
        let archive = starling_engine::loader::CheckpointFile::open(&canon)
            .map_err(|e| format!("failed to open Silero VAD weights {}: {e}", canon.display()))?;
        starling_engine::vad::SileroWeights::from_source(&archive)
            .map_err(|e| format!("invalid Silero VAD weights {}: {e}", canon.display()))?;
    }
    let mut candidate = config.clone();
    candidate.model_paths.insert(model_id.to_string(), canon.clone());
    candidate.save(data_dir)?;
    *config = candidate;
    Ok(canon)
}

/// Unregisters (and removes if owned under `models_dir`) a model.
/// Refuses removing the active ASR model.
pub fn remove_model(
    model_id: &str,
    models_dir: &Path,
    config: &mut ResidentConfigFile,
    data_dir: &Path,
) -> Result<(), String> {
    let entry = find_catalog_entry(model_id)
        .ok_or_else(|| format!("unknown model id {model_id:?}"))?;
    if entry.family != "silero-vad" && config.active_model_id.as_deref() == Some(model_id) {
        return Err(format!(
            "model {model_id} is currently active; select another model before deleting it"
        ));
    }
    let mut candidate = config.clone();
    let registered = candidate.model_paths.remove(model_id);
    candidate.save(data_dir)?;
    *config = candidate;

    let remove_managed = |path: &Path| {
        if let (Ok(canon_dir), Ok(canon_path)) = (models_dir.canonicalize(), path.canonicalize()) {
            if canon_path.starts_with(&canon_dir) && canon_path != canon_dir {
                let _ = if canon_path.is_dir() {
                    std::fs::remove_dir_all(&canon_path)
                } else {
                    std::fs::remove_file(&canon_path)
                };
            }
        }
    };
    if let Some(path) = registered {
        remove_managed(&path);
    }
    for managed in [
        models_dir.join(entry.id),
        models_dir.join(format!("{}.gguf", entry.id)),
        models_dir.join(format!("{}.safetensors", entry.id)),
    ] {
        if managed.exists() {
            remove_managed(&managed);
        }
    }
    Ok(())
}

/// Counts installed ASR models (excluding auxiliary VAD weights).
pub fn count_installed_asr_models(models_dir: &Path, config: &ResidentConfigFile) -> usize {
    builtin_catalog()
        .into_iter()
        .filter(|e| e.family != "silero-vad")
        .filter(|e| resolve_model_path(e, models_dir, config).is_some())
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_preference_parses_aliases() {
        assert_eq!(BackendPreference::parse("auto"), Some(BackendPreference::Auto));
        assert_eq!(BackendPreference::parse("cubecl-wgpu"), Some(BackendPreference::CubeclWgpu));
        assert_eq!(BackendPreference::parse("vulkan"), Some(BackendPreference::CubeclVulkan));
        assert_eq!(BackendPreference::parse("cpu"), Some(BackendPreference::CpuSimd));
        assert_eq!(BackendPreference::parse("bogus"), None);
    }

    #[test]
    fn config_persists_and_guards_active_delete() {
        let dir = tempfile::tempdir().unwrap();
        let models_dir = dir.path().join("models");
        std::fs::create_dir_all(&models_dir).unwrap();
        let fake_gguf = models_dir.join("cohere2-nano.gguf");
        std::fs::write(&fake_gguf, b"GGUF").unwrap();

        let mut cfg = ResidentConfigFile::default();
        let registered = register_local_model(MODEL_COHERE2_NANO, &fake_gguf, &mut cfg, dir.path()).unwrap();
        assert_eq!(registered, fake_gguf.canonicalize().unwrap());

        let reloaded = ResidentConfigFile::load(dir.path());
        assert_eq!(reloaded.active_model_id.as_deref(), Some(MODEL_COHERE2_NANO));
        assert_eq!(count_installed_asr_models(&models_dir, &reloaded), 1);

        // Cannot delete active model.
        assert!(remove_model(MODEL_COHERE2_NANO, &models_dir, &mut cfg, dir.path()).is_err());

        // Switching active allows unregistering/deleting.
        cfg.active_model_id = Some(MODEL_COHERE2_2B.to_string());
        remove_model(MODEL_COHERE2_NANO, &models_dir, &mut cfg, dir.path()).unwrap();
        assert!(!fake_gguf.exists());
    }
}
