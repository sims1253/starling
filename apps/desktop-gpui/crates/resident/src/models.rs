//! Pure-Rust engine model catalog, local checkpoint installation, and
//! persisted resident preferences (zero GGML sidecar).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use starling_engine::backend::weight_cache::cache_files;
use starling_engine::BackendKind;

use crate::download::RemoteFile;
use crate::protocol::{
    CleanupTier, DictationMode, DictionaryEntryDto, ModelInfoDto, ModelInstallDto,
};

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
    /// Languages the model has a prompt token for.
    pub languages: &'static [&'static str],
    /// Pinned files that make up a complete checkpoint, in download order.
    /// The last one completes it: [`resolve_model_path`] must not accept the
    /// checkpoint before that file is in place. Empty when nothing is published.
    pub download: &'static [RemoteFile],
    /// HuggingFace cache directory name for zero-copy local discovery.
    pub hf_cache_repo: Option<&'static str>,
}

const COHERE2_LANGUAGES: &[&str] = &[
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

/// Pins one file of the upstream Cohere 2.0 2B snapshot.
macro_rules! cohere2_2b_file {
    ($path:literal, $size:literal, $sha256:literal) => {
        RemoteFile {
            url: concat!(
                "https://huggingface.co/CohereLabs/cohere-transcribe-2.0/resolve/",
                "e7a14c47621a0b2f905fe22e42f601ac0e218201/",
                $path
            ),
            path: concat!("cohere2-2b/", $path),
            size_bytes: $size,
            sha256: $sha256,
        }
    };
}

/// The quantized checkpoint the Android app ships too.
const COHERE2_NANO_FILES: &[RemoteFile] = &[RemoteFile {
    url: concat!(
        "https://huggingface.co/scholzmx/cohere-transcribe-2.0-nano-gguf/resolve/",
        "b905fd1bb513a8b8951c99b597c8cdf9cac30f7a/cohere2-nano-q4pw-q8.gguf"
    ),
    path: "cohere2-nano.gguf",
    size_bytes: 388_675_104,
    sha256: "8a785d0d35a7bce69b765dbe2653b75d104657df04fd4d8f85bef5b8f91fca13",
}];

const COHERE2_2B_FILES: &[RemoteFile] = &[
    cohere2_2b_file!(
        "config.json",
        1_938,
        "ef82fbeab78cb16d616784ca68a0b718c1fefde75bb22de1703fb7a9fa006a68"
    ),
    cohere2_2b_file!(
        "processor_config.json",
        1_187,
        "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773"
    ),
    cohere2_2b_file!(
        "generation_config.json",
        250,
        "66f1c7bee7c16a0ec29b660a9c178693aa3aebc527b5b49491eae5485f947bf4"
    ),
    cohere2_2b_file!(
        "tokenizer.json",
        1_816_684,
        "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"
    ),
    cohere2_2b_file!(
        "alignment_tokenizer/tokenizer.json",
        1_639_617,
        "f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587"
    ),
    cohere2_2b_file!(
        "model.safetensors",
        4_294_823_566,
        "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30"
    ),
];

/// Built-in catalog of pure-Rust models (no GGML sidecar binaries).
pub fn builtin_catalog() -> Vec<EngineModelEntry> {
    vec![
        EngineModelEntry {
            id: MODEL_COHERE2_NANO,
            label: "Cohere 2.0-nano 450M",
            family: "cohere2",
            note: "Light · everyday dictation (pure-Rust CubeCL / SIMD CPU)",
            recommended: true,
            languages: COHERE2_LANGUAGES,
            download: COHERE2_NANO_FILES,
            hf_cache_repo: Some("models--CohereLabs--cohere-transcribe-2.0-nano"),
        },
        EngineModelEntry {
            id: MODEL_COHERE2_2B,
            label: "Cohere 2.0 2B",
            family: "cohere2",
            note: "Heavy · highest accuracy (pure-Rust CubeCL / SIMD CPU)",
            recommended: false,
            languages: COHERE2_LANGUAGES,
            download: COHERE2_2B_FILES,
            hf_cache_repo: Some("models--CohereLabs--cohere-transcribe-2.0"),
        },
        EngineModelEntry {
            id: MODEL_SILERO_VAD,
            label: "Silero VAD v5",
            family: "silero-vad",
            note: "Pure-Rust voice activity detection (zero ONNX Runtime)",
            recommended: true,
            languages: &[],
            download: &[],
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

/// User-selected compute backend or specific device preference persisted across restarts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum BackendPreference {
    #[default]
    Auto,
    CubeclWgpu,
    CubeclVulkan,
    CubeclMetal,
    CubeclCuda,
    CubeclRocm,
    CpuSimd,
    /// A specific enumerated device selector such as `"cubecl-wgpu:discrete:0"`,
    /// `"cubecl-wgpu:integrated:0"`, or `"cubecl-cuda:0"`.
    Device(String),
}

impl BackendPreference {
    pub fn parse(raw: &str) -> Option<Self> {
        let norm = raw.trim().to_ascii_lowercase().replace('_', "-");
        match norm.as_str() {
            "auto" => Some(Self::Auto),
            "cubecl" | "gpu" | "wgpu" | "cubecl-wgpu" => Some(Self::CubeclWgpu),
            "vulkan" | "cubecl-vulkan" => Some(Self::CubeclVulkan),
            "metal" | "cubecl-metal" => Some(Self::CubeclMetal),
            "cuda" | "cubecl-cuda" => Some(Self::CubeclCuda),
            "rocm" | "cubecl-rocm" => Some(Self::CubeclRocm),
            "cpu" | "cpu-simd" => Some(Self::CpuSimd),
            _ => Self::parse_device_selector(&norm),
        }
    }

    fn parse_device_selector(norm: &str) -> Option<Self> {
        let parts: Vec<&str> = norm.split(':').collect();
        match parts.as_slice() {
            [
                "cubecl-wgpu" | "cubecl-vulkan" | "cubecl-metal",
                "discrete" | "integrated" | "virtual" | "other",
                idx,
            ] if idx.parse::<usize>().is_ok() => Some(Self::Device(norm.to_string())),
            ["cubecl-cuda" | "cubecl-rocm", idx] if idx.parse::<usize>().is_ok() => {
                Some(Self::Device(norm.to_string()))
            }
            _ => None,
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::Auto => "auto",
            Self::CubeclWgpu => "cubecl-wgpu",
            Self::CubeclVulkan => "cubecl-vulkan",
            Self::CubeclMetal => "cubecl-metal",
            Self::CubeclCuda => "cubecl-cuda",
            Self::CubeclRocm => "cubecl-rocm",
            Self::CpuSimd => "cpu-simd",
            Self::Device(id) => id.as_str(),
        }
    }

    pub fn is_auto(&self) -> bool {
        matches!(self, Self::Auto)
    }

    pub fn is_cpu(&self) -> bool {
        matches!(self, Self::CpuSimd)
    }

    pub fn to_backend_kind(&self) -> Option<BackendKind> {
        match self {
            Self::Auto => None,
            Self::CubeclWgpu => Some(BackendKind::CubeclWgpu),
            Self::CubeclVulkan => Some(BackendKind::CubeclVulkan),
            Self::CubeclMetal => Some(BackendKind::CubeclMetal),
            Self::CubeclCuda => Some(BackendKind::CubeclCuda),
            Self::CubeclRocm => Some(BackendKind::CubeclRocm),
            Self::CpuSimd => Some(BackendKind::CpuSimd),
            Self::Device(id) => match id.split(':').next() {
                Some("cubecl-wgpu") => Some(BackendKind::CubeclWgpu),
                Some("cubecl-vulkan") => Some(BackendKind::CubeclVulkan),
                Some("cubecl-metal") => Some(BackendKind::CubeclMetal),
                Some("cubecl-cuda") => Some(BackendKind::CubeclCuda),
                Some("cubecl-rocm") => Some(BackendKind::CubeclRocm),
                _ => None,
            },
        }
    }
}

impl Serialize for BackendPreference {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for BackendPreference {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::parse(&raw)
            .ok_or_else(|| serde::de::Error::custom(format!("unknown backend preference {raw:?}")))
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
    #[serde(default)]
    pub mode: DictationMode,
    #[serde(default = "default_true")]
    pub pill_enabled: bool,
    #[serde(default = "default_theme")]
    pub pill_theme: String,
    /// Global dictation shortcut, in `starling_platform::Shortcut` notation.
    #[serde(default = "default_hotkey")]
    pub hotkey: String,
    /// The user assigned no key in the desktop's shortcut dialog, so do not
    /// open it again on every start.
    #[serde(default)]
    pub desktop_shortcut_declined: bool,
    /// Preferred microphone (`InputChoice::id`); `None` follows the system default.
    #[serde(default)]
    pub input_device: Option<String>,
    /// Folder that receives a WAV copy of every take kept in history.
    #[serde(default)]
    pub audio_export_dir: Option<PathBuf>,
    /// Spoken language; `None` lets the model detect it.
    #[serde(default = "default_language")]
    pub language: Option<String>,
    /// Days until a take's audio is deleted; `None` keeps it.
    #[serde(default)]
    pub audio_retention_days: Option<u32>,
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

fn default_language() -> Option<String> {
    Some("en".to_string())
}

fn default_hotkey() -> String {
    "Ctrl+Shift+Space".to_string()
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
            mode: DictationMode::Direct,
            pill_enabled: true,
            pill_theme: default_theme(),
            hotkey: default_hotkey(),
            desktop_shortcut_declined: false,
            input_device: None,
            audio_export_dir: None,
            language: default_language(),
            audio_retention_days: None,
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
            // The next save replaces the file, and with it the user's dictionary.
            let kept = data_dir.join("config.unreadable.json");
            log::warn!(
                "failed to parse {}: {err}; using defaults and keeping a copy in {}",
                path.display(),
                kept.display()
            );
            if let Err(err) = std::fs::write(&kept, &bytes) {
                log::warn!("could not write {}: {err}", kept.display());
            }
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

/// The weights file of a checkpoint, which the engine keys its GPU cache by.
fn weights_file(checkpoint: &Path) -> PathBuf {
    if checkpoint.is_dir() {
        checkpoint.join("model.safetensors")
    } else {
        checkpoint.to_path_buf()
    }
}

/// Bytes a checkpoint and its GPU cache occupy.
fn disk_usage(checkpoint: &Path) -> u64 {
    fn collect(path: &Path, files: &mut BTreeSet<PathBuf>) {
        match std::fs::read_dir(path) {
            Ok(entries) => entries.flatten().for_each(|e| collect(&e.path(), files)),
            Err(_) => {
                files.insert(path.to_path_buf());
            }
        }
    }
    // A cache next to the weights is found twice.
    let mut files = BTreeSet::from_iter(cache_files(&weights_file(checkpoint)));
    collect(checkpoint, &mut files);
    files
        .iter()
        .filter_map(|file| Some(std::fs::metadata(file).ok()?.len()))
        .sum()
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
                size_bytes: (!entry.download.is_empty())
                    .then(|| crate::download::total_bytes(entry.download)),
                disk_bytes: installed_path.as_deref().map(disk_usage),
                languages: entry.languages.iter().map(|l| l.to_string()).collect(),
                recommended: entry.recommended,
                download_available: !entry.download.is_empty(),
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

/// Unregisters (and removes if owned under `models_dir`) a model, along with
/// the GPU cache the engine wrote for it, wherever the model itself lives.
/// The selected model may go too, and then stays selected but not installed.
pub fn remove_model(
    model_id: &str,
    models_dir: &Path,
    config: &mut ResidentConfigFile,
    data_dir: &Path,
) -> Result<(), String> {
    let entry = find_catalog_entry(model_id)
        .ok_or_else(|| format!("unknown model id {model_id:?}"))?;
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
    let managed = [
        models_dir.join(entry.id),
        models_dir.join(format!("{}.gguf", entry.id)),
        models_dir.join(format!("{}.safetensors", entry.id)),
    ];
    for path in registered.into_iter().chain(managed) {
        for cache in cache_files(&weights_file(&path)) {
            if let Err(err) = std::fs::remove_file(&cache) {
                log::warn!("could not remove {}: {err}", cache.display());
            }
        }
        remove_managed(&path);
    }
    crate::download::discard(entry.download, models_dir);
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
        assert_eq!(
            BackendPreference::parse("cubecl-wgpu:discrete:0"),
            Some(BackendPreference::Device("cubecl-wgpu:discrete:0".to_string()))
        );
        assert_eq!(
            BackendPreference::parse("cubecl-wgpu:integrated:1"),
            Some(BackendPreference::Device("cubecl-wgpu:integrated:1".to_string()))
        );
        assert_eq!(
            BackendPreference::parse("cubecl-cuda:0"),
            Some(BackendPreference::Device("cubecl-cuda:0".to_string()))
        );
        assert_eq!(BackendPreference::parse("cubecl-wgpu:discrete:abc"), None);
        assert_eq!(BackendPreference::parse("cubecl-wgpu:bogus:0"), None);
        assert_eq!(BackendPreference::parse("bogus"), None);

        let dev = BackendPreference::parse("cubecl-wgpu:discrete:0").unwrap();
        let json = serde_json::to_string(&dev).unwrap();
        assert_eq!(json, "\"cubecl-wgpu:discrete:0\"");
        let parsed: BackendPreference = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, dev);
    }

    #[test]
    fn a_partial_download_never_counts_as_installed() {
        for entry in builtin_catalog().iter().filter(|e| !e.download.is_empty()) {
            let dir = tempfile::tempdir().unwrap();
            // Ignore any checkpoint in this machine's HuggingFace cache.
            let entry = EngineModelEntry {
                hf_cache_repo: None,
                ..entry.clone()
            };
            let config = ResidentConfigFile::default();
            for (i, file) in entry.download.iter().enumerate() {
                assert_eq!(file.sha256.len(), 64);
                let path = dir.path().join(file.path);
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(path, b"x").unwrap();
                assert_eq!(
                    resolve_model_path(&entry, dir.path(), &config).is_some(),
                    i + 1 == entry.download.len(),
                    "{} after {}",
                    entry.id,
                    file.path
                );
            }
        }
    }

    #[test]
    fn config_persists_and_an_unreadable_one_is_kept() {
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

        // The selected model can go too: it may be the only one.
        remove_model(MODEL_COHERE2_NANO, &models_dir, &mut cfg, dir.path()).unwrap();
        assert!(!fake_gguf.exists());

        std::fs::write(dir.path().join("config.json"), b"{\"mode\":\"Notes\"}").unwrap();
        ResidentConfigFile::load(dir.path()).save(dir.path()).unwrap();
        let kept = std::fs::read(dir.path().join("config.unreadable.json")).unwrap();
        assert_eq!(kept, b"{\"mode\":\"Notes\"}");
    }

    #[test]
    fn a_gpu_cache_counts_toward_a_model_and_goes_with_it() {
        let dir = tempfile::tempdir().unwrap();
        let models_dir = dir.path().join("models");
        let snapshot = models_dir.join(MODEL_COHERE2_2B);
        std::fs::create_dir_all(&snapshot).unwrap();
        for file in ["config.json", "processor_config.json", "tokenizer.json", "model.safetensors"] {
            std::fs::write(snapshot.join(file), b"12345").unwrap();
        }
        std::fs::write(snapshot.join("model.safetensors.p0-c7.wcache"), [0; 100]).unwrap();
        // A checkpoint the user keeps elsewhere: only the cache is Starling's.
        let external = dir.path().join("my.gguf");
        std::fs::write(&external, b"GGUF").unwrap();
        let external_cache = dir.path().join("my.gguf.p0-c7.wcache");
        std::fs::write(&external_cache, [0; 100]).unwrap();

        let mut cfg = ResidentConfigFile {
            active_model_id: None,
            ..Default::default()
        };
        register_local_model(MODEL_COHERE2_NANO, &external, &mut cfg, dir.path()).unwrap();
        let sizes: Vec<_> = list_model_dtos(&models_dir, &cfg, None)
            .iter()
            .map(|m| m.disk_bytes)
            .collect();
        assert_eq!(sizes, [Some(104), Some(120), None]);

        for id in [MODEL_COHERE2_NANO, MODEL_COHERE2_2B] {
            remove_model(id, &models_dir, &mut cfg, dir.path()).unwrap();
        }
        assert!(external.exists() && !external_cache.exists() && !snapshot.exists());
    }
}
