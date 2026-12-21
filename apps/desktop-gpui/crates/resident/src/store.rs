//! Crash-safe history store wrapping `starling_dictation::store_v2::StoreV2`:
//!
//! - Reconciles torn journals and interrupted compression on startup.
//! - Persists completed takes via journal adoption (or sealed staging write)
//!   plus lossless FLAC compression.
//! - Stores immutable `Raw`, deterministic `Polish`, and optional `Enhanced`
//!   revisions non-destructively in SQLite `documents` / `revisions`.
//! - Serves `list_history`, `get_take`, `load_audio` (for "Process Again"),
//!   and `delete_take` with normalized waveform peaks.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use serde::{Deserialize, Serialize};
use starling_dictation::audio::STARLING_SAMPLE_RATE;
use starling_dictation::recorder::JournalReport;
use starling_dictation::store_v2::{
    AttemptRecord, AudioAtRest, CaptureListing, CaptureStatus, CommitMark, CompressionOutcome,
    ListedCapture, RevisionRow, StoreV2, TakeMeta,
};

use crate::cleanup::CleanupOutput;
use crate::protocol::{CleanupTier, HistoryTakeDto, TakeVersionDto};

const PEAKS_BUCKETS: usize = 48;

/// Metadata embedded inside `revisions.sources_json` for UI fidelity.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RevisionMeta {
    tier: CleanupTier,
    model_id: Option<String>,
    mode: Option<String>,
    fallback_reason: Option<String>,
    created_utc: Option<String>,
}

/// Thread-safe resident persistence over `StoreV2`.
pub struct ResidentStore {
    root: PathBuf,
    journals_dir: PathBuf,
    inner: Mutex<StoreV2>,
}

impl ResidentStore {
    /// Opens `<data_dir>/store_v2`, ensures `<data_dir>/journals`, and runs
    /// crash reconciliation + interrupted-journal recovery.
    pub fn open(data_dir: &Path) -> Result<Self, String> {
        let root = data_dir.join("store_v2");
        let journals_dir = data_dir.join("journals");
        std::fs::create_dir_all(&journals_dir)
            .map_err(|e| format!("failed to create journals dir {}: {e}", journals_dir.display()))?;
        let mut store = StoreV2::open(&root)
            .map_err(|e| format!("failed to open store_v2 at {}: {e}", root.display()))?;
        if let Err(err) = store.reconcile() {
            log::warn!("store_v2 reconcile warning: {err}");
        }
        if let Err(err) = store.recover_capture_journals(&journals_dir) {
            log::warn!("store_v2 journal recovery warning: {err}");
        }
        Ok(Self {
            root,
            journals_dir,
            inner: Mutex::new(store),
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn journals_dir(&self) -> &Path {
        &self.journals_dir
    }

    /// Persists a completed take's audio (adopting its fsynced capture journal
    /// when available, otherwise staging/sealing PCM), writes its recognition
    /// attempt and non-destructive `Raw`/`Polish`/`Enhanced` revisions, and
    /// optionally compresses the at-rest journal to lossless FLAC.
    #[allow(clippy::too_many_arguments)]
    pub fn save_take(
        &self,
        journal: Option<&JournalReport>,
        pcm_16k: &[f32],
        sample_rate: u32,
        model_id: &str,
        backend: &str,
        mode: &str,
        cleanup: &CleanupOutput,
        compress_to_flac: bool,
    ) -> Result<HistoryTakeDto, String> {
        let mut store = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let capture = if let Some(jr) = journal.filter(|j| j.path.exists() && j.acknowledged_samples > 0) {
            let rec = store
                .adopt_journal(&jr.path, None)
                .map_err(|e| format!("failed to adopt journal {}: {e}", jr.path.display()))?;
            jr.liveness.release();
            rec
        } else {
            let mut take = store
                .begin_take_at_rate(sample_rate.max(1), TakeMeta::for_device("starlingd"))
                .map_err(|e| format!("failed to begin take: {e}"))?;
            take.append_and_seal(pcm_16k)
                .map_err(|e| format!("failed to seal take audio: {e}"))?;
            let finalized = take
                .finalize()
                .map_err(|e| format!("failed to finalize take: {e}"))?;
            let committed = finalized
                .commit_marked(&mut store, CommitMark::Complete)
                .map_err(|e| format!("failed to commit take: {e}"))?;
            committed.record
        };

        let capture_id = capture.id.clone();
        let attempt = AttemptRecord {
            id: format!("{capture_id}#a:{}", uuid::Uuid::new_v4().simple()),
            capture_id: capture_id.clone(),
            backend: backend.to_string(),
            model_hash: Some(model_id.to_string()),
            language: None,
            options_json: Some(
                serde_json::json!({
                    "mode": mode,
                    "tier": cleanup.used_tier.as_str(),
                    "fallbackReason": cleanup.fallback_reason,
                })
                .to_string(),
            ),
            text: cleanup.raw_text.clone(),
            partial_or_final: "final".to_string(),
            status: "completed".to_string(),
            timing_json: None,
            extra_json: None,
            created_utc: None,
        };
        store
            .insert_attempt(&attempt)
            .map_err(|e| format!("failed to record attempt: {e}"))?;

        write_cleanup_revisions(&store, &capture_id, model_id, mode, cleanup, 1)?;

        if compress_to_flac {
            if let Err(err) = store.compress_audio(&capture_id) {
                log::warn!("FLAC compression failed for {capture_id}: {err}");
            }
        }

        let audio_format = audio_format_label(&store, &capture_id);
        let dto = build_history_dto(&store, &capture, audio_format, Vec::new(), Some(pcm_16k));
        Ok(dto)
    }

    /// Compresses a stored capture's `.sj` journal into lossless `.flac`.
    pub fn compress_to_flac(&self, capture_id: &str) -> Result<bool, String> {
        let mut store = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        match store
            .compress_audio(capture_id)
            .map_err(|e| format!("FLAC compress failed: {e}"))?
        {
            CompressionOutcome::Compressed { .. } => Ok(true),
            CompressionOutcome::Skipped(_) => Ok(false),
        }
    }

    /// Loads stored PCM audio (from FLAC or journal) resampled to 16 kHz for
    /// "Process Again" re-transcription.
    pub fn load_audio_16k(&self, capture_id: &str) -> Result<Vec<f32>, String> {
        let store = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let audio = store
            .load_audio(capture_id)
            .map_err(|e| format!("failed to load audio for {capture_id}: {e}"))?;
        crate::capture::to_16k_mono(&audio.samples, audio.sample_rate)
    }

    /// Appends a new non-destructive attempt + revision(s) for "Process Again".
    pub fn record_reprocess(
        &self,
        capture_id: &str,
        model_id: &str,
        backend: &str,
        mode: &str,
        cleanup: &CleanupOutput,
    ) -> Result<HistoryTakeDto, String> {
        let mut store = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let capture = store
            .get_capture(capture_id)
            .map_err(|e| format!("store error: {e}"))?
            .ok_or_else(|| format!("take {capture_id} not found"))?;

        let attempt = AttemptRecord {
            id: format!("{capture_id}#a:{}", uuid::Uuid::new_v4().simple()),
            capture_id: capture_id.to_string(),
            backend: backend.to_string(),
            model_hash: Some(model_id.to_string()),
            language: None,
            options_json: Some(
                serde_json::json!({
                    "mode": mode,
                    "tier": cleanup.used_tier.as_str(),
                    "fallbackReason": cleanup.fallback_reason,
                    "reprocess": true,
                })
                .to_string(),
            ),
            text: cleanup.raw_text.clone(),
            partial_or_final: "final".to_string(),
            status: "completed".to_string(),
            timing_json: None,
            extra_json: None,
            created_utc: None,
        };
        store
            .insert_attempt(&attempt)
            .map_err(|e| format!("failed to record reprocess attempt: {e}"))?;

        let next_rev = store
            .get_document(capture_id)
            .ok()
            .flatten()
            .map(|d| d.head_revision + 1)
            .unwrap_or(1);
        write_cleanup_revisions(&store, capture_id, model_id, mode, cleanup, next_rev)?;

        let audio_format = audio_format_label(&store, capture_id);
        let pcm = store.load_audio(capture_id).ok().map(|a| a.samples);
        Ok(build_history_dto(
            &store,
            &capture,
            audio_format,
            Vec::new(),
            pcm.as_deref(),
        ))
    }

    /// Lists paginated history takes newest-first.
    pub fn list_history(&self, offset: usize, limit: usize) -> Result<(Vec<HistoryTakeDto>, usize), String> {
        let store = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let page = store
            .list_records(offset, limit.clamp(1, 200))
            .map_err(|e| format!("failed to list history: {e}"))?;
        let mut takes = Vec::with_capacity(page.records.len());
        for item in page.records {
            if let ListedCapture::Capture(CaptureListing {
                record,
                problems,
                audio,
            }) = item
            {
                let fmt = audio_at_rest_name(&audio);
                let pcm = store.load_audio(&record.id).ok().map(|a| a.samples);
                takes.push(build_history_dto(&store, &record, fmt, problems, pcm.as_deref()));
            }
        }
        Ok((takes, page.total))
    }

    /// Reads a single take by capture id.
    pub fn get_take(&self, capture_id: &str) -> Result<HistoryTakeDto, String> {
        let store = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let record = store
            .get_capture(capture_id)
            .map_err(|e| format!("store error: {e}"))?
            .ok_or_else(|| format!("take {capture_id} not found"))?;
        let fmt = audio_format_label(&store, capture_id);
        let pcm = store.load_audio(capture_id).ok().map(|a| a.samples);
        Ok(build_history_dto(&store, &record, fmt, Vec::new(), pcm.as_deref()))
    }

    /// Deletes a take from `store_v2` (quarantining its audio per retention policy).
    pub fn delete_take(&self, capture_id: &str) -> Result<(), String> {
        let mut store = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        store
            .delete_capture(capture_id)
            .map_err(|e| format!("failed to delete take {capture_id}: {e}"))
    }

    /// Quick health summary for `check --json`.
    pub fn health_summary(&self) -> (bool, String) {
        let store = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        match store.list_records(0, 1) {
            Ok(page) => (
                true,
                format!(
                    "store_v2 ready at {} ({} takes recorded)",
                    self.root.display(),
                    page.total
                ),
            ),
            Err(err) => (false, format!("store_v2 error: {err}")),
        }
    }
}

fn write_cleanup_revisions(
    store: &StoreV2,
    capture_id: &str,
    model_id: &str,
    mode: &str,
    cleanup: &CleanupOutput,
    base_rev: u64,
) -> Result<(), String> {
    let raw_meta = RevisionMeta {
        tier: CleanupTier::Raw,
        model_id: Some(model_id.to_string()),
        mode: Some(mode.to_string()),
        fallback_reason: None,
        created_utc: None,
    };
    let mut rows = vec![RevisionRow {
        rev_id: format!("{capture_id}#r:raw-{base_rev}"),
        doc_id: capture_id.to_string(),
        base_revision: (base_rev > 1).then_some(base_rev - 1),
        sources_json: serde_json::to_string(&raw_meta).ok(),
        text: cleanup.raw_text.clone(),
        status: "final".to_string(),
        provenance: Some(format!("engine:{model_id}")),
        disposition: Some(if cleanup.used_tier == CleanupTier::Raw {
            "committed".to_string()
        } else {
            "preserved".to_string()
        }),
    }];
    let mut rev_num = base_rev;
    if cleanup.used_tier == CleanupTier::Polish || cleanup.polish_text != cleanup.raw_text {
        rev_num += 1;
        let meta = RevisionMeta {
            tier: CleanupTier::Polish,
            model_id: Some(model_id.to_string()),
            mode: Some(mode.to_string()),
            fallback_reason: (cleanup.requested_tier == CleanupTier::Enhanced
                && cleanup.used_tier == CleanupTier::Polish)
                .then(|| cleanup.fallback_reason.clone())
                .flatten(),
            created_utc: None,
        };
        rows.push(RevisionRow {
            rev_id: format!("{capture_id}#r:polish-{rev_num}"),
            doc_id: capture_id.to_string(),
            base_revision: Some(base_rev),
            sources_json: serde_json::to_string(&meta).ok(),
            text: cleanup.polish_text.clone(),
            status: "final".to_string(),
            provenance: Some("cleanup:polish".to_string()),
            disposition: Some(if cleanup.used_tier == CleanupTier::Polish {
                "committed".to_string()
            } else {
                "preserved".to_string()
            }),
        });
    }
    if let Some(enhanced) = &cleanup.enhanced_text {
        rev_num += 1;
        let meta = RevisionMeta {
            tier: CleanupTier::Enhanced,
            model_id: Some(model_id.to_string()),
            mode: Some(mode.to_string()),
            fallback_reason: None,
            created_utc: None,
        };
        rows.push(RevisionRow {
            rev_id: format!("{capture_id}#r:enhanced-{rev_num}"),
            doc_id: capture_id.to_string(),
            base_revision: Some(rev_num - 1),
            sources_json: serde_json::to_string(&meta).ok(),
            text: enhanced.clone(),
            status: "final".to_string(),
            provenance: Some("cleanup:enhanced".to_string()),
            disposition: Some("committed".to_string()),
        });
    }

    let head = rows.pop().expect("at least raw revision");
    store
        .commit_document_head_with(capture_id, rev_num, 0, &head, &rows)
        .map_err(|e| format!("failed to commit revisions for {capture_id}: {e}"))
}

fn audio_format_label(store: &StoreV2, capture_id: &str) -> String {
    store
        .audio_at_rest(capture_id)
        .ok()
        .map(|a| audio_at_rest_name(&a))
        .unwrap_or_else(|| "missing".to_string())
}

fn audio_at_rest_name(audio: &AudioAtRest) -> String {
    match audio {
        AudioAtRest::Flac => "flac".to_string(),
        AudioAtRest::Journal => "journal".to_string(),
        AudioAtRest::Retired { .. } => "retired".to_string(),
        AudioAtRest::Missing => "missing".to_string(),
    }
}

fn capture_status_name(status: CaptureStatus) -> &'static str {
    match status {
        CaptureStatus::Complete => "complete",
        CaptureStatus::Interrupted => "interrupted",
    }
}

fn build_history_dto(
    store: &StoreV2,
    record: &starling_dictation::store_v2::CaptureRecord,
    audio_format: String,
    problems: Vec<String>,
    pcm: Option<&[f32]>,
) -> HistoryTakeDto {
    let attempts = store.attempts_for(&record.id).unwrap_or_default();
    let raw_text = attempts
        .iter()
        .rev()
        .find(|a| a.is_final_transcript())
        .map(|a| a.text.clone())
        .unwrap_or_default();
    let versions = store
        .get_document(&record.id)
        .ok()
        .flatten()
        .map(|doc| {
            doc.revisions
                .into_iter()
                .map(|r| {
                    let meta: Option<RevisionMeta> = r
                        .sources_json
                        .as_deref()
                        .and_then(|s| serde_json::from_str(s).ok());
                    TakeVersionDto {
                        rev_id: r.rev_id,
                        text: r.text,
                        model_id: meta.as_ref().and_then(|m| m.model_id.clone()),
                        mode: meta.as_ref().and_then(|m| m.mode.clone()),
                        tier: meta.as_ref().map(|m| m.tier).unwrap_or(CleanupTier::Raw),
                        fallback_reason: meta.as_ref().and_then(|m| m.fallback_reason.clone()),
                        created_utc: meta.as_ref().and_then(|m| m.created_utc.clone()),
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    let sr = record.actual_rate.max(STARLING_SAMPLE_RATE);
    let duration_ms = ((record.frame_count as f64 / f64::from(sr)) * 1000.0).round() as u64;
    let peaks = pcm.map(|s| compute_peaks(s, PEAKS_BUCKETS)).unwrap_or_default();

    HistoryTakeDto {
        id: record.id.clone(),
        created_utc: record.created_utc.clone(),
        duration_ms,
        sample_rate: record.actual_rate,
        status: capture_status_name(record.status).to_string(),
        audio_format,
        raw_text,
        versions,
        peaks,
        problems,
    }
}

/// Computes normalized `0..=1` peak amplitudes across `buckets` bins for UI waveforms.
pub fn compute_peaks(samples: &[f32], buckets: usize) -> Vec<f32> {
    if samples.is_empty() || buckets == 0 {
        return Vec::new();
    }
    let count = buckets.min(samples.len());
    let step = samples.len() / count;
    let mut peaks = Vec::with_capacity(count);
    for i in 0..count {
        let start = i * step;
        let end = if i + 1 == count {
            samples.len()
        } else {
            (start + step).min(samples.len())
        };
        let peak = samples[start..end]
            .iter()
            .filter(|s| s.is_finite())
            .fold(0.0f32, |acc, &s| acc.max(s.abs()));
        peaks.push(peak.clamp(0.0, 1.0));
    }
    peaks
}
