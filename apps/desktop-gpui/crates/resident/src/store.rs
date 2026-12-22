//! Crash-safe history store wrapping `starling_dictation::store_v2::StoreV2`:
//!
//! - Reconciles torn journals and interrupted compression on startup, logging
//!   any recovery outcomes.
//! - Provides explicit cancellation disposition ([`ResidentStore::discard_cancelled_journal`])
//!   so cancelled recordings are never resurrected on restart.
//! - Persists completed takes via healthy journal adoption (or staging write
//!   with `supersedes_journal` on faulted/incomplete journals) with precomputed
//!   waveform peaks stored in `extra_json` so history reads never decode FLAC.
//! - Compresses `.sj` journals to lossless FLAC **outside** the store mutex
//!   ([`ResidentStore::compress_unlocked`]) off the delivery critical path.
//! - Stores immutable `Raw`, deterministic `Polish`, and optional `Enhanced`
//!   revisions non-destructively with the explicitly selected tier as head.
//! - Deletes both the capture and its matching document/revisions atomically
//!   in [`ResidentStore::delete_take`].

use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use serde::{Deserialize, Serialize};
use starling_dictation::audio::STARLING_SAMPLE_RATE;
use starling_dictation::recorder::JournalReport;
use starling_dictation::store_v2::{
    prepare_compression, AttemptRecord, AudioAtRest, CaptureListing, CaptureStatus, ClassLimits,
    CommitMark, CompressionOutcome, ListedCapture, RetentionPolicy, RevisionRow, StoreV2, TakeMeta,
    STANDARD_CLASS,
};

use crate::cleanup::CleanupOutput;
use crate::protocol::{CleanupTier, HistoryTakeDto, TakeVersionDto};

const PEAKS_BUCKETS: usize = 48;
/// Soft JSON byte budget for `ListHistory` pages so replies stay safely under
/// `MAX_FRAME_BYTES` (256 KiB).
const HISTORY_PAGE_BYTE_BUDGET: usize = 192 * 1024;

/// Metadata embedded inside `revisions.sources_json` for UI fidelity.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RevisionMeta {
    tier: CleanupTier,
    model_id: Option<String>,
    mode: Option<String>,
    fallback_reason: Option<String>,
    created_utc: Option<String>,
    #[serde(default)]
    is_head: bool,
}

/// Optional metadata stored inside `captures.extra_json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct CaptureExtra {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    peaks: Vec<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    device_fault: Option<String>,
}

/// Thread-safe resident persistence over `StoreV2`.
pub struct ResidentStore {
    root: PathBuf,
    journals_dir: PathBuf,
    playback_dir: PathBuf,
    inner: Mutex<StoreV2>,
}

impl ResidentStore {
    /// Opens `<data_dir>/store_v2`, ensures `<data_dir>/journals`, and runs
    /// crash reconciliation + interrupted-journal recovery.
    pub fn open(data_dir: &Path) -> Result<Self, String> {
        let root = data_dir.join("store_v2");
        let journals_dir = data_dir.join("journals");
        std::fs::create_dir_all(&journals_dir).map_err(|e| {
            format!("failed to create journals dir {}: {e}", journals_dir.display())
        })?;
        let mut store = StoreV2::open(&root)
            .map_err(|e| format!("failed to open store_v2 at {}: {e}", root.display()))?;
        match store.reconcile() {
            Ok(report) => {
                if report.has_findings() {
                    log::warn!("store_v2 reconcile: {}", report.summary());
                }
            }
            Err(err) => log::warn!("store_v2 reconcile warning: {err}"),
        }
        match store.recover_capture_journals(&journals_dir) {
            Ok(recovery) => {
                if !recovery.recovered.is_empty() || !recovery.failed.is_empty() {
                    log::info!("store_v2 journal recovery: {}", recovery.summary());
                }
            }
            Err(err) => log::warn!("store_v2 journal recovery warning: {err}"),
        }
        let store = Self {
            root,
            journals_dir,
            playback_dir: data_dir.join("playback"),
            inner: Mutex::new(store),
        };
        store.clear_playback(&store.playback_dir);
        Ok(store)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn journals_dir(&self) -> &Path {
        &self.journals_dir
    }

    /// Explicit cancellation disposition: releases liveness and deletes the
    /// live capture journal file so cancelled takes can never reappear after
    /// restart recovery.
    pub fn discard_cancelled_journal(&self, report: Option<&JournalReport>) {
        let Some(jr) = report else {
            return;
        };
        jr.liveness.release();
        if jr.path.exists() {
            match std::fs::remove_file(&jr.path) {
                Ok(()) => {
                    #[cfg(unix)]
                    if let Some(parent) = jr.path.parent() {
                        if let Ok(dir) = std::fs::File::open(parent) {
                            let _ = dir.sync_all();
                        }
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    log::warn!("failed to remove cancelled journal {}: {err}", jr.path.display());
                }
            }
        }
    }

    /// Persists a completed take's audio (adopting a healthy finalized capture
    /// journal, or staging full in-memory PCM with `supersedes_journal` on
    /// faulted/incomplete journals), records its recognition attempt, caches
    /// waveform peaks, and writes non-destructive revisions with the selected
    /// tier as the committed head. Does **not** run FLAC encoding inline so
    /// delivery latency stays minimal.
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
        device_fault: Option<String>,
    ) -> Result<HistoryTakeDto, String> {
        let peaks = compute_peaks(pcm_16k, PEAKS_BUCKETS);
        let extra = CaptureExtra {
            peaks: peaks.clone(),
            device_fault: device_fault.clone(),
        };
        let extra_json = serde_json::to_string(&extra).ok();

        let mut store = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        let healthy_journal = journal.filter(|j| {
            j.path.exists() && ((j.finalized && j.fault.is_none()) || pcm_16k.is_empty())
        });

        let mut capture = if let Some(jr) = healthy_journal {
            match store.adopt_journal(&jr.path, None) {
                Ok(rec) => {
                    jr.liveness.release();
                    rec
                }
                Err(err) => {
                    log::warn!(
                        "journal adoption failed for {} ({err}); falling back to staging commit",
                        jr.path.display()
                    );
                    let rec = commit_staged_pcm(
                        &mut store,
                        pcm_16k,
                        sample_rate,
                        extra_json.clone(),
                        Some(jr.id.clone()),
                        device_fault.as_deref(),
                    )?;
                    jr.liveness.release();
                    let _ = std::fs::remove_file(&jr.path);
                    rec
                }
            }
        } else {
            let supersedes = journal.map(|j| j.id.clone());
            let rec = commit_staged_pcm(
                &mut store,
                pcm_16k,
                sample_rate,
                extra_json.clone(),
                supersedes,
                device_fault.as_deref(),
            )?;
            if let Some(jr) = journal {
                jr.liveness.release();
                let _ = std::fs::remove_file(&jr.path);
            }
            rec
        };

        // Ensure cached waveform peaks are present on adopted captures too.
        if capture.extra_json.is_none() {
            capture.extra_json = extra_json.clone();
        }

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
            extra_json: extra_json.clone(),
            created_utc: None,
        };
        store
            .insert_attempt(&attempt)
            .map_err(|e| format!("failed to record attempt: {e}"))?;

        write_cleanup_revisions(&store, &capture_id, model_id, mode, cleanup, 1)?;

        let audio_format = audio_format_label(&store, &capture_id);
        let dto = build_history_dto(&store, &capture, audio_format, Vec::new(), Some(&peaks));
        Ok(dto)
    }

    /// Compresses a stored capture's `.sj` journal into verified lossless FLAC
    /// **without** holding `self.inner` during encoding.
    pub fn compress_unlocked(&self, capture_id: &str) -> Result<bool, String> {
        let job = {
            let store = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            store
                .compression_candidates(usize::MAX)
                .map_err(|e| format!("compression scan failed: {e}"))?
                .into_iter()
                .find(|j| j.id == capture_id)
        };
        let Some(job) = job else {
            return Ok(false);
        };
        let prepared = prepare_compression(&job)
            .map_err(|e| format!("FLAC encode failed for {capture_id}: {e}"))?;
        let mut store = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        match store
            .commit_compression(prepared)
            .map_err(|e| format!("FLAC commit failed for {capture_id}: {e}"))?
        {
            CompressionOutcome::Compressed { .. } => Ok(true),
            CompressionOutcome::Skipped(_) => Ok(false),
        }
    }

    /// Loads stored PCM audio (from FLAC or journal) resampled to 16 kHz for
    /// "Process Again" re-transcription.
    pub fn load_audio_16k(&self, capture_id: &str) -> Result<Vec<f32>, String> {
        let audio = {
            let store = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            store
                .load_audio(capture_id)
                .map_err(|e| format!("failed to load audio for {capture_id}: {e}"))?
        };
        crate::capture::to_16k_mono(&audio.samples, audio.sample_rate)
    }

    /// Writes a take's audio to a new file, which the caller reads and removes.
    /// Files left behind go with the take, or at the next start.
    pub fn playback_wav(&self, capture_id: &str) -> Result<PathBuf, String> {
        let wav = self.wav(capture_id)?;
        let dir = self.playback_dir.join(file_part(capture_id));
        let path = dir.join(format!("{}.wav", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir)
            .and_then(|()| std::fs::write(&path, wav))
            .map_err(|e| format!("could not write {}: {e}", path.display()))?;
        Ok(path)
    }

    fn wav(&self, capture_id: &str) -> Result<Vec<u8>, String> {
        let samples = self.load_audio_16k(capture_id)?;
        starling_dictation::audio::encode_wav_16k_parts(&samples, 16_000, 1)
            .map_err(|e| e.to_string())
    }

    fn clear_playback(&self, dir: &Path) {
        if let Err(err) = std::fs::remove_dir_all(dir) {
            if err.kind() != std::io::ErrorKind::NotFound {
                log::warn!("could not clear {}: {err}", dir.display());
            }
        }
    }

    /// Writes a take's audio to `dir` as a 16 kHz mono PCM16 WAV named after
    /// its UTC start time. The file appears under its final name only when
    /// complete.
    pub fn export_wav(&self, capture_id: &str, dir: &Path) -> Result<PathBuf, String> {
        let created_utc = {
            let store = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            store
                .get_capture(capture_id)
                .map_err(|e| format!("store error: {e}"))?
                .ok_or_else(|| format!("take {capture_id} not found"))?
                .created_utc
        };
        let wav = self.wav(capture_id)?;
        // Colons are not allowed in Windows file names.
        let stamp = created_utc.replace(':', "-");
        let short_id: String = file_part(capture_id).chars().take(8).collect();
        let path = dir.join(format!("starling-{stamp}-{short_id}.wav"));
        let partial = path.with_extension("wav.partial");
        std::fs::write(&partial, wav)
            .and_then(|()| std::fs::rename(&partial, &path))
            .map_err(|e| {
                let _ = std::fs::remove_file(&partial);
                format!("could not write {}: {e}", path.display())
            })?;
        Ok(path)
    }

    /// Appends a new non-destructive attempt + revision(s) for "Process Again".
    /// Preserves the original first attempt's `raw_text`.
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
        Ok(build_history_dto(&store, &capture, audio_format, Vec::new(), None))
    }

    /// Lists paginated history takes newest-first, enforcing a serialized byte
    /// budget so responses stay safely under `MAX_FRAME_BYTES`. Never decodes
    /// FLAC audio while listing.
    pub fn list_history(
        &self,
        offset: usize,
        limit: usize,
    ) -> Result<(Vec<HistoryTakeDto>, usize), String> {
        let store = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        if limit == 0 {
            let page = store
                .list_records(0, 1)
                .map_err(|e| format!("failed to count history: {e}"))?;
            return Ok((Vec::new(), page.total));
        }
        let page = store
            .list_records(offset, limit.min(200))
            .map_err(|e| format!("failed to list history: {e}"))?;
        let mut takes = Vec::with_capacity(page.records.len());
        let mut budget_used = 0usize;
        for item in page.records {
            if let ListedCapture::Capture(CaptureListing {
                record,
                problems,
                audio,
            }) = item
            {
                let fmt = audio_at_rest_name(&audio);
                let dto = build_history_dto(&store, &record, fmt, problems, None);
                let est = serde_json::to_vec(&dto).map(|v| v.len()).unwrap_or(0);
                if !takes.is_empty() && budget_used + est > HISTORY_PAGE_BYTE_BUDGET {
                    break;
                }
                budget_used += est;
                takes.push(dto);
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
        Ok(build_history_dto(&store, &record, fmt, Vec::new(), None))
    }

    /// Deletes a take AND its associated document/revisions so deleted
    /// transcripts never survive in SQLite.
    pub fn delete_take(&self, capture_id: &str) -> Result<(), String> {
        self.clear_playback(&self.playback_dir.join(file_part(capture_id)));
        let mut store = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        store
            .delete_document(capture_id)
            .map_err(|e| format!("failed to delete revisions for {capture_id}: {e}"))?;
        store
            .delete_capture(capture_id)
            .map_err(|e| format!("failed to delete take {capture_id}: {e}"))
    }

    /// Erases the audio of deleted takes and, with `max_age_days`, the audio
    /// of older transcribed ones. Transcripts stay. Stops early when `busy`, so
    /// that a take being recorded never waits for it. Returns whether the
    /// audio of any listed take went.
    pub fn upkeep(
        &self,
        max_age_days: Option<u32>,
        busy: impl Fn() -> bool,
    ) -> Result<bool, String> {
        let mut store = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        store
            .sweep_retention_until(&busy)
            .map_err(|e| format!("failed to erase deleted audio: {e}"))?;
        let policy = RetentionPolicy {
            limits: [(
                STANDARD_CLASS.to_string(),
                ClassLimits {
                    max_age_days,
                    max_total_bytes: None,
                },
            )]
            .into(),
            // Every take has its own transcript document.
            include_referenced: true,
            ..Default::default()
        };
        store
            .apply_retention_policy_now(|| &policy, busy)
            .map(|report| !report.retired.is_empty())
            .map_err(|e| format!("failed to erase old audio: {e}"))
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

fn commit_staged_pcm(
    store: &mut StoreV2,
    pcm_16k: &[f32],
    sample_rate: u32,
    extra_json: Option<String>,
    supersedes_journal: Option<String>,
    device_fault: Option<&str>,
) -> Result<starling_dictation::store_v2::CaptureRecord, String> {
    let mut meta = TakeMeta::for_device("starlingd");
    meta.extra_json = extra_json;
    meta.supersedes_journal = supersedes_journal;
    let mut take = store
        .begin_take_at_rate(sample_rate.max(1), meta)
        .map_err(|e| format!("failed to begin take: {e}"))?;
    let take_id = take.id().to_string();
    if let Err(err) = take.append_and_seal(pcm_16k) {
        let _ = store.discard_staging(&take_id);
        return Err(format!("failed to seal take audio: {err}"));
    }
    let finalized = match take.finalize() {
        Ok(f) => f,
        Err(err) => {
            let _ = store.discard_staging(&take_id);
            return Err(format!("failed to finalize take: {err}"));
        }
    };
    let mark = match device_fault {
        Some(note) => CommitMark::Interrupted {
            note: note.to_string(),
        },
        None => CommitMark::Complete,
    };
    let committed = finalized
        .commit_marked(store, mark)
        .map_err(|e| format!("failed to commit take: {e}"))?;
    Ok(committed.record)
}

fn write_cleanup_revisions(
    store: &StoreV2,
    capture_id: &str,
    model_id: &str,
    mode: &str,
    cleanup: &CleanupOutput,
    base_rev: u64,
) -> Result<(), String> {
    let mut entries: Vec<(CleanupTier, RevisionRow)> = Vec::new();
    let mut rev_num = base_rev;

    let raw_is_head = cleanup.used_tier == CleanupTier::Raw;
    entries.push((
        CleanupTier::Raw,
        RevisionRow {
            rev_id: format!("{capture_id}#r:raw-{rev_num}"),
            doc_id: capture_id.to_string(),
            base_revision: (base_rev > 1).then_some(base_rev - 1),
            sources_json: serde_json::to_string(&RevisionMeta {
                tier: CleanupTier::Raw,
                model_id: Some(model_id.to_string()),
                mode: Some(mode.to_string()),
                fallback_reason: None,
                created_utc: None,
                is_head: raw_is_head,
            })
            .ok(),
            text: cleanup.raw_text.clone(),
            status: "final".to_string(),
            provenance: Some(format!("engine:{model_id}")),
            disposition: Some(if raw_is_head { "committed" } else { "preserved" }.to_string()),
        },
    ));

    if cleanup.used_tier == CleanupTier::Polish || cleanup.polish_text != cleanup.raw_text {
        rev_num += 1;
        let is_head = cleanup.used_tier == CleanupTier::Polish;
        entries.push((
            CleanupTier::Polish,
            RevisionRow {
                rev_id: format!("{capture_id}#r:polish-{rev_num}"),
                doc_id: capture_id.to_string(),
                base_revision: Some(base_rev),
                sources_json: serde_json::to_string(&RevisionMeta {
                    tier: CleanupTier::Polish,
                    model_id: Some(model_id.to_string()),
                    mode: Some(mode.to_string()),
                    fallback_reason: (cleanup.requested_tier == CleanupTier::Enhanced && is_head)
                        .then(|| cleanup.fallback_reason.clone())
                        .flatten(),
                    created_utc: None,
                    is_head,
                })
                .ok(),
                text: cleanup.polish_text.clone(),
                status: "final".to_string(),
                provenance: Some("cleanup:polish".to_string()),
                disposition: Some(if is_head { "committed" } else { "preserved" }.to_string()),
            },
        ));
    }

    if let Some(enhanced) = &cleanup.enhanced_text {
        rev_num += 1;
        let is_head = cleanup.used_tier == CleanupTier::Enhanced;
        entries.push((
            CleanupTier::Enhanced,
            RevisionRow {
                rev_id: format!("{capture_id}#r:enhanced-{rev_num}"),
                doc_id: capture_id.to_string(),
                base_revision: Some(rev_num - 1),
                sources_json: serde_json::to_string(&RevisionMeta {
                    tier: CleanupTier::Enhanced,
                    model_id: Some(model_id.to_string()),
                    mode: Some(mode.to_string()),
                    fallback_reason: None,
                    created_utc: None,
                    is_head,
                })
                .ok(),
                text: enhanced.clone(),
                status: "final".to_string(),
                provenance: Some("cleanup:enhanced".to_string()),
                disposition: Some(if is_head { "committed" } else { "preserved" }.to_string()),
            },
        ));
    }

    // Explicitly pick the selected tier's row as the committed head so
    // `Raw` never gets overridden by a preserved `Polish` row.
    let head_pos = entries
        .iter()
        .position(|(t, _)| *t == cleanup.used_tier)
        .unwrap_or(0);
    let (_, head) = entries.remove(head_pos);
    let others: Vec<RevisionRow> = entries.into_iter().map(|(_, r)| r).collect();
    store
        .commit_document_head_with(capture_id, rev_num, 0, &head, &others)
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
    peaks_override: Option<&[f32]>,
) -> HistoryTakeDto {
    let attempts = store.attempts_for(&record.id).unwrap_or_default();
    // Preserve the original first completed attempt as `raw_text`.
    let raw_text = attempts
        .iter()
        .find(|a| a.is_final_transcript())
        .map(|a| a.text.clone())
        .unwrap_or_default();

    let mut versions: Vec<(bool, TakeVersionDto)> = store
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
                    let is_head = r.disposition.as_deref() == Some("committed")
                        || meta.as_ref().is_some_and(|m| m.is_head);
                    (
                        is_head,
                        TakeVersionDto {
                            rev_id: r.rev_id,
                            text: r.text,
                            model_id: meta.as_ref().and_then(|m| m.model_id.clone()),
                            mode: meta.as_ref().and_then(|m| m.mode.clone()),
                            tier: meta.as_ref().map(|m| m.tier).unwrap_or(CleanupTier::Raw),
                            fallback_reason: meta.as_ref().and_then(|m| m.fallback_reason.clone()),
                            created_utc: meta.as_ref().and_then(|m| m.created_utc.clone()),
                        },
                    )
                })
                .collect()
        })
        .unwrap_or_default();

    // Deterministic order: non-head revisions first, committed head last (matching Electron default selection).
    versions.sort_by_key(|(is_head, v)| (*is_head, v.rev_id.clone()));
    let ordered_versions: Vec<TakeVersionDto> = versions.into_iter().map(|(_, v)| v).collect();

    let sr = if record.actual_rate > 0 {
        record.actual_rate
    } else {
        STARLING_SAMPLE_RATE
    };
    let duration_ms = ((record.frame_count as f64 / f64::from(sr)) * 1000.0).round() as u64;

    let peaks = match peaks_override {
        Some(p) => p.to_vec(),
        None => attempts
            .iter()
            .find_map(|a| {
                a.extra_json
                    .as_deref()
                    .and_then(|s| serde_json::from_str::<CaptureExtra>(s).ok())
                    .map(|e| e.peaks)
                    .filter(|p| !p.is_empty())
            })
            .or_else(|| {
                record
                    .extra_json
                    .as_deref()
                    .and_then(|s| serde_json::from_str::<CaptureExtra>(s).ok())
                    .map(|e| e.peaks)
            })
            .unwrap_or_default(),
    };

    HistoryTakeDto {
        id: record.id.clone(),
        created_utc: record.created_utc.clone(),
        duration_ms,
        sample_rate: record.actual_rate,
        status: capture_status_name(record.status).to_string(),
        audio_format,
        raw_text,
        versions: ordered_versions,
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

/// A capture id as part of a file name.
fn file_part(capture_id: &str) -> String {
    capture_id.chars().filter(char::is_ascii_alphanumeric).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upkeep_erases_old_and_deleted_audio_but_keeps_transcripts() {
        let dir = tempfile::tempdir().unwrap();
        let store = ResidentStore::open(dir.path()).unwrap();
        let cleanup = CleanupOutput {
            raw_text: "hello".into(),
            polish_text: "hello".into(),
            enhanced_text: None,
            selected_text: "hello".into(),
            requested_tier: CleanupTier::Polish,
            used_tier: CleanupTier::Polish,
            fallback_reason: None,
        };
        let save = || {
            store
                .save_take(None, &[0.1; 1600], 16_000, "m", "cpu", "Direct", &cleanup, None)
                .unwrap()
                .id
        };
        let (old, new, deleted) = (save(), save(), save());
        rusqlite::Connection::open(store.root().join("starling.db"))
            .unwrap()
            .execute(
                "UPDATE captures SET created_utc = '2020-01-01T00:00:00Z' WHERE id = ?1",
                [&old],
            )
            .unwrap();
        store.delete_take(&deleted).unwrap();
        let quarantined = || std::fs::read_dir(store.root().join("quarantine")).unwrap().count();
        assert_eq!(quarantined(), 1);

        assert!(!store.upkeep(None, || false).unwrap());
        assert_eq!(quarantined(), 0);
        assert!(!store.upkeep(Some(30), || true).unwrap(), "must yield to a recording");
        assert!(store.upkeep(Some(30), || false).unwrap());

        let take = store.get_take(&old).unwrap();
        assert_eq!((take.audio_format.as_str(), take.raw_text.as_str()), ("retired", "hello"));
        assert!(store.playback_wav(&old).is_err());
        let wav = store.playback_wav(&new).unwrap();
        assert_ne!(wav, store.playback_wav(&new).unwrap(), "requests must not share a file");
        assert!(std::fs::metadata(&wav).unwrap().len() > 3200);
        store.delete_take(&new).unwrap();
        assert!(!wav.exists());
    }
}
