//! Live audio capture abstraction uniting real `cpal` 16 kHz capture +
//! crash-safe fsynced journaling (`starling_dictation::recorder`) with
//! deterministic WAV/memory capture doubles for end-to-end testing.

use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use starling_dictation::audio::{resample_to_16k, PcmAudio, STARLING_SAMPLE_RATE};
use starling_dictation::journal::JournalWriter;
use starling_dictation::recorder::{
    start_capture, CaptureRequest, CapturedTake, JournalReport, RecorderError, RecorderFault,
    RecorderHandle,
};

/// Active live audio capture session owned by one take.
pub trait ActiveCapture: Send {
    fn sample_rate(&self) -> u32;
    fn drain_chunks(&self) -> Vec<Vec<f32>>;
    fn latest_window(&self, n: usize) -> Vec<f32>;
    fn capture_fault(&self) -> Option<RecorderFault>;
    fn acknowledged_samples(&self) -> u64;
    fn elapsed(&self) -> Duration;
    fn stop(self: Box<Self>) -> Result<CapturedTake, RecorderError>;
}

/// Factory creating a new [`ActiveCapture`] at take start.
pub trait CaptureFactory: Send + Sync {
    fn start(&self, journals_dir: Option<&Path>) -> Result<Box<dyn ActiveCapture>, String>;
}

/// Production `cpal` capture factory with crash-safe fsynced audio journaling.
pub struct CpalCaptureFactory {
    preferred_device: Option<String>,
}

impl CpalCaptureFactory {
    pub fn new(preferred_device: Option<String>) -> Self {
        Self { preferred_device }
    }
}

impl Default for CpalCaptureFactory {
    fn default() -> Self {
        Self::new(None)
    }
}

impl CaptureFactory for CpalCaptureFactory {
    fn start(&self, journals_dir: Option<&Path>) -> Result<Box<dyn ActiveCapture>, String> {
        let handle = start_capture(CaptureRequest {
            journals_dir,
            preferred_device: self.preferred_device.as_deref(),
            disk_watch: None,
        })
        .map_err(|err| err.problem.message())?;
        Ok(Box::new(CpalCapture(handle)))
    }
}

struct CpalCapture(RecorderHandle);

impl ActiveCapture for CpalCapture {
    fn sample_rate(&self) -> u32 {
        self.0.sample_rate()
    }

    fn drain_chunks(&self) -> Vec<Vec<f32>> {
        self.0.drain_chunks()
    }

    fn latest_window(&self, n: usize) -> Vec<f32> {
        self.0.latest_window(n)
    }

    fn capture_fault(&self) -> Option<RecorderFault> {
        self.0.capture_fault()
    }

    fn acknowledged_samples(&self) -> u64 {
        self.0.acknowledged_samples()
    }

    fn elapsed(&self) -> Duration {
        self.0.elapsed()
    }

    fn stop(self: Box<Self>) -> Result<CapturedTake, RecorderError> {
        self.0.stop()
    }
}

/// Converts mono PCM at `sample_rate` to 16 kHz mono f32 for VAD / `starling-engine`.
pub fn to_16k_mono(samples: &[f32], sample_rate: u32) -> Result<Vec<f32>, String> {
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    if sample_rate == STARLING_SAMPLE_RATE {
        return Ok(samples.to_vec());
    }
    resample_to_16k(&PcmAudio {
        samples: samples.to_vec(),
        sample_rate,
        channels: 1,
    })
    .map_err(|e| e.to_string())
}

/// Deterministic capture double serving preloaded mono PCM (e.g. a recorded
/// WAV file) through the same chunking and fsynced journal path as `cpal`.
pub struct ReplayCaptureFactory {
    samples: Vec<f32>,
    sample_rate: u32,
    chunk_size: usize,
}

impl ReplayCaptureFactory {
    pub fn new(samples: Vec<f32>, sample_rate: u32) -> Self {
        Self {
            samples,
            sample_rate,
            chunk_size: 1600, // 100 ms at 16 kHz
        }
    }

    pub fn from_wav_bytes(wav: &[u8]) -> Result<Self, String> {
        let pcm = starling_dictation::audio::decode_pcm16_wav(wav).map_err(|e| e.to_string())?;
        let mono_16k = resample_to_16k(&pcm).map_err(|e| e.to_string())?;
        Ok(Self::new(mono_16k, STARLING_SAMPLE_RATE))
    }

    pub fn from_wav_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed to read WAV {}: {e}", path.display()))?;
        Self::from_wav_bytes(&bytes)
    }
}

impl CaptureFactory for ReplayCaptureFactory {
    fn start(&self, journals_dir: Option<&Path>) -> Result<Box<dyn ActiveCapture>, String> {
        let journal = match journals_dir {
            Some(dir) => Some(
                JournalWriter::create(dir, self.sample_rate)
                    .map_err(|e| format!("failed to create capture journal: {e}"))?,
            ),
            None => None,
        };
        Ok(Box::new(ReplayCapture {
            samples: self.samples.clone(),
            sample_rate: self.sample_rate,
            chunk_size: self.chunk_size,
            cursor: Arc::new(Mutex::new(0)),
            journal: Arc::new(Mutex::new(journal)),
            started_at: Instant::now(),
        }))
    }
}

struct ReplayCapture {
    samples: Vec<f32>,
    sample_rate: u32,
    chunk_size: usize,
    cursor: Arc<Mutex<usize>>,
    journal: Arc<Mutex<Option<JournalWriter<starling_dictation::journal::FileSink>>>>,
    started_at: Instant,
}

impl ActiveCapture for ReplayCapture {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn drain_chunks(&self) -> Vec<Vec<f32>> {
        let mut cursor = self.cursor.lock().unwrap_or_else(PoisonError::into_inner);
        if *cursor >= self.samples.len() {
            return Vec::new();
        }
        let end = (*cursor + self.chunk_size).min(self.samples.len());
        let chunk = self.samples[*cursor..end].to_vec();
        *cursor = end;
        drop(cursor);

        if let Some(writer) = self
            .journal
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_mut()
        {
            let _ = writer.append_frames(&chunk);
            if writer.boundary_due() {
                let _ = writer.write_boundary();
            }
        }
        vec![chunk]
    }

    fn latest_window(&self, n: usize) -> Vec<f32> {
        let cursor = *self.cursor.lock().unwrap_or_else(PoisonError::into_inner);
        let start = cursor.saturating_sub(n);
        self.samples[start..cursor].to_vec()
    }

    fn capture_fault(&self) -> Option<RecorderFault> {
        None
    }

    fn acknowledged_samples(&self) -> u64 {
        self.journal
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .map(JournalWriter::total_samples)
            .unwrap_or(0)
    }

    fn elapsed(&self) -> Duration {
        self.started_at.elapsed()
    }

    fn stop(self: Box<Self>) -> Result<CapturedTake, RecorderError> {
        let mut cursor = self.cursor.lock().unwrap_or_else(PoisonError::into_inner);
        let remaining = self.samples[*cursor..].to_vec();
        *cursor = self.samples.len();
        drop(cursor);

        let journal_report = {
            let mut guard = self.journal.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(mut writer) = guard.take() {
                if !remaining.is_empty() {
                    let _ = writer.append_frames(&remaining);
                }
                let liveness = writer.liveness();
                let finalized = writer.finalize();
                let ack = finalized.as_ref().copied().unwrap_or(writer.total_samples());
                Some(JournalReport {
                    id: writer.id().to_string(),
                    path: writer.path().to_path_buf(),
                    sample_rate: writer.sample_rate(),
                    acknowledged_samples: ack,
                    finalized: finalized.is_ok(),
                    fault: finalized.err().map(|e| e.to_string()),
                    liveness,
                })
            } else {
                None
            }
        };

        if self.samples.is_empty() {
            return Err(RecorderError::Empty);
        }

        Ok(CapturedTake {
            audio: PcmAudio {
                samples: remaining,
                sample_rate: self.sample_rate,
                channels: 1,
            },
            journal: journal_report,
            device_fault: None,
        })
    }
}
