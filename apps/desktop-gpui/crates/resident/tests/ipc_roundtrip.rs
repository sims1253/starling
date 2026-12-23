use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use starling_engine::vad::{SileroVad, SileroWeights, VadConfig};
use starling_engine::{AsrOptions, AsrProvider, BackendKind, CancelToken, EngineError, Transcript, TranscriptMode};
use starling_insertion::paste::MemoryClipboard;
use starling_insertion::testing::{FakeBackend, FakeTarget};
use starling_insertion::Inserter;
use starling_pill::PillThemeMode;
use starling_processing::contract::{Failure, FailureReason, Locality, ProviderDecl, ProviderKind, TransformKind, TransformRequest};
use starling_processing::providers::Provider;
use starling_processing::CancelToken as ProcessingCancelToken;
use starling_resident::capture::ReplayCaptureFactory;
use starling_resident::cleanup::CleanupConfig;
use starling_resident::engine_worker::{AsrLoader, LoadedAsr};
use starling_resident::models::{BackendPreference, MODEL_COHERE2_2B, MODEL_COHERE2_NANO};
use starling_resident::protocol::{read_frame, write_frame};
use starling_resident::{
    CleanupTier, DaemonConfig, DaemonPhase, DictationMode, DictionaryEntryDto, ResidentClient, ResidentCommand,
    ResidentDaemon, ResidentEvent, ResidentReply, ResidentRequest, ResidentResponse, StagedTarget,
    PROTOCOL_VERSION,
};
use starling_runtime_host::platform;

struct StubAsr {
    calls: Arc<AtomicUsize>,
    delay: Duration,
    text: String,
}

impl AsrProvider for StubAsr {
    fn model_name(&self) -> &str {
        "stub-cohere2-nano"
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
        pcm: &[f32],
        opts: &AsrOptions,
        cancel: &CancelToken,
    ) -> Result<Transcript, EngineError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let started = Instant::now();
        while started.elapsed() < self.delay {
            cancel.check()?;
            std::thread::sleep(Duration::from_millis(5));
        }
        cancel.check()?;
        let mode_tag = match opts.mode {
            TranscriptMode::Verbatim => "verbatim",
            TranscriptMode::Clean => "clean",
        };
        let secs = pcm.len() as f32 / 16_000.0;
        Ok(Transcript {
            text: format!("{} ({mode_tag}, {secs:.1}s)", self.text),
            words: None,
        })
    }
}

struct StubLoader {
    calls: Arc<AtomicUsize>,
    loads: Arc<AtomicUsize>,
    delay: Duration,
    text: String,
}

impl AsrLoader for StubLoader {
    fn load(
        &self,
        model_id: &str,
        _path: &Path,
        _backend_pref: BackendPreference,
    ) -> Result<LoadedAsr, String> {
        self.loads.fetch_add(1, Ordering::SeqCst);
        Ok(LoadedAsr {
            model_id: model_id.to_string(),
            provider: Arc::new(StubAsr {
                calls: self.calls.clone(),
                delay: self.delay,
                text: self.text.clone(),
            }),
            backend_kind: BackendKind::CpuSimd,
            device_name: "cpu-simd (stub)".to_string(),
        })
    }
}

struct TimeoutEnhancedProvider {
    decl: ProviderDecl,
}

impl TimeoutEnhancedProvider {
    fn new() -> Self {
        Self {
            decl: ProviderDecl {
                schema_version: 1,
                id: "timeout-enhancer".into(),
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

impl Provider for TimeoutEnhancedProvider {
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
        while start.elapsed() < Duration::from_secs(2) {
            if cancel.is_cancelled() {
                return Err(Failure::new(FailureReason::Cancelled, false, "cancelled"));
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        Ok("SHOULD NOT APPEAR".into())
    }
}

fn synthetic_silero_provider() -> Box<dyn starling_engine::VadProvider> {
    let mut w = SileroWeights::synthetic_for_test();
    w.out_conv.bias = vec![-2.0];
    w.out_conv.weight = vec![1.0; 128];
    Box::new(SileroVad::new(
        w,
        VadConfig {
            threshold: 0.5,
            neg_threshold: 0.35,
            min_speech_samples: 512,
            min_silence_samples: 512,
            speech_pad_samples: 64,
        },
    ))
}

fn test_socket(tmp: &tempfile::TempDir, name: &str) -> std::path::PathBuf {
    #[cfg(unix)]
    {
        tmp.path().join(name)
    }
    #[cfg(windows)]
    {
        platform::socket_path(tmp.path(), &tmp.path().join(name))
    }
}

#[test]
fn daemon_ipc_lifecycle_subscribe_and_version_check() {
    let tmp = tempfile::tempdir().unwrap();
    let socket = test_socket(&tmp, "resident.sock");
    let data_dir = tmp.path().join("data");

    let daemon = ResidentDaemon::start(DaemonConfig {
        socket_path: socket.clone(),
        data_dir,
        enable_pill: Some(false),
        enable_hotkeys: false,
        enable_tray: false,
        theme: Some(PillThemeMode::Dark),
        click_through: true,
        screen_share_excluded: true,
        mode: Some(DictationMode::Direct),
        allow_unverified: false,
        preview_lifecycle: true,
        ..Default::default()
    })
    .unwrap();

    // Subscriber connection.
    let mut sub = ResidentClient::connect(&socket).unwrap();
    match sub.send(ResidentCommand::Subscribe).unwrap() {
        ResidentReply::Subscribed { protocol, status } => {
            assert_eq!(protocol, PROTOCOL_VERSION);
            assert_eq!(status.phase, DaemonPhase::Idle);
            assert_eq!(status.mode, DictationMode::Direct);
            assert!(!status.audio_attached);
        }
        other => panic!("expected Subscribed, got {other:?}"),
    }

    // Control client.
    let mut cli = ResidentClient::connect(&socket).unwrap();
    match cli.send(ResidentCommand::Start).unwrap() {
        ResidentReply::Status { status } => {
            assert_eq!(status.phase, DaemonPhase::Listening);
            assert_eq!(status.active_take, Some(1));
        }
        other => panic!("expected Listening status, got {other:?}"),
    }

    // Mode change emits ModeChanged + Announcement + StateChanged.
    match cli
        .send(ResidentCommand::SetMode {
            mode: DictationMode::Clean,
        })
        .unwrap()
    {
        ResidentReply::Ack { ok, .. } => assert!(ok),
        other => panic!("expected Ack, got {other:?}"),
    }

    // SetPill toggles state and theme live.
    match cli
        .send(ResidentCommand::SetPill {
            enabled: false,
            theme: "high_contrast".to_string(),
        })
        .unwrap()
    {
        ResidentReply::Status { status } => {
            assert!(!status.pill_enabled);
            assert_eq!(status.pill_theme, "high_contrast");
        }
        other => panic!("expected Status, got {other:?}"),
    }

    // Dictionary roundtrip.
    let entries = vec![DictionaryEntryDto {
        word: "cube cl".into(),
        replacement: "CubeCL".into(),
    }];
    match cli
        .send(ResidentCommand::SetDictionary {
            entries: entries.clone(),
        })
        .unwrap()
    {
        ResidentReply::Dictionary { entries: saved } => assert_eq!(saved, entries),
        other => panic!("expected Dictionary, got {other:?}"),
    }
    match cli.send(ResidentCommand::GetDictionary).unwrap() {
        ResidentReply::Dictionary { entries: got } => assert_eq!(got, entries),
        other => panic!("expected Dictionary, got {other:?}"),
    }

    // Cancel returns to idle.
    match cli.send(ResidentCommand::Cancel).unwrap() {
        ResidentReply::Status { status } => {
            assert_eq!(status.phase, DaemonPhase::Cancelled);
        }
        other => panic!("expected Cancelled status, got {other:?}"),
    }

    // Export schema over IPC.
    match cli.send(ResidentCommand::ExportSchema).unwrap() {
        ResidentReply::Schema { schema } => {
            assert_eq!(schema["protocolVersion"], PROTOCOL_VERSION);
            assert!(schema["$defs"]["ResidentEvent"].is_object());
        }
        other => panic!("expected Schema, got {other:?}"),
    }

    // Verify subscriber received lifecycle events.
    let mut saw_listening = false;
    let mut saw_mode_clean = false;
    for _ in 0..16 {
        if let Ok(ResidentResponse::Event { event, .. }) = sub.read_event() {
            match event {
                ResidentEvent::StateChanged { status }
                    if status.phase == DaemonPhase::Listening =>
                {
                    saw_listening = true;
                }
                ResidentEvent::ModeChanged { mode } if mode == DictationMode::Clean => {
                    saw_mode_clean = true;
                }
                _ => {}
            }
            if saw_listening && saw_mode_clean {
                break;
            }
        }
    }
    assert!(saw_listening, "subscriber must observe Listening");
    assert!(saw_mode_clean, "subscriber must observe ModeChanged(Clean)");

    // Unsupported version frame must be rejected cleanly.
    let mut raw = platform::connect(&socket).unwrap();
    let _ = raw.set_read_timeout(Some(Duration::from_secs(2)));
    let bad = ResidentRequest {
        v: 99,
        id: "bad-v".to_string(),
        command: ResidentCommand::Status,
    };
    write_frame(&mut raw, &bad).unwrap();
    let reply: ResidentResponse = read_frame(&mut raw).unwrap();
    match reply {
        ResidentResponse::Reply {
            reply: ResidentReply::Error { code, .. },
            ..
        } => assert_eq!(code, "unsupported_version"),
        other => panic!("expected unsupported_version error, got {other:?}"),
    }

    // Shutdown cleanly.
    match cli.send(ResidentCommand::Shutdown).unwrap() {
        ResidentReply::Ack { ok, .. } => assert!(ok),
        other => panic!("expected Shutdown Ack, got {other:?}"),
    }
    daemon.wait_and_cleanup();
    assert!(!socket.exists(), "socket should be removed on shutdown");
}

#[test]
fn end_to_end_live_wav_silero_vad_engine_cleanup_flac_delivery_and_reprocess() {
    let tmp = tempfile::tempdir().unwrap();
    let socket = test_socket(&tmp, "live.sock");
    let data_dir = tmp.path().join("data");
    let models_dir = data_dir.join("models");
    std::fs::create_dir_all(&models_dir).unwrap();

    // Stage placeholder checkpoints so catalog resolves cohere2-nano & cohere2-2b.
    let nano_path = models_dir.join("cohere2-nano.gguf");
    let big_path = models_dir.join("cohere2-2b.gguf");
    std::fs::write(&nano_path, b"GGUF").unwrap();
    std::fs::write(&big_path, b"GGUF").unwrap();

    let wav_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../dictation/assets/librispeech-2086-149220-0033.wav");
    let capture_factory = Arc::new(ReplayCaptureFactory::from_wav_file(&wav_path).unwrap());

    let fake_backend = Arc::new(FakeBackend::new());
    fake_backend.focus(FakeTarget::named("Notes", "doc"));
    let inserter = Arc::new(Inserter::with_backends(vec![Box::new(fake_backend.clone())]));

    let shared_clip = Arc::new(Mutex::new(MemoryClipboard::new(Some("original clipboard"))));
    let clip_factory: starling_resident::daemon::ClipboardFactory = {
        let clip = shared_clip.clone();
        Arc::new(move || {
            let guard = clip.lock().unwrap();
            Box::new(MemoryClipboard::new(guard.current_text().as_deref()))
        })
    };

    let asr_calls = Arc::new(AtomicUsize::new(0));
    let asr_loads = Arc::new(AtomicUsize::new(0));
    let loader = Arc::new(StubLoader {
        calls: asr_calls.clone(),
        loads: asr_loads.clone(),
        delay: Duration::from_millis(10),
        text: "hello cube cl world".to_string(),
    });

    let daemon = ResidentDaemon::start(DaemonConfig {
        socket_path: socket.clone(),
        data_dir: data_dir.clone(),
        enable_pill: Some(false),
        enable_hotkeys: false,
        enable_tray: false,
        mode: Some(DictationMode::Direct),
        idle_evict_after: Duration::from_secs(60),
        cleanup: CleanupConfig {
            enhanced_provider: Some(Arc::new(TimeoutEnhancedProvider::new())),
            enhanced_timeout: Duration::from_millis(60),
            ..Default::default()
        },
        capture_factory: Some(capture_factory),
        asr_loader: Some(loader),
        inserter: Some(inserter),
        clipboard_factory: Some(clip_factory),
        vad_override: Some(Arc::new(Mutex::new(Some(synthetic_silero_provider())))),
        ..Default::default()
    })
    .unwrap();

    let mut sub = ResidentClient::connect(&socket).unwrap();
    match sub.send(ResidentCommand::Subscribe).unwrap() {
        ResidentReply::Subscribed { status, .. } => {
            assert!(status.audio_attached);
            assert!(!status.model_loaded, "model must be demand-loaded, not eager");
            assert_eq!(status.vad_backend, "silero-vad-v5");
            assert_eq!(status.models_available, 2);
        }
        other => panic!("expected Subscribed, got {other:?}"),
    }

    let mut cli = ResidentClient::connect(&socket).unwrap();

    // Configure dictionary + Enhanced tier (which will time out and fall back to Polish!).
    cli.send(ResidentCommand::SetDictionary {
        entries: vec![DictionaryEntryDto {
            word: "cube cl".into(),
            replacement: "CubeCL".into(),
        }],
    })
    .unwrap();
    cli.send(ResidentCommand::SetCleanupTier {
        tier: CleanupTier::Enhanced,
    })
    .unwrap();

    // Verify diagnostics report pure-Rust engine + store_v2.
    match cli.send(ResidentCommand::SystemCheck).unwrap() {
        ResidentReply::SystemCheck { report } => {
            assert!(report.lines.iter().any(|l| l.topic == "Inference engine" && l.summary.contains("zero GGML")));
            assert!(report.lines.iter().any(|l| l.topic == "History store" && l.verdict == "ok"));
        }
        other => panic!("expected SystemCheck, got {other:?}"),
    }

    // Start live dictation (honest `Starting` until first audio chunk arrives -> `Listening`), then stop.
    match cli.send(ResidentCommand::Start).unwrap() {
        ResidentReply::Status { status } => {
            assert!(matches!(status.phase, DaemonPhase::Starting | DaemonPhase::Listening));
        }
        other => panic!("expected Starting/Listening, got {other:?}"),
    }
    std::thread::sleep(Duration::from_millis(350));
    match cli.send(ResidentCommand::Stop).unwrap() {
        ResidentReply::Status { status } => assert_eq!(status.phase, DaemonPhase::Processing),
        other => panic!("expected Processing, got {other:?}"),
    }

    // Wait for FinalTranscript + DeliveryResult + Idle.
    let mut saw_final = None;
    let mut saw_delivery_ok = false;
    let mut saw_audio_level = false;
    let mut capture_id = None;
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if let Ok(ResidentResponse::Event { event, .. }) = sub.read_event() {
            match event {
                ResidentEvent::AudioLevel { .. } => saw_audio_level = true,
                ResidentEvent::FinalTranscript {
                    capture_id: cid,
                    raw_text,
                    text,
                    tier_used,
                    fallback_reason,
                    staged_target,
                    ..
                } => {
                    assert!(staged_target.is_none());
                    assert_eq!(tier_used, CleanupTier::Polish, "timed-out Enhanced must fall back to Polish");
                    assert!(fallback_reason.as_deref().unwrap_or("").contains("timed out"));
                    assert!(raw_text.contains("cube cl"));
                    assert!(text.contains("CubeCL"), "dictionary replacement must apply: {text}");
                    capture_id = cid;
                    saw_final = Some(text);
                }
                ResidentEvent::DeliveryResult { ok, .. } => {
                    saw_delivery_ok = ok;
                    if saw_final.is_some() {
                        break;
                    }
                }
                _ => {}
            }
        }
    }
    let delivered_text = saw_final.expect("must receive FinalTranscript");
    assert!(saw_audio_level, "must receive AudioLevel events");
    assert!(saw_delivery_ok, "must receive DeliveryResult(ok=true)");
    assert!(fake_backend.field().contains(&delivered_text));
    assert_eq!(asr_loads.load(Ordering::SeqCst), 1, "model should load once on demand");

    // Verify FLAC persistence in store_v2 history (compression runs async off delivery path)!
    let cid = capture_id.expect("normal dictation must persist to store_v2");
    let flac_deadline = Instant::now() + Duration::from_secs(5);
    let mut saw_flac = false;
    while Instant::now() < flac_deadline {
        if let ResidentReply::History { takes, total, .. } = cli
            .send(ResidentCommand::ListHistory {
                offset: 0,
                limit: 10,
            })
            .unwrap()
        {
            assert_eq!(total, 1);
            assert_eq!(takes[0].id, cid);
            assert!(!takes[0].peaks.is_empty(), "history take must include cached waveform peaks");
            assert!(takes[0].versions.len() >= 2, "must retain Raw and Polish revisions");
            // Committed head (Polish) must appear last for Electron default selection.
            assert_eq!(takes[0].versions.last().unwrap().tier, CleanupTier::Polish);
            if takes[0].audio_format == "flac" {
                saw_flac = true;
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(saw_flac, "history audio must compress to FLAC asynchronously off delivery path");

    // limit: 0 must return 0 takes with accurate total.
    match cli
        .send(ResidentCommand::ListHistory {
            offset: 0,
            limit: 0,
        })
        .unwrap()
    {
        ResidentReply::History { takes, total, .. } => {
            assert!(takes.is_empty());
            assert_eq!(total, 1);
        }
        other => panic!("expected History, got {other:?}"),
    }

    // Re-process ("Process Again") with Cohere 2.0 2B, Clean mode, Raw tier.
    match cli
        .send(ResidentCommand::ReprocessTake {
            capture_id: cid.clone(),
            model_id: Some(MODEL_COHERE2_2B.to_string()),
            mode: Some(DictationMode::Clean),
            tier: Some(CleanupTier::Raw),
        })
        .unwrap()
    {
        ResidentReply::Reprocessed {
            take,
            text,
            tier_used,
            ..
        } => {
            assert_eq!(tier_used, CleanupTier::Raw);
            assert!(text.contains("(clean,"), "Clean mode must route to TranscriptMode::Clean: {text}");
            assert!(take.versions.len() >= 3, "reprocess must append non-destructively");
        }
        other => panic!("expected Reprocessed, got {other:?}"),
    }

    // Check LastDictation is available for paste_last.
    match cli.send(ResidentCommand::Status).unwrap() {
        ResidentReply::Status { status } => {
            assert!(status.last_dictation_available);
            assert_eq!(status.last_transcript.as_deref(), Some(delivered_text.as_str()));
        }
        other => panic!("expected Status, got {other:?}"),
    }

    // StartStaged(Test) must NOT deliver and must NOT persist to store_v2.
    let typed_before = fake_backend.insertions().len();
    cli.send(ResidentCommand::StartStaged {
        target: StagedTarget::Test,
    })
    .unwrap();
    std::thread::sleep(Duration::from_millis(150));
    cli.send(ResidentCommand::Stop).unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut saw_staged = false;
    while Instant::now() < deadline {
        if let Ok(ResidentResponse::Event {
            event:
                ResidentEvent::FinalTranscript {
                    capture_id: None,
                    staged_target: Some(StagedTarget::Test),
                    ..
                },
            ..
        }) = sub.read_event()
        {
            saw_staged = true;
            break;
        }
    }
    assert!(saw_staged, "must emit FinalTranscript for staged test take");
    assert_eq!(fake_backend.insertions().len(), typed_before, "staged take must NOT deliver text");
    match cli
        .send(ResidentCommand::ListHistory {
            offset: 0,
            limit: 10,
        })
        .unwrap()
    {
        ResidentReply::History { total, .. } => {
            assert_eq!(total, 1, "test staged take must NOT persist to history");
        }
        other => panic!("expected History, got {other:?}"),
    }

    // Model list / select / unload.
    match cli.send(ResidentCommand::ListModels).unwrap() {
        ResidentReply::Models { models, model_loaded, .. } => {
            assert!(model_loaded);
            assert!(models.iter().any(|m| m.id == MODEL_COHERE2_NANO));
            assert!(models.iter().any(|m| m.id == MODEL_COHERE2_2B));
        }
        other => panic!("expected Models, got {other:?}"),
    }
    match cli.send(ResidentCommand::UnloadModel).unwrap() {
        ResidentReply::Models { model_loaded, .. } => assert!(!model_loaded),
        other => panic!("expected Models, got {other:?}"),
    }

    let _ = cli.send(ResidentCommand::Shutdown);
    daemon.wait_and_cleanup();
}

fn wait_for_listening(cli: &mut ResidentClient) {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match cli.send(ResidentCommand::Status).unwrap() {
            ResidentReply::Status { status } if status.phase == DaemonPhase::Listening => return,
            _ if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
            other => panic!("daemon did not reach Listening before Stop: {other:?}"),
        }
    }
}

#[test]
fn quiet_audio_still_transcribes_and_cancel_aborts_delivery() {
    let tmp = tempfile::tempdir().unwrap();
    let socket = test_socket(&tmp, "quiet.sock");
    let data_dir = tmp.path().join("data");
    let models_dir = data_dir.join("models");
    std::fs::create_dir_all(&models_dir).unwrap();
    std::fs::write(models_dir.join("cohere2-nano.gguf"), b"GGUF").unwrap();

    // Very quiet PCM below energy threshold (simulates quiet speech VAD misses).
    let quiet_pcm = vec![0.0005f32; 8_000];
    let capture_factory = Arc::new(ReplayCaptureFactory::new(quiet_pcm, 16_000));
    let fake_backend = Arc::new(FakeBackend::new());
    fake_backend.focus(FakeTarget::named("Editor", "draft"));
    let inserter = Arc::new(Inserter::with_backends(vec![Box::new(fake_backend.clone())]));

    let daemon = ResidentDaemon::start(DaemonConfig {
        socket_path: socket.clone(),
        data_dir: data_dir.clone(),
        enable_pill: Some(false),
        enable_hotkeys: false,
        enable_tray: false,
        capture_factory: Some(capture_factory),
        asr_loader: Some(Arc::new(StubLoader {
            calls: Arc::new(AtomicUsize::new(0)),
            loads: Arc::new(AtomicUsize::new(0)),
            delay: Duration::from_millis(5),
            text: "whispered note".to_string(),
        })),
        inserter: Some(inserter),
        ..Default::default()
    })
    .unwrap();

    let mut sub = ResidentClient::connect(&socket).unwrap();
    sub.send(ResidentCommand::Subscribe).unwrap();
    let mut cli = ResidentClient::connect(&socket).unwrap();
    cli.send(ResidentCommand::Start).unwrap();
    wait_for_listening(&mut cli);
    cli.send(ResidentCommand::Stop).unwrap();

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut got_whisper = false;
    let mut got_delivered = false;
    while Instant::now() < deadline {
        if let Ok(ResidentResponse::Event { event, .. }) = sub.read_event() {
            match event {
                ResidentEvent::FinalTranscript { text, .. } if text.contains("whispered note") => {
                    got_whisper = true;
                }
                ResidentEvent::DeliveryResult { ok: true, .. } => {
                    got_delivered = true;
                }
                _ => {}
            }
            if got_whisper && got_delivered {
                break;
            }
        }
    }
    assert!(got_whisper, "manual Stop must transcribe quiet audio even when VAD misses it");
    assert!(got_delivered, "first take must finish delivering before cancel test");

    // Cancel aborts without delivering a second take.
    let typed_before = fake_backend.insertions().len();
    cli.send(ResidentCommand::Start).unwrap();
    cli.send(ResidentCommand::Cancel).unwrap();
    let idle_deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match cli.send(ResidentCommand::Status).unwrap() {
            ResidentReply::Status { status }
                if status.phase == DaemonPhase::Idle && status.active_take.is_none() =>
            {
                break;
            }
            _ if Instant::now() < idle_deadline => std::thread::sleep(Duration::from_millis(10)),
            other => panic!("daemon did not return to Idle after Cancel: {other:?}"),
        }
    }
    assert_eq!(fake_backend.insertions().len(), typed_before);

    // StartStaged(Scratch) must persist to store_v2 with ZERO delivery.
    match cli
        .send(ResidentCommand::StartStaged {
            target: StagedTarget::Scratch,
        })
        .unwrap()
    {
        ResidentReply::Status { .. } => {}
        other => panic!("StartStaged(Scratch) failed after Cancel settled: {other:?}"),
    }
    wait_for_listening(&mut cli);
    cli.send(ResidentCommand::Stop).unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut scratch_cid = None;
    while Instant::now() < deadline {
        if let Ok(ResidentResponse::Event {
            event:
                ResidentEvent::FinalTranscript {
                    capture_id,
                    staged_target: Some(StagedTarget::Scratch),
                    ..
                },
            ..
        }) = sub.read_event()
        {
            scratch_cid = capture_id;
            break;
        }
    }
    assert!(scratch_cid.is_some(), "scratch staged take must persist to store_v2");
    assert_eq!(fake_backend.insertions().len(), typed_before, "scratch staged take must NOT deliver");

    // DeleteTake must remove both capture AND its document/revisions from SQLite.
    let scid = scratch_cid.unwrap();
    cli.send(ResidentCommand::DeleteTake {
        capture_id: scid.clone(),
    })
    .unwrap();
    let store_v2 = starling_dictation::store_v2::StoreV2::open(data_dir.join("store_v2")).unwrap();
    assert!(store_v2.get_document(&scid).unwrap().is_none(), "deleted take must not leave orphan revisions");
    drop(store_v2);

    // Cancelled take must NOT leave a journal behind in journals/ for recovery.
    let _ = cli.send(ResidentCommand::Shutdown);
    daemon.wait_and_cleanup();
    let journals_dir = data_dir.join("journals");
    let leftover: Vec<_> = std::fs::read_dir(&journals_dir)
        .unwrap()
        .flatten()
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("sj"))
        .collect();
    assert!(leftover.is_empty(), "cancelled journals must be discarded, found {leftover:?}");
}

#[test]
fn busy_rejects_overlapping_take_during_processing_and_config_persists_across_restart() {
    let tmp = tempfile::tempdir().unwrap();
    let socket = test_socket(&tmp, "busy.sock");
    let data_dir = tmp.path().join("data");
    let models_dir = data_dir.join("models");
    std::fs::create_dir_all(&models_dir).unwrap();
    std::fs::write(models_dir.join("cohere2-nano.gguf"), b"GGUF").unwrap();

    let daemon = ResidentDaemon::start(DaemonConfig {
        socket_path: socket.clone(),
        data_dir: data_dir.clone(),
        enable_pill: Some(false),
        enable_hotkeys: false,
        enable_tray: false,
        capture_factory: Some(Arc::new(ReplayCaptureFactory::new(vec![0.1f32; 8_000], 16_000))),
        asr_loader: Some(Arc::new(StubLoader {
            calls: Arc::new(AtomicUsize::new(0)),
            loads: Arc::new(AtomicUsize::new(0)),
            delay: Duration::from_millis(500),
            text: "slow take".to_string(),
        })),
        ..Default::default()
    })
    .unwrap();

    let mut cli = ResidentClient::connect(&socket).unwrap();
    cli.send(ResidentCommand::SetMode {
        mode: DictationMode::Clean,
    })
    .unwrap();
    cli.send(ResidentCommand::SetPill {
        enabled: false,
        theme: "light".to_string(),
    })
    .unwrap();

    cli.send(ResidentCommand::StartStaged {
        target: StagedTarget::Test,
    })
    .unwrap();
    wait_for_listening(&mut cli);
    cli.send(ResidentCommand::Stop).unwrap();

    // While slow take is in Processing, a second Start MUST return `busy`.
    match cli.send(ResidentCommand::Start).unwrap() {
        ResidentReply::Error { code, .. } => assert_eq!(code, "busy"),
        other => panic!("expected busy error during Processing, got {other:?}"),
    }

    // Cancel during Processing must succeed cleanly and allow clean shutdown.
    let _ = cli.send(ResidentCommand::Cancel);
    let _ = cli.send(ResidentCommand::Shutdown);
    daemon.wait_and_cleanup();

    // Restart with default (None) overrides: persisted mode & theme MUST survive!
    let daemon2 = ResidentDaemon::start(DaemonConfig {
        socket_path: socket.clone(),
        data_dir,
        enable_hotkeys: false,
        enable_tray: false,
        ..Default::default()
    })
    .unwrap();
    let mut cli2 = ResidentClient::connect(&socket).unwrap();
    match cli2.send(ResidentCommand::Status).unwrap() {
        ResidentReply::Status { status } => {
            assert_eq!(status.mode, DictationMode::Clean);
            assert!(!status.pill_enabled);
            assert_eq!(status.pill_theme, "light");
        }
        other => panic!("expected Status, got {other:?}"),
    }
    let _ = cli2.send(ResidentCommand::Shutdown);
    daemon2.wait_and_cleanup();
}

#[test]
fn settings_validate_persist_and_export_finished_takes() {
    let tmp = tempfile::tempdir().unwrap();
    let socket = test_socket(&tmp, "settings.sock");
    let data_dir = tmp.path().join("data");
    let export_dir = tmp.path().join("recordings");
    std::fs::create_dir_all(data_dir.join("models")).unwrap();
    std::fs::create_dir_all(&export_dir).unwrap();
    std::fs::write(data_dir.join("models/cohere2-nano.gguf"), b"GGUF").unwrap();
    let start = || {
        ResidentDaemon::start(DaemonConfig {
            socket_path: socket.clone(),
            data_dir: data_dir.clone(),
            enable_pill: Some(false),
            enable_hotkeys: false,
        enable_tray: false,
            capture_factory: Some(Arc::new(ReplayCaptureFactory::new(vec![0.1f32; 8_000], 16_000))),
            asr_loader: Some(Arc::new(StubLoader {
                calls: Arc::new(AtomicUsize::new(0)),
                loads: Arc::new(AtomicUsize::new(0)),
                delay: Duration::from_millis(5),
                text: "exported take".to_string(),
            })),
            ..Default::default()
        })
        .unwrap()
    };
    let error_code = |reply| match reply {
        ResidentReply::Error { code, .. } => code,
        other => panic!("expected Error, got {other:?}"),
    };

    let daemon = start();
    let mut cli = ResidentClient::connect(&socket).unwrap();
    let hotkey = |hotkey: &str| ResidentCommand::SetHotkey { hotkey: hotkey.to_string() };
    assert_eq!(error_code(cli.send(hotkey("A")).unwrap()), "invalid_hotkey");
    cli.send(hotkey("Alt+F9")).unwrap();
    cli.send(ResidentCommand::SetInputDevice {
        device: Some("usb-mic".to_string()),
    })
    .unwrap();
    let folder = |path: &Path| ResidentCommand::SetAudioExportDir {
        path: Some(path.display().to_string()),
    };
    let missing = folder(&tmp.path().join("missing"));
    assert_eq!(error_code(cli.send(missing).unwrap()), "invalid_folder");
    cli.send(folder(&export_dir)).unwrap();
    let nothing_published = ResidentCommand::InstallModel {
        model_id: "silero-vad".to_string(),
        source_path: None,
    };
    assert_eq!(error_code(cli.send(nothing_published).unwrap()), "download_unavailable");

    // Test recordings are not kept, so only the scratch take is exported.
    for target in [StagedTarget::Test, StagedTarget::Scratch] {
        cli.send(ResidentCommand::StartStaged { target }).unwrap();
        wait_for_listening(&mut cli);
        cli.send(ResidentCommand::Stop).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match cli.send(ResidentCommand::Status).unwrap() {
                ResidentReply::Status { status }
                    if status.phase == DaemonPhase::Idle && status.active_take.is_none() =>
                {
                    break
                }
                _ if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(10)),
                other => panic!("take did not finish: {other:?}"),
            }
        }
    }
    // Shutting down right after a take still writes its export.
    let _ = cli.send(ResidentCommand::Shutdown);
    daemon.wait_and_cleanup();
    let files: Vec<_> = std::fs::read_dir(&export_dir).unwrap().flatten().collect();
    assert_eq!(files.len(), 1, "{files:?}");
    let name = files[0].file_name().into_string().unwrap();
    assert!(name.starts_with("starling-") && name.ends_with(".wav") && !name.contains(':'));
    let wav = std::fs::read(files[0].path()).unwrap();
    let pcm = starling_dictation::audio::decode_pcm16_wav(&wav).unwrap();
    assert_eq!((pcm.sample_rate, pcm.channels), (16_000, 1));
    assert!(!pcm.samples.is_empty());

    let daemon = start();
    let mut cli = ResidentClient::connect(&socket).unwrap();
    match cli.send(ResidentCommand::Status).unwrap() {
        ResidentReply::Status { status } => {
            assert_eq!(status.hotkey, "Alt+F9");
            assert_eq!(status.input_device.as_deref(), Some("usb-mic"));
            assert_eq!(status.audio_export_dir, Some(export_dir.display().to_string()));
        }
        other => panic!("expected Status, got {other:?}"),
    }
    let _ = cli.send(ResidentCommand::Shutdown);
    daemon.wait_and_cleanup();
}

#[test]
fn a_silent_microphone_is_reported_and_never_transcribed() {
    let tmp = tempfile::tempdir().unwrap();
    let socket = test_socket(&tmp, "silent.sock");
    let data_dir = tmp.path().join("data");
    std::fs::create_dir_all(data_dir.join("models")).unwrap();
    std::fs::write(data_dir.join("models/cohere2-nano.gguf"), b"GGUF").unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let daemon = ResidentDaemon::start(DaemonConfig {
        socket_path: socket.clone(),
        data_dir: data_dir.clone(),
        enable_pill: Some(false),
        enable_hotkeys: false,
        enable_tray: false,
        capture_factory: Some(Arc::new(ReplayCaptureFactory::new(vec![0.0; 40_000], 16_000))),
        asr_loader: Some(Arc::new(StubLoader {
            calls: calls.clone(),
            loads: Arc::new(AtomicUsize::new(0)),
            delay: Duration::ZERO,
            text: "made up".to_string(),
        })),
        ..Default::default()
    })
    .unwrap();
    let mut sub = ResidentClient::connect(&socket).unwrap();
    sub.send(ResidentCommand::Subscribe).unwrap();
    let mut cli = ResidentClient::connect(&socket).unwrap();
    cli.send(ResidentCommand::StartStaged {
        target: StagedTarget::Scratch,
    })
    .unwrap();

    let mut error = |expected: &str| {
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            if let Ok(ResidentResponse::Event {
                event: ResidentEvent::Error { code, message },
                ..
            }) = sub.read_event()
            {
                assert_eq!(code, expected);
                assert!(message.contains("silence") && message.contains("mute switch"), "{message}");
                return;
            }
        }
        panic!("no {expected}");
    };
    error("microphone_silent");
    cli.send(ResidentCommand::Stop).unwrap();
    error("take_failed");

    assert_eq!(calls.load(Ordering::SeqCst), 0);
    match cli.send(ResidentCommand::ListHistory { offset: 0, limit: 1 }).unwrap() {
        ResidentReply::History { total, .. } => assert_eq!(total, 0),
        other => panic!("expected History, got {other:?}"),
    }
    cli.send(ResidentCommand::Shutdown).unwrap();
    daemon.wait_and_cleanup();
}

#[test]
fn language_and_retention_settings_are_checked_and_kept() {
    let tmp = tempfile::tempdir().unwrap();
    let socket = test_socket(&tmp, "settings.sock");
    let data_dir = tmp.path().join("data");
    let start = || {
        ResidentDaemon::start(DaemonConfig {
            socket_path: socket.clone(),
            data_dir: data_dir.clone(),
            enable_pill: Some(false),
            enable_hotkeys: false,
            enable_tray: false,
            preview_lifecycle: true,
            ..Default::default()
        })
        .unwrap()
    };
    let status = |reply: ResidentReply| match reply {
        ResidentReply::Status { status } => status,
        other => panic!("expected Status, got {other:?}"),
    };
    let daemon = start();
    let mut cli = ResidentClient::connect(&socket).unwrap();
    let initial = status(cli.send(ResidentCommand::Status).unwrap());
    assert_eq!((initial.language.as_deref(), initial.audio_retention_days), (Some("en"), None));
    assert!(initial.toggle_command.ends_with("--toggle"));
    assert!(initial.toggle_command.contains(&socket.display().to_string()));

    for (command, expected) in [
        (
            ResidentCommand::SetLanguage {
                language: Some("tlh".to_string()),
            },
            "invalid_language",
        ),
        (ResidentCommand::SetAudioRetention { days: Some(0) }, "invalid_retention"),
        (
            ResidentCommand::GetTakeAudio {
                capture_id: "nope".to_string(),
            },
            "audio_unavailable",
        ),
    ] {
        match cli.send(command).unwrap() {
            ResidentReply::Error { code, .. } => assert_eq!(code, expected),
            other => panic!("expected {expected}, got {other:?}"),
        }
    }
    cli.send(ResidentCommand::SetLanguage { language: None }).unwrap();
    let set = status(cli.send(ResidentCommand::SetAudioRetention { days: Some(30) }).unwrap());
    assert_eq!((set.language, set.audio_retention_days), (None, Some(30)));
    cli.send(ResidentCommand::Shutdown).unwrap();
    daemon.wait_and_cleanup();

    let daemon = start();
    let mut cli = ResidentClient::connect(&socket).unwrap();
    let kept = status(cli.send(ResidentCommand::Status).unwrap());
    assert_eq!((kept.language, kept.audio_retention_days), (None, Some(30)));
    cli.send(ResidentCommand::Shutdown).unwrap();
    daemon.wait_and_cleanup();
}

#[test]
fn disconnected_subscribers_release_connection_slots() {
    let tmp = tempfile::tempdir().unwrap();
    let socket = test_socket(&tmp, "sub-leak.sock");
    let data_dir = tmp.path().join("data");
    let daemon = ResidentDaemon::start(DaemonConfig {
        socket_path: socket.clone(),
        data_dir,
        enable_pill: Some(false),
        enable_hotkeys: false,
        enable_tray: false,
        preview_lifecycle: true,
        ..Default::default()
    })
    .unwrap();

    // Open and close more sequential subscribers than MAX_CONNECTIONS (32)
    // while the daemon is completely idle (no broadcast events). Every closed
    // subscriber must release its connection slot instead of triggering
    // `too_many_connections`.
    for i in 0..40 {
        let mut sub = ResidentClient::connect(&socket).unwrap();
        match sub.send(ResidentCommand::Subscribe) {
            Ok(ResidentReply::Subscribed { .. }) => {}
            other => panic!("subscriber #{i} failed: {other:?}"),
        }
        drop(sub);
    }

    let mut cli = ResidentClient::connect(&socket).unwrap();
    match cli.send(ResidentCommand::Status) {
        Ok(ResidentReply::Status { .. }) => {}
        other => panic!("status after 40 disconnected subscribers failed: {other:?}"),
    }
    cli.send(ResidentCommand::Shutdown).unwrap();
    daemon.wait_and_cleanup();
}

struct RecordingBackendLoader {
    seen: Arc<Mutex<Vec<BackendPreference>>>,
}

impl AsrLoader for RecordingBackendLoader {
    fn load(
        &self,
        model_id: &str,
        _path: &Path,
        backend_pref: BackendPreference,
    ) -> Result<LoadedAsr, String> {
        let kind = backend_pref.to_backend_kind().unwrap_or(BackendKind::CpuSimd);
        let device_name = format!("recorded ({})", backend_pref.as_str());
        self.seen.lock().unwrap().push(backend_pref);
        Ok(LoadedAsr {
            model_id: model_id.to_string(),
            provider: Arc::new(StubAsr {
                calls: Arc::new(AtomicUsize::new(0)),
                delay: Duration::ZERO,
                text: "ok".to_string(),
            }),
            backend_kind: kind,
            device_name,
        })
    }
}

#[test]
fn compute_device_listing_and_backend_preference_persist_and_unload_model() {
    let tmp = tempfile::tempdir().unwrap();
    let socket = test_socket(&tmp, "backend.sock");
    let data_dir = tmp.path().join("data");
    let models_dir = data_dir.join("models");
    std::fs::create_dir_all(&models_dir).unwrap();
    std::fs::write(models_dir.join(format!("{MODEL_COHERE2_NANO}.gguf")), b"GGUF").unwrap();

    let seen = Arc::new(Mutex::new(Vec::new()));
    let start = || {
        ResidentDaemon::start(DaemonConfig {
            socket_path: socket.clone(),
            data_dir: data_dir.clone(),
            enable_pill: Some(false),
            enable_hotkeys: false,
            enable_tray: false,
            preview_lifecycle: true,
            asr_loader: Some(Arc::new(RecordingBackendLoader { seen: seen.clone() })),
            ..Default::default()
        })
        .unwrap()
    };

    let daemon = start();
    let mut cli = ResidentClient::connect(&socket).unwrap();

    match cli.send(ResidentCommand::ListComputeDevices).unwrap() {
        ResidentReply::ComputeDevices { devices } => {
            assert!(
                devices.iter().any(|d| d.id == "cpu-simd" && d.kind == "cpu"),
                "expected cpu-simd in {devices:?}"
            );
        }
        other => panic!("expected ComputeDevices, got {other:?}"),
    }

    match cli
        .send(ResidentCommand::SetBackend {
            backend: "bogus".to_string(),
        })
        .unwrap()
    {
        ResidentReply::Error { code, .. } => assert_eq!(code, "invalid_backend"),
        other => panic!("expected invalid_backend, got {other:?}"),
    }

    // Load model on default (auto).
    cli.send(ResidentCommand::LoadModel).unwrap();
    let loaded_status = match cli.send(ResidentCommand::Status).unwrap() {
        ResidentReply::Status { status } => status,
        other => panic!("expected Status, got {other:?}"),
    };
    assert!(loaded_status.model_loaded);
    assert_eq!(loaded_status.backend_preference, "auto");

    // Switching to CPU unloads the idle resident model and updates backend_preference.
    let cpu_status = match cli
        .send(ResidentCommand::SetBackend {
            backend: "cpu-simd".to_string(),
        })
        .unwrap()
    {
        ResidentReply::Status { status } => status,
        other => panic!("expected Status, got {other:?}"),
    };
    assert_eq!(cpu_status.backend_preference, "cpu-simd");
    assert!(!cpu_status.model_loaded);

    // Reloading uses CpuSimd.
    cli.send(ResidentCommand::LoadModel).unwrap();
    assert_eq!(
        seen.lock().unwrap().as_slice(),
        &[BackendPreference::Auto, BackendPreference::CpuSimd]
    );

    // Selecting a specific GPU device selector persists across daemon restart.
    let gpu_status = match cli
        .send(ResidentCommand::SetBackend {
            backend: "cubecl-wgpu:discrete:0".to_string(),
        })
        .unwrap()
    {
        ResidentReply::Status { status } => status,
        other => panic!("expected Status, got {other:?}"),
    };
    assert_eq!(gpu_status.backend_preference, "cubecl-wgpu:discrete:0");
    cli.send(ResidentCommand::Shutdown).unwrap();
    daemon.wait_and_cleanup();

    let daemon = start();
    let mut cli = ResidentClient::connect(&socket).unwrap();
    let restored = match cli.send(ResidentCommand::Status).unwrap() {
        ResidentReply::Status { status } => status,
        other => panic!("expected Status, got {other:?}"),
    };
    assert_eq!(restored.backend_preference, "cubecl-wgpu:discrete:0");
    cli.send(ResidentCommand::Shutdown).unwrap();
    daemon.wait_and_cleanup();
}
