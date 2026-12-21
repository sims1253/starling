use std::time::Duration;

use starling_pill::PillThemeMode;
use starling_resident::{
    DaemonConfig, DaemonPhase, ResidentClient, ResidentCommand, ResidentDaemon, ResidentEvent,
    ResidentReply, ResidentRequest, ResidentResponse, PROTOCOL_VERSION,
};
use starling_resident::protocol::{read_frame, write_frame};
use starling_runtime_host::platform;

#[test]
fn daemon_ipc_lifecycle_subscribe_and_version_check() {
    let tmp = tempfile::tempdir().unwrap();
    let socket = tmp.path().join("resident.sock");

    let daemon = ResidentDaemon::start(DaemonConfig {
        socket_path: socket.clone(),
        enable_pill: false,
        theme: PillThemeMode::Dark,
        click_through: true,
        screen_share_excluded: true,
        mode: "Direct".to_string(),
        allow_unverified: false,
        preview_lifecycle: true,
    })
    .unwrap();

    // Subscriber connection.
    let mut sub = ResidentClient::connect(&socket).unwrap();
    match sub.send(ResidentCommand::Subscribe).unwrap() {
        ResidentReply::Subscribed { protocol, status } => {
            assert_eq!(protocol, PROTOCOL_VERSION);
            assert_eq!(status.phase, DaemonPhase::Idle);
            assert_eq!(status.mode, "Direct");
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
            mode: "Clean".to_string(),
        })
        .unwrap()
    {
        ResidentReply::Ack { ok, .. } => assert!(ok),
        other => panic!("expected Ack, got {other:?}"),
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
    for _ in 0..8 {
        if let Ok(ResidentResponse::Event { event, .. }) = sub.read_event() {
            match event {
                ResidentEvent::StateChanged { status }
                    if status.phase == DaemonPhase::Listening =>
                {
                    saw_listening = true;
                }
                ResidentEvent::ModeChanged { mode } if mode == "Clean" => {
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
fn daemon_without_preview_flag_refuses_simulated_start() {
    let tmp = tempfile::tempdir().unwrap();
    let socket = tmp.path().join("honest.sock");

    let daemon = ResidentDaemon::start(DaemonConfig {
        socket_path: socket.clone(),
        enable_pill: false,
        ..Default::default()
    })
    .unwrap();

    let mut cli = ResidentClient::connect(&socket).unwrap();
    match cli.send(ResidentCommand::Status).unwrap() {
        ResidentReply::Status { status } => assert!(!status.audio_attached),
        other => panic!("expected Status, got {other:?}"),
    }
    for cmd in [ResidentCommand::Start, ResidentCommand::Toggle] {
        match cli.send(cmd).unwrap() {
            ResidentReply::Error { code, .. } => assert_eq!(code, "audio_capture_unavailable"),
            other => panic!("expected audio_capture_unavailable, got {other:?}"),
        }
    }
    let _ = cli.send(ResidentCommand::Shutdown);
    daemon.wait_and_cleanup();
}
