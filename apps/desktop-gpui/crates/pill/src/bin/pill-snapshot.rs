//! Renders PNG snapshots of every key pill state across Dark, Light, and
//! High-Contrast themes so visual polish can be reviewed directly.

use std::path::PathBuf;

use starling_pill::{save_png, PillPhase, PillRenderer, PillState, PillThemeMode};

fn main() {
    let out_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/pill-snapshots"));

    let scale = std::env::args()
        .nth(2)
        .map(|arg| arg.parse::<f32>().expect("numeric display scale"))
        .unwrap_or(2.0);
    let mut renderer = PillRenderer::default();
    let themes = [
        ("dark", PillThemeMode::Dark),
        ("light", PillThemeMode::Light),
        ("hc", PillThemeMode::HighContrast),
    ];

    let sample_wave = vec![
        0.12, 0.25, 0.42, 0.68, 0.85, 0.62, 0.94, 0.78, 0.50, 0.72, 0.45, 0.28, 0.16, 0.08,
    ];

    let cases: Vec<(&str, PillState)> = vec![
        (
            "listening",
            PillState {
                phase: PillPhase::Listening,
                waveform: sample_wave.clone(),
                level: 0.74,
                elapsed_ms: 4_200,
                mode_badge: "Direct".into(),
                context_badge: Some("kitty".into()),
                frame_time_s: 0.4,
                ..Default::default()
            },
        ),
        (
            "idle",
            PillState {
                phase: PillPhase::Listening,
                context_badge: Some("WindowsTerminal".into()),
                elapsed_ms: 642_000,
                frame_time_s: 0.8,
                ..Default::default()
            },
        ),
        (
            "long-preview",
            PillState {
                phase: PillPhase::Listening,
                waveform: sample_wave.clone(),
                context_badge: Some("LibreOffice".into()),
                stable_preview: "The next time we review the project, let’s start with the transcript and check that every line stays readable while".into(),
                live_preview: "new words are still arriving.".into(),
                placement_note: Some("GNOME manages pill placement (no layer-shell)".into()),
                elapsed_ms: 75_100,
                ..Default::default()
            },
        ),
        (
            "live-text",
            PillState {
                phase: PillPhase::Listening,
                waveform: sample_wave,
                level: 0.62,
                elapsed_ms: 11_800,
                mode_badge: "Clean".into(),
                context_badge: Some("Code".into()),
                stable_preview: "Ship the resident daemon today and verify".into(),
                live_preview: "the floating pill on dark and light".into(),
                frame_time_s: 0.9,
                ..Default::default()
            },
        ),
        (
            "processing",
            PillState {
                phase: PillPhase::Processing,
                waveform: vec![0.2; 14],
                elapsed_ms: 8_100,
                mode_badge: "Direct".into(),
                frame_time_s: 1.2,
                ..Default::default()
            },
        ),
        (
            "delivered",
            PillState {
                phase: PillPhase::Delivered,
                waveform: vec![0.0; 14],
                elapsed_ms: 6_400,
                mode_badge: "Direct".into(),
                context_badge: Some("Slack".into()),
                ..Default::default()
            },
        ),
        (
            "failed",
            PillState {
                phase: PillPhase::Failed,
                waveform: vec![0.0; 14],
                elapsed_ms: 9_300,
                mode_badge: "Direct".into(),
                detail: Some("Target window changed — text saved for Paste Last.".into()),
                ..Default::default()
            },
        ),
        (
            "gnome-fallback",
            PillState {
                phase: PillPhase::Listening,
                waveform: vec![0.18, 0.35, 0.62, 0.80, 0.55, 0.72, 0.48, 0.30, 0.22, 0.40, 0.66, 0.38, 0.20, 0.10],
                elapsed_ms: 3_100,
                mode_badge: "Direct".into(),
                placement_note: Some("GNOME manages pill placement (no layer-shell)".into()),
                frame_time_s: 0.6,
                ..Default::default()
            },
        ),
    ];

    for (theme_name, mode) in themes {
        for (case_name, base) in &cases {
            let mut state = base.clone();
            state.theme = mode;
            let pixmap = renderer.render(&state, scale);
            let path = out_dir.join(format!("{theme_name}-{case_name}.png"));
            save_png(&pixmap, &path).expect("write snapshot png");
            println!("wrote {}", path.display());
        }
    }
}
