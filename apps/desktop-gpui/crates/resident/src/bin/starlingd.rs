//! `starlingd` — always-on lightweight resident daemon for Starling Desktop.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use starling_pill::PillThemeMode;
use starling_resident::models::default_data_dir;
use starling_resident::{default_socket_path, export_contract_schema, DaemonConfig, DictationMode, ResidentDaemon};

static EXIT: AtomicBool = AtomicBool::new(false);

struct StderrLogger;

impl log::Log for StderrLogger {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= log::Level::Info
    }

    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata()) {
            eprintln!("starlingd [{}] {}: {}", record.level(), record.target(), record.args());
        }
    }

    fn flush(&self) {}
}

static LOGGER: StderrLogger = StderrLogger;

#[cfg(unix)]
extern "C" fn on_signal(_sig: i32) {
    EXIT.store(true, Ordering::SeqCst);
}

#[cfg(windows)]
unsafe extern "system" fn on_console_ctrl(_ctrl_type: u32) -> i32 {
    EXIT.store(true, Ordering::SeqCst);
    1
}

fn print_help() {
    println!(
        "starlingd {} — Starling Desktop resident daemon (pure-Rust CubeCL engine, zero GGML)

USAGE:
    starlingd [--socket <path>] [--data-dir <path>] [--no-pill]
              [--theme <dark|light|high-contrast>] [--mode <direct|clean>]
              [--hotkey <spec>] [--no-hotkeys] [--no-tray]
              [--idle-evict-secs <secs>]
              [--allow-unverified] [--preview-lifecycle]
              [--probe-gpu [--backend <name>]] [--export-schema] [--help] [--version]",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    let _ = log::set_logger(&LOGGER).map(|()| log::set_max_level(log::LevelFilter::Info));

    let mut socket: Option<PathBuf> = None;
    let mut data_dir: Option<PathBuf> = None;
    let mut enable_pill: Option<bool> = None;
    let mut theme_opt: Option<String> = None;
    let mut mode: Option<DictationMode> = None;
    let mut hotkey: Option<String> = None;
    let mut enable_hotkeys = true;
    let mut enable_tray = true;
    let mut idle_evict_secs: u64 = 5 * 60;
    let mut allow_unverified = false;
    let mut preview_lifecycle = false;
    let mut probe_gpu = false;
    let mut probe_backend: Option<String> = None;
    let mut export_schema = false;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--socket" => {
                let Some(val) = args.next() else {
                    eprintln!("starlingd: --socket requires a path");
                    std::process::exit(2);
                };
                socket = Some(PathBuf::from(val));
            }
            "--data-dir" => {
                let Some(val) = args.next() else {
                    eprintln!("starlingd: --data-dir requires a path");
                    std::process::exit(2);
                };
                data_dir = Some(PathBuf::from(val));
            }
            "--no-pill" => enable_pill = Some(false),
            "--theme" => {
                let Some(val) = args.next() else {
                    eprintln!("starlingd: --theme requires dark, light, or high-contrast");
                    std::process::exit(2);
                };
                theme_opt = Some(val);
            }
            "--mode" => {
                let Some(val) = args.next() else {
                    eprintln!("starlingd: --mode requires direct or clean");
                    std::process::exit(2);
                };
                mode = DictationMode::parse(&val);
                if mode.is_none() {
                    eprintln!("starlingd: invalid --mode {val:?}; expected direct or clean");
                    std::process::exit(2);
                }
            }
            "--hotkey" => {
                let Some(val) = args.next() else {
                    eprintln!("starlingd: --hotkey requires a shortcut spec (e.g. Ctrl+Shift+Space)");
                    std::process::exit(2);
                };
                hotkey = Some(val);
            }
            "--no-hotkeys" => enable_hotkeys = false,
            "--no-tray" => enable_tray = false,
            "--idle-evict-secs" => {
                let Some(val) = args.next() else {
                    eprintln!("starlingd: --idle-evict-secs requires a number");
                    std::process::exit(2);
                };
                idle_evict_secs = match val.parse::<u64>() {
                    Ok(v) => v,
                    Err(_) => {
                        eprintln!("starlingd: invalid --idle-evict-secs {val:?}");
                        std::process::exit(2);
                    }
                };
            }
            "--allow-unverified" => allow_unverified = true,
            "--preview-lifecycle" => preview_lifecycle = true,
            "--probe-gpu" => probe_gpu = true,
            "--backend" => {
                let Some(val) = args.next() else {
                    eprintln!("starlingd: --backend requires a backend name");
                    std::process::exit(2);
                };
                probe_backend = Some(val);
            }
            "--export-schema" => export_schema = true,
            "--help" | "-h" => {
                print_help();
                return;
            }
            "--version" | "-V" => {
                println!("starlingd {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            other => {
                eprintln!("starlingd: unknown argument {other:?}");
                std::process::exit(2);
            }
        }
    }

    if probe_gpu {
        use std::io::Write;
        let pref = match probe_backend.as_deref() {
            None => None,
            Some(raw) => match starling_resident::models::BackendPreference::parse(raw) {
                Some(p) => Some(p),
                None => {
                    let report = starling_resident::gpu_probe::GpuProbeReport::fallback(format!(
                        "unknown backend {raw:?}"
                    ));
                    println!(
                        "{}",
                        serde_json::to_string(&report).expect("valid gpu probe json")
                    );
                    let _ = std::io::stdout().flush();
                    std::process::exit(2);
                }
            },
        };
        let report = starling_resident::gpu_probe::run_in_process_probe(pref.as_ref());
        println!(
            "{}",
            serde_json::to_string(&report).expect("valid gpu probe json")
        );
        let _ = std::io::stdout().flush();
        // Exit immediately so buggy Vulkan/wgpu `atexit` destructors cannot
        // segfault after a successful probe.
        std::process::exit(0);
    }

    if export_schema {
        println!(
            "{}",
            serde_json::to_string_pretty(&export_contract_schema()).expect("valid schema json")
        );
        return;
    }

    let theme = match theme_opt.as_deref() {
        None => None,
        Some(t) => match t.to_ascii_lowercase().as_str() {
            "dark" => Some(PillThemeMode::Dark),
            "light" => Some(PillThemeMode::Light),
            "high-contrast" | "high_contrast" | "hc" => Some(PillThemeMode::HighContrast),
            other => {
                eprintln!(
                    "starlingd: invalid --theme {other:?}; expected dark, light, or high-contrast"
                );
                std::process::exit(2);
            }
        },
    };

    #[cfg(unix)]
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = on_signal as *const () as usize;
        libc::sigemptyset(&mut sa.sa_mask);
        sa.sa_flags = 0;
        libc::sigaction(libc::SIGINT, &sa, std::ptr::null_mut());
        libc::sigaction(libc::SIGTERM, &sa, std::ptr::null_mut());
    }
    #[cfg(windows)]
    unsafe {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn SetConsoleCtrlHandler(
                handler: Option<unsafe extern "system" fn(u32) -> i32>,
                add: i32,
            ) -> i32;
        }
        let _ = SetConsoleCtrlHandler(Some(on_console_ctrl), 1);
    }

    let config = DaemonConfig {
        socket_path: socket.unwrap_or_else(default_socket_path),
        data_dir: data_dir.unwrap_or_else(default_data_dir),
        enable_pill,
        theme,
        mode,
        allow_unverified,
        preview_lifecycle,
        hotkey,
        enable_hotkeys,
        enable_tray,
        idle_evict_after: Duration::from_secs(idle_evict_secs),
        ..Default::default()
    };

    let daemon = match ResidentDaemon::start(config) {
        Ok(d) => d,
        Err(err) => {
            eprintln!("starlingd: {err}");
            std::process::exit(1);
        }
    };

    eprintln!(
        "starlingd: listening on {} (pid {})",
        daemon.socket_path().display(),
        std::process::id()
    );

    while !EXIT.load(Ordering::SeqCst) && !daemon.is_shutting_down() {
        std::thread::sleep(Duration::from_millis(100));
    }

    daemon.wait_and_cleanup();
}
