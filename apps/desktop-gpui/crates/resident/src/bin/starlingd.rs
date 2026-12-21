//! `starlingd` — always-on lightweight resident daemon for Starling Desktop.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use starling_pill::PillThemeMode;
use starling_resident::{default_socket_path, export_contract_schema, DaemonConfig, ResidentDaemon};

static EXIT: AtomicBool = AtomicBool::new(false);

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
        "starlingd {} — Starling Desktop resident daemon

USAGE:
    starlingd [--socket <path>] [--no-pill] [--theme <dark|light|high-contrast>]
              [--mode <name>] [--allow-unverified] [--preview-lifecycle]
              [--export-schema] [--help] [--version]",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    let mut socket: Option<PathBuf> = None;
    let mut enable_pill = true;
    let mut theme_str = "dark".to_string();
    let mut mode = "Direct".to_string();
    let mut allow_unverified = false;
    let mut preview_lifecycle = false;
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
            "--no-pill" => enable_pill = false,
            "--theme" => {
                let Some(val) = args.next() else {
                    eprintln!("starlingd: --theme requires dark, light, or high-contrast");
                    std::process::exit(2);
                };
                theme_str = val;
            }
            "--mode" => {
                let Some(val) = args.next() else {
                    eprintln!("starlingd: --mode requires a mode name");
                    std::process::exit(2);
                };
                mode = val;
            }
            "--allow-unverified" => allow_unverified = true,
            "--preview-lifecycle" => preview_lifecycle = true,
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

    if export_schema {
        println!(
            "{}",
            serde_json::to_string_pretty(&export_contract_schema()).expect("valid schema json")
        );
        return;
    }

    let theme = match theme_str.to_ascii_lowercase().as_str() {
        "dark" => PillThemeMode::Dark,
        "light" => PillThemeMode::Light,
        "high-contrast" | "high_contrast" | "hc" => PillThemeMode::HighContrast,
        other => {
            eprintln!("starlingd: invalid --theme {other:?}; expected dark, light, or high-contrast");
            std::process::exit(2);
        }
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
        enable_pill,
        theme,
        mode,
        allow_unverified,
        preview_lifecycle,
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
