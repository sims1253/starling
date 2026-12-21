//! `starling` CLI — thin IPC client for `starlingd`.
//!
//! Supports `--toggle`, `--start`, `--stop`, `--cancel`, `--paste-last`,
//! `status [--json]`, `check [--json]`, `mode <name>`, `schema`, and `shutdown`.

use std::path::PathBuf;

use starling_resident::{
    default_socket_path, export_contract_schema, ResidentClient, ResidentCommand, ResidentReply,
};

fn print_help() {
    println!(
        "starling {} — Control Starling Desktop resident daemon

USAGE:
    starling [--socket <path>] --toggle | --start | --stop | --cancel | --paste-last
    starling [--socket <path>] status [--json]
    starling [--socket <path>] check [--json]
    starling [--socket <path>] mode <name>
    starling schema
    starling [--socket <path>] shutdown",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() {
    let mut socket: Option<PathBuf> = None;
    let mut flag_cmd: Option<ResidentCommand> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut json_out = false;

    let set_flag = |slot: &mut Option<ResidentCommand>, cmd: ResidentCommand, name: &str| {
        if slot.is_some() {
            eprintln!("starling: conflicting action flag {name}");
            std::process::exit(2);
        }
        *slot = Some(cmd);
    };

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--socket" => {
                let Some(val) = args.next() else {
                    eprintln!("starling: --socket requires a path");
                    std::process::exit(2);
                };
                socket = Some(PathBuf::from(val));
            }
            "--toggle" => set_flag(&mut flag_cmd, ResidentCommand::Toggle, "--toggle"),
            "--start" => set_flag(&mut flag_cmd, ResidentCommand::Start, "--start"),
            "--stop" => set_flag(&mut flag_cmd, ResidentCommand::Stop, "--stop"),
            "--cancel" => set_flag(&mut flag_cmd, ResidentCommand::Cancel, "--cancel"),
            "--paste-last" => set_flag(&mut flag_cmd, ResidentCommand::PasteLast, "--paste-last"),
            "--json" => json_out = true,
            "--help" | "-h" => {
                print_help();
                return;
            }
            "--version" | "-V" => {
                println!("starling {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            other if other.starts_with('-') => {
                eprintln!("starling: unknown flag {other:?}");
                std::process::exit(2);
            }
            other => positional.push(other.to_string()),
        }
    }

    let cmd = if let Some(cmd) = flag_cmd {
        if !positional.is_empty() {
            eprintln!("starling: unexpected positional arguments with action flag: {:?}", positional);
            std::process::exit(2);
        }
        cmd
    } else {
        match positional.first().map(String::as_str) {
            None => ResidentCommand::Status,
            Some("status") => {
                if positional.len() > 1 {
                    eprintln!("starling: `status` takes no extra arguments");
                    std::process::exit(2);
                }
                ResidentCommand::Status
            }
            Some("check") => {
                if positional.len() > 1 {
                    eprintln!("starling: `check` takes no extra arguments");
                    std::process::exit(2);
                }
                ResidentCommand::SystemCheck
            }
            Some("mode") => {
                if positional.len() != 2 {
                    eprintln!("starling: `mode` requires exactly one mode name");
                    std::process::exit(2);
                }
                ResidentCommand::SetMode {
                    mode: positional[1].clone(),
                }
            }
            Some("schema") => {
                if positional.len() > 1 {
                    eprintln!("starling: `schema` takes no extra arguments");
                    std::process::exit(2);
                }
                println!(
                    "{}",
                    serde_json::to_string_pretty(&export_contract_schema())
                        .expect("valid schema json")
                );
                return;
            }
            Some("shutdown") => {
                if positional.len() > 1 {
                    eprintln!("starling: `shutdown` takes no extra arguments");
                    std::process::exit(2);
                }
                ResidentCommand::Shutdown
            }
            Some(other) => {
                eprintln!("starling: unknown command {other:?}");
                std::process::exit(2);
            }
        }
    };

    let socket = socket.unwrap_or_else(default_socket_path);
    let mut client = match ResidentClient::connect(&socket) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("starling: {err}");
            std::process::exit(1);
        }
    };

    match client.send(cmd) {
        Ok(reply) => {
            if json_out {
                let exit_code = match &reply {
                    ResidentReply::SystemCheck { report } if !report.ok => 1,
                    ResidentReply::Error { .. } => 1,
                    ResidentReply::Ack { ok: false, .. } => 1,
                    _ => 0,
                };
                match reply {
                    ResidentReply::Status { status } => {
                        println!("{}", serde_json::to_string_pretty(&status).unwrap());
                    }
                    ResidentReply::SystemCheck { report } => {
                        println!("{}", serde_json::to_string_pretty(&report).unwrap());
                    }
                    other => println!("{}", serde_json::to_string_pretty(&other).unwrap()),
                }
                if exit_code != 0 {
                    std::process::exit(exit_code);
                }
                return;
            }
            match reply {
                ResidentReply::Ack { ok, message } => {
                    if let Some(m) = message {
                        println!("{m}");
                    } else if ok {
                        println!("ok");
                    }
                    if !ok {
                        std::process::exit(1);
                    }
                }
                ResidentReply::Status { status } => {
                    let rss = status
                        .resident_rss_bytes
                        .map(|b| format!("{:.1} MB", b as f64 / (1024.0 * 1024.0)))
                        .unwrap_or_else(|| "n/a".to_string());
                    println!(
                        "phase: {} | mode: {} | pill: {} | a11y: {} ({}) | rss: {} | pid: {}",
                        status.phase.as_str(),
                        status.mode,
                        status.pill_placement,
                        status.a11y_backend,
                        if status.a11y_available { "ready" } else { "unavailable" },
                        rss,
                        status.pid
                    );
                }
                ResidentReply::SystemCheck { report } => {
                    for line in report.lines {
                        println!("[{}] {}: {}", line.verdict, line.topic, line.summary);
                        if let Some(fix) = line.fix {
                            println!("    fix: {fix}");
                        }
                    }
                    if !report.ok {
                        std::process::exit(1);
                    }
                }
                ResidentReply::Error { code, message } => {
                    eprintln!("starling: {code}: {message}");
                    std::process::exit(1);
                }
                other => println!("{other:?}"),
            }
        }
        Err(err) => {
            eprintln!("starling: {err}");
            std::process::exit(1);
        }
    }
}
