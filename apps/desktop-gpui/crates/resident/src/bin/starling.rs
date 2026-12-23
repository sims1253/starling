//! `starling` CLI — thin IPC client for `starlingd`.

use std::path::PathBuf;

use starling_resident::{
    default_socket_path, export_contract_schema, CleanupTier, DictationMode, ResidentClient, ResidentCommand,
    ResidentReply, StagedTarget,
};

fn print_help() {
    println!(
        "starling {} — Control Starling Desktop resident daemon

USAGE:
    starling [--socket <path>] --toggle | --start | --stop | --cancel | --paste-last
    starling [--socket <path>] --start-staged <scratch|test>
    starling [--socket <path>] status [--json]
    starling [--socket <path>] check [--json]
    starling [--socket <path>] mode <direct|clean>
    starling [--socket <path>] tier <raw|polish|enhanced>
    starling [--socket <path>] pill <on|off> [dark|light|high_contrast]
    starling [--socket <path>] models [--json]
    starling [--socket <path>] devices [--json]
    starling [--socket <path>] backend <auto|cpu|gpu|cubecl-wgpu|cubecl-wgpu:discrete:0|...>
    starling [--socket <path>] select-model <id> [--backend <auto|cubecl-wgpu|vulkan|metal|cuda|rocm|cpu|...>]
    starling [--socket <path>] install-model <id> <path>
    starling [--socket <path>] delete-model <id>
    starling [--socket <path>] load-model | unload-model
    starling [--socket <path>] history [--offset N] [--limit N] [--json]
    starling [--socket <path>] get-take <capture-id> [--json]
    starling [--socket <path>] delete-take <capture-id>
    starling [--socket <path>] dictionary [--json]
    starling suggest-vocab [path] [--limit N] [--json]
    starling [--socket <path>] reprocess <capture-id> [--model <id>] [--mode <direct|clean>] [--tier <raw|polish|enhanced>] [--json]
    starling [--socket <path>] schema
    starling [--socket <path>] shutdown",
        env!("CARGO_PKG_VERSION")
    );
}

fn die(msg: &str) -> ! {
    eprintln!("starling: {msg}");
    std::process::exit(2);
}

fn main() {
    let mut socket: Option<PathBuf> = None;
    let mut flag_cmd: Option<ResidentCommand> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut json_out = false;
    let mut opt_backend: Option<String> = None;
    let mut opt_model: Option<String> = None;
    let mut opt_mode: Option<DictationMode> = None;
    let mut opt_tier: Option<CleanupTier> = None;
    let mut opt_offset: usize = 0;
    let mut opt_limit: Option<usize> = None;

    let set_flag = |slot: &mut Option<ResidentCommand>, cmd: ResidentCommand, name: &str| {
        if slot.is_some() {
            die(&format!("conflicting action flag {name}"));
        }
        *slot = Some(cmd);
    };

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--socket" => {
                let val = args.next().unwrap_or_else(|| die("--socket requires a path"));
                socket = Some(PathBuf::from(val));
            }
            "--backend" => {
                opt_backend = Some(args.next().unwrap_or_else(|| die("--backend requires a value")));
            }
            "--model" => {
                opt_model = Some(args.next().unwrap_or_else(|| die("--model requires an id")));
            }
            "--mode" => {
                let raw = args.next().unwrap_or_else(|| die("--mode requires direct or clean"));
                opt_mode = Some(DictationMode::parse(&raw).unwrap_or_else(|| die(&format!("invalid --mode {raw:?}"))));
            }
            "--tier" => {
                let raw = args.next().unwrap_or_else(|| die("--tier requires raw, polish, or enhanced"));
                opt_tier = Some(CleanupTier::parse(&raw).unwrap_or_else(|| die(&format!("invalid --tier {raw:?}"))));
            }
            "--offset" => {
                let raw = args.next().unwrap_or_else(|| die("--offset requires a number"));
                opt_offset = raw.parse().unwrap_or_else(|_| die(&format!("invalid --offset {raw:?}")));
            }
            "--limit" => {
                let raw = args.next().unwrap_or_else(|| die("--limit requires a number"));
                opt_limit = Some(raw.parse().unwrap_or_else(|_| die(&format!("invalid --limit {raw:?}"))));
            }
            "--toggle" => set_flag(&mut flag_cmd, ResidentCommand::Toggle, "--toggle"),
            "--start" => set_flag(&mut flag_cmd, ResidentCommand::Start, "--start"),
            "--start-staged" => {
                let raw = args.next().unwrap_or_else(|| die("--start-staged requires scratch or test"));
                let target = match raw.to_ascii_lowercase().as_str() {
                    "scratch" => StagedTarget::Scratch,
                    "test" => StagedTarget::Test,
                    _ => die(&format!("invalid --start-staged target {raw:?}; expected scratch or test")),
                };
                set_flag(&mut flag_cmd, ResidentCommand::StartStaged { target }, "--start-staged");
            }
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
            other if other.starts_with('-') => die(&format!("unknown flag {other:?}")),
            other => positional.push(other.to_string()),
        }
    }

    let cmd = if let Some(cmd) = flag_cmd {
        if !positional.is_empty() {
            die(&format!("unexpected positional arguments with action flag: {:?}", positional));
        }
        cmd
    } else {
        match positional.first().map(String::as_str) {
            None | Some("status") => ResidentCommand::Status,
            Some("check") => ResidentCommand::SystemCheck,
            Some("mode") => {
                let raw = positional.get(1).unwrap_or_else(|| die("`mode` requires direct or clean"));
                let mode = DictationMode::parse(raw).unwrap_or_else(|| die(&format!("invalid mode {raw:?}")));
                ResidentCommand::SetMode { mode }
            }
            Some("tier") => {
                let raw = positional.get(1).unwrap_or_else(|| die("`tier` requires raw, polish, or enhanced"));
                let tier = CleanupTier::parse(raw).unwrap_or_else(|| die(&format!("invalid tier {raw:?}")));
                ResidentCommand::SetCleanupTier { tier }
            }
            Some("pill") => {
                let state = positional.get(1).unwrap_or_else(|| die("`pill` requires on or off"));
                let enabled = match state.to_ascii_lowercase().as_str() {
                    "on" | "true" | "enabled" => true,
                    "off" | "false" | "disabled" => false,
                    _ => die(&format!("invalid pill state {state:?}; expected on or off")),
                };
                let theme = positional.get(2).cloned().unwrap_or_else(|| "dark".to_string());
                ResidentCommand::SetPill { enabled, theme }
            }
            Some("models") => ResidentCommand::ListModels,
            Some("devices") => ResidentCommand::ListComputeDevices,
            Some("backend") => {
                let backend = positional
                    .get(1)
                    .unwrap_or_else(|| die("`backend` requires a backend or device selector (e.g. auto, cpu, gpu)"));
                ResidentCommand::SetBackend {
                    backend: backend.clone(),
                }
            }
            Some("select-model") => {
                let model_id = positional.get(1).unwrap_or_else(|| die("`select-model` requires a model id"));
                ResidentCommand::SelectModel {
                    model_id: model_id.clone(),
                    backend: opt_backend,
                }
            }
            Some("install-model") => {
                let model_id = positional.get(1).unwrap_or_else(|| die("`install-model` requires <id> <path>"));
                let src = positional.get(2).map(|raw| {
                    let p = PathBuf::from(raw);
                    if p.is_relative() {
                        p.canonicalize()
                            .map(|c| c.display().to_string())
                            .unwrap_or_else(|_| raw.clone())
                    } else {
                        raw.clone()
                    }
                });
                ResidentCommand::InstallModel {
                    model_id: model_id.clone(),
                    source_path: src,
                }
            }
            Some("delete-model") => {
                let model_id = positional.get(1).unwrap_or_else(|| die("`delete-model` requires a model id"));
                ResidentCommand::DeleteModel { model_id: model_id.clone() }
            }
            Some("load-model") => ResidentCommand::LoadModel,
            Some("unload-model") => ResidentCommand::UnloadModel,
            Some("history") => ResidentCommand::ListHistory {
                offset: opt_offset,
                limit: opt_limit.unwrap_or(25),
            },
            Some("get-take") => {
                let capture_id = positional.get(1).unwrap_or_else(|| die("`get-take` requires a capture id"));
                ResidentCommand::GetTake {
                    capture_id: capture_id.clone(),
                }
            }
            Some("delete-take") => {
                let capture_id = positional.get(1).unwrap_or_else(|| die("`delete-take` requires a capture id"));
                ResidentCommand::DeleteTake {
                    capture_id: capture_id.clone(),
                }
            }
            Some("dictionary") => ResidentCommand::GetDictionary,
            Some("suggest-vocab") => {
                let target = positional
                    .get(1)
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from("."));
                let opts = starling_dictation::vocab_miner::VocabMineOptions {
                    max_suggestions: opt_limit
                        .unwrap_or(starling_dictation::vocab_miner::DEFAULT_MAX_SUGGESTIONS),
                    ..Default::default()
                };
                match starling_dictation::vocab_miner::mine_repo_vocab(&target, &opts) {
                    Ok(report) => {
                        if json_out {
                            println!("{}", serde_json::to_string_pretty(&report).unwrap());
                        } else {
                            println!(
                                "Scanned {} files ({} skipped) in {} — opt-in suggestions only (dictionary not modified):",
                                report.files_scanned,
                                report.files_skipped,
                                report.root.display()
                            );
                            for s in &report.suggestions {
                                println!(
                                    "  {:<32} [{:?}] ({} files, {} hits)  hint: \"{}\" -> \"{}\"",
                                    s.term,
                                    s.kind,
                                    s.file_count,
                                    s.occurrences,
                                    s.hint.word,
                                    s.hint.replacement
                                );
                            }
                        }
                        return;
                    }
                    Err(err) => {
                        eprintln!("starling: suggest-vocab: {err}");
                        std::process::exit(1);
                    }
                }
            }
            Some("reprocess") => {
                let capture_id = positional.get(1).unwrap_or_else(|| die("`reprocess` requires a capture id"));
                ResidentCommand::ReprocessTake {
                    capture_id: capture_id.clone(),
                    model_id: opt_model,
                    mode: opt_mode,
                    tier: opt_tier,
                }
            }
            Some("schema") => {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&export_contract_schema())
                        .expect("valid schema json")
                );
                return;
            }
            Some("shutdown") => ResidentCommand::Shutdown,
            Some(other) => die(&format!("unknown command {other:?}")),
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
                        "phase: {} | mode: {} | tier: {} | model: {} ({}) | backend: {} | vad: {} | pill: {} ({}) | a11y: {} ({}) | rss: {} | pid: {}",
                        status.phase.as_str(),
                        status.mode.as_str(),
                        status.cleanup_tier.as_str(),
                        status.active_model_id.as_deref().unwrap_or("none"),
                        if status.model_loaded { "loaded" } else { "unloaded" },
                        status.engine_backend,
                        status.vad_backend,
                        status.pill_placement,
                        if status.pill_enabled { status.pill_theme.as_str() } else { "off" },
                        status.a11y_backend,
                        if status.a11y_available { "ready" } else { "unavailable" },
                        rss,
                        status.pid
                    );
                }
                ResidentReply::ComputeDevices { devices } => {
                    for d in devices {
                        println!("  {:<28} [{}] {}", d.id, d.backend, d.label);
                    }
                }
                ResidentReply::Models {
                    models,
                    active_backend,
                    active_device,
                    model_loaded,
                    ..
                } => {
                    println!(
                        "backend: {active_backend} ({}) | loaded: {model_loaded}",
                        active_device.as_deref().unwrap_or("none")
                    );
                    for m in models {
                        let mark = if m.active { "*" } else { " " };
                        println!(
                            "{mark} {:<14} [{:?}] {}",
                            m.id, m.install, m.label
                        );
                    }
                }
                ResidentReply::History { takes, total, offset } => {
                    println!("history ({} total, offset {offset}):", total);
                    for t in takes {
                        println!(
                            "  {} [{} / {}] {}ms: {}",
                            t.id, t.status, t.audio_format, t.duration_ms, t.raw_text
                        );
                    }
                }
                ResidentReply::Reprocessed {
                    text,
                    tier_used,
                    fallback_reason,
                    ..
                } => {
                    println!("[{}] {text}", tier_used.as_str());
                    if let Some(reason) = fallback_reason {
                        println!("  fallback: {reason}");
                    }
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
