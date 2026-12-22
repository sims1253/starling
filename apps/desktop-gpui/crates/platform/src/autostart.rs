//! Starts a program when the user logs in, through whatever each OS shows in
//! its own startup settings: an XDG autostart entry, a macOS launch agent, or
//! the Windows `Run` key. The OS holds the setting, so there is no second copy
//! to disagree with it.

use std::path::Path;

/// Whether Starling starts at login.
pub fn is_enabled() -> bool {
    imp::program().is_some()
}

/// Runs `command` (a program and its arguments) at every login.
pub fn enable(command: &[&str]) -> Result<(), String> {
    imp::enable(command)
}

pub fn disable() -> Result<(), String> {
    imp::disable()
}

/// Points an existing entry at `command` when the program it names is gone,
/// as happens when a portable copy is moved or replaced.
pub fn repair(command: &[&str]) {
    if imp::program().is_some_and(|program| !Path::new(&program).exists()) {
        if let Err(err) = enable(command) {
            log::warn!("could not repair start at login: {err}");
        }
    }
}

#[cfg(not(windows))]
fn removed(result: std::io::Result<()>) -> Result<(), String> {
    match result {
        Err(err) if err.kind() != std::io::ErrorKind::NotFound => Err(err.to_string()),
        _ => Ok(()),
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use crate::xdg_entry::{self, APP_ID};
    use std::path::PathBuf;

    fn dir() -> Option<PathBuf> {
        Some(dirs::config_dir()?.join("autostart"))
    }

    fn file() -> Option<PathBuf> {
        Some(dir()?.join(format!("{APP_ID}.desktop")))
    }

    pub fn program() -> Option<String> {
        let entry = std::fs::read_to_string(file()?).ok()?;
        // Desktops switch an entry off by editing it.
        let off = |line: &str| matches!(line, "Hidden=true" | "X-GNOME-Autostart-enabled=false");
        (!entry.lines().any(off))
            .then(|| xdg_entry::program(&entry))
            .flatten()
    }

    pub fn enable(command: &[&str]) -> Result<(), String> {
        let dir = dir().ok_or("no configuration directory")?;
        xdg_entry::write(&dir, command).map_err(|err| format!("{}: {err}", dir.display()))
    }

    pub fn disable() -> Result<(), String> {
        super::removed(std::fs::remove_file(
            file().ok_or("no configuration directory")?,
        ))
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use std::path::PathBuf;

    const LABEL: &str = "dev.starling.starlingd";

    fn file() -> Option<PathBuf> {
        Some(dirs::home_dir()?.join(format!("Library/LaunchAgents/{LABEL}.plist")))
    }

    fn escape(text: &str) -> String {
        text.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
    }

    pub fn program() -> Option<String> {
        let plist = std::fs::read_to_string(file()?).ok()?;
        let arguments = plist.split_once("<array>")?.1;
        let program = arguments
            .split_once("<string>")?
            .1
            .split_once("</string>")?
            .0;
        Some(
            program
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&amp;", "&"),
        )
    }

    pub fn enable(command: &[&str]) -> Result<(), String> {
        let file = file().ok_or("no home directory")?;
        let arguments: String = command
            .iter()
            .map(|arg| format!("<string>{}</string>", escape(arg)))
            .collect();
        let plist = format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
             <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \
             \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
             <plist version=\"1.0\"><dict>\n\
             <key>Label</key><string>{LABEL}</string>\n\
             <key>ProgramArguments</key><array>{arguments}</array>\n\
             <key>RunAtLoad</key><true/>\n\
             <key>LimitLoadToSessionType</key><string>Aqua</string>\n\
             </dict></plist>\n"
        );
        file.parent()
            .map_or(Ok(()), std::fs::create_dir_all)
            .and_then(|()| std::fs::write(&file, plist))
            .map_err(|err| format!("{}: {err}", file.display()))
    }

    pub fn disable() -> Result<(), String> {
        super::removed(std::fs::remove_file(file().ok_or("no home directory")?))
    }
}

#[cfg(windows)]
mod imp {
    use std::ptr::null_mut;
    use windows_sys::Win32::Foundation::{ERROR_FILE_NOT_FOUND, ERROR_SUCCESS};
    use windows_sys::Win32::System::Registry::{
        HKEY_CURRENT_USER, REG_SZ, RRF_RT_REG_SZ, RegDeleteKeyValueW, RegGetValueW, RegSetKeyValueW,
    };

    const KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
    const NAME: &str = "Starling";
    /// starlingd is a console program; this keeps its window from appearing.
    const HEADLESS: &str = "conhost.exe --headless ";

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain([0]).collect()
    }

    pub fn program() -> Option<String> {
        let mut value = vec![0u16; 4096];
        let mut bytes = (value.len() * 2) as u32;
        let status = unsafe {
            RegGetValueW(
                HKEY_CURRENT_USER,
                wide(KEY).as_ptr(),
                wide(NAME).as_ptr(),
                RRF_RT_REG_SZ,
                null_mut(),
                value.as_mut_ptr().cast(),
                &mut bytes,
            )
        };
        if status != ERROR_SUCCESS {
            return None;
        }
        let text = String::from_utf16_lossy(&value[..(bytes as usize / 2).saturating_sub(1)]);
        let command = text.strip_prefix(HEADLESS)?.strip_prefix('"')?;
        Some(command.split_once('"')?.0.to_string())
    }

    pub fn enable(command: &[&str]) -> Result<(), String> {
        // Windows paths cannot contain quotes.
        let command: Vec<String> = command.iter().map(|arg| format!("\"{arg}\"")).collect();
        let value = wide(&format!("{HEADLESS}{}", command.join(" ")));
        let status = unsafe {
            RegSetKeyValueW(
                HKEY_CURRENT_USER,
                wide(KEY).as_ptr(),
                wide(NAME).as_ptr(),
                REG_SZ,
                value.as_ptr().cast(),
                (value.len() * 2) as u32,
            )
        };
        check(status)
    }

    pub fn disable() -> Result<(), String> {
        let status = unsafe {
            RegDeleteKeyValueW(HKEY_CURRENT_USER, wide(KEY).as_ptr(), wide(NAME).as_ptr())
        };
        if status == ERROR_FILE_NOT_FOUND {
            return Ok(());
        }
        check(status)
    }

    fn check(status: u32) -> Result<(), String> {
        if status == ERROR_SUCCESS {
            Ok(())
        } else {
            Err(std::io::Error::from_raw_os_error(status as i32).to_string())
        }
    }
}
