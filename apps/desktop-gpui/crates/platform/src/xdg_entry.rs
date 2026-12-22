//! XDG desktop entries for programs Starling registers with the desktop.

use std::path::Path;

/// The desktop's name for Starling, and the base name of its entry files.
pub(crate) const APP_ID: &str = "dev.starling.Starling";

/// A hidden entry that runs `command`.
pub(crate) fn desktop_entry(command: &[&str]) -> String {
    let exec: Vec<String> = command.iter().copied().map(quote).collect();
    format!(
        "[Desktop Entry]\nType=Application\nName=Starling\nComment=Dictation on this \
         machine\nExec={}\nTerminal=false\nNoDisplay=true\n",
        exec.join(" ")
    )
}

/// The program an entry written by [`desktop_entry`] runs.
pub(crate) fn program(entry: &str) -> Option<String> {
    let exec = entry
        .lines()
        .find_map(|line| line.strip_prefix("Exec=\""))?;
    let mut program = String::new();
    let mut chars = exec.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(program),
            '\\' if chars.peek() == Some(&'\\') => {
                chars.next();
                // `\\` is one string-level backslash, which quotes the next character.
                match chars.next()? {
                    '\\' => {
                        chars.next();
                        program.push('\\');
                    }
                    quoted => program.push(quoted),
                }
            }
            '%' => {
                chars.next();
                program.push('%');
            }
            c => program.push(c),
        }
    }
    None
}

/// Quotes one `Exec` argument. A backslash is doubled because the value is
/// unescaped once as a string and once more as a quoted argument.
fn quote(arg: &str) -> String {
    let mut quoted = String::from('"');
    for c in arg.chars() {
        match c {
            '"' | '`' | '$' => quoted.extend(['\\', '\\', c]),
            '\\' => quoted.push_str("\\\\\\\\"),
            '%' => quoted.push_str("%%"),
            c => quoted.push(c),
        }
    }
    quoted.push('"');
    quoted
}

pub(crate) fn write(dir: &Path, command: &[&str]) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(
        dir.join(format!("{APP_ID}.desktop")),
        desktop_entry(command),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_command_survives_quoting() {
        for path in [
            "/opt/starling/starlingd",
            r#"/opt/my "$star\ling"/100%/`d`"#,
        ] {
            assert_eq!(
                program(&desktop_entry(&[path, "--socket", "/a b"])).as_deref(),
                Some(path)
            );
        }
        assert!(desktop_entry(&["/a$b"]).contains(r#"Exec="/a\\$b""#));
    }
}
