//! The notification-area icon. `starlingd` keeps running after its window
//! closes; this shows that it does, and whether it is recording.
//!
//! Linux uses a StatusNotifierItem and Windows `Shell_NotifyIcon`. Desktops
//! without a tray (GNOME without an extension) and macOS, whose menu bar
//! belongs to a process with an AppKit main loop, show nothing.

use std::sync::mpsc;

#[cfg(target_os = "linux")]
#[path = "tray/linux.rs"]
mod imp;
#[cfg(windows)]
#[path = "tray/windows.rs"]
mod imp;

/// What the user picked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrayAction {
    Open,
    ToggleDictation,
    Quit,
}

/// A running tray icon. Dropping it removes the icon.
pub struct Tray {
    #[cfg(any(target_os = "linux", windows))]
    inner: imp::Tray,
    recording: bool,
}

impl Tray {
    /// Offers `menu` and reports picks through `actions`. A click on the icon
    /// is [`TrayAction::Open`]. `None` where this platform has no tray for
    /// Starling.
    pub fn start(menu: Vec<TrayAction>, actions: mpsc::Sender<TrayAction>) -> Option<Self> {
        #[cfg(any(target_os = "linux", windows))]
        return Some(Self {
            inner: imp::Tray::start(menu, actions)?,
            recording: false,
        });
        #[cfg(not(any(target_os = "linux", windows)))]
        {
            drop((menu, actions));
            None
        }
    }

    pub fn set_recording(&mut self, recording: bool) {
        if self.recording == recording {
            return;
        }
        self.recording = recording;
        #[cfg(any(target_os = "linux", windows))]
        self.inner.set_recording(recording);
    }
}

#[cfg(any(target_os = "linux", windows))]
fn label(action: TrayAction, recording: bool) -> &'static str {
    match action {
        TrayAction::Open => "Open Starling",
        TrayAction::ToggleDictation if recording => "Stop dictation",
        TrayAction::ToggleDictation => "Start dictation",
        TrayAction::Quit => "Quit Starling",
    }
}

#[cfg(any(target_os = "linux", windows))]
fn tooltip(recording: bool) -> &'static str {
    if recording {
        "Starling is recording"
    } else {
        "Starling is ready"
    }
}

/// The icon as 64×64 RGBA, with a red dot while recording.
#[cfg(any(target_os = "linux", windows))]
fn icon(recording: bool) -> Vec<u8> {
    const SIZE: usize = 64;
    static PNG: &[u8] = include_bytes!("../../../../../assets/branding/starling-tray.png");
    let mut rgba = vec![0; SIZE * SIZE * 4];
    png::Decoder::new(std::io::Cursor::new(PNG))
        .read_info()
        .and_then(|mut reader| reader.next_frame(&mut rgba))
        .expect("the bundled tray icon is 64x64 RGBA");
    if recording {
        for (i, pixel) in rgba.chunks_exact_mut(4).enumerate() {
            let (dx, dy) = ((i % SIZE) as i32 - 48, (i / SIZE) as i32 - 48);
            match dx * dx + dy * dy {
                0..=169 => pixel.copy_from_slice(&[215, 40, 40, 255]),
                170..=256 => pixel.copy_from_slice(&[255, 255, 255, 255]),
                _ => {}
            }
        }
    }
    rgba
}
