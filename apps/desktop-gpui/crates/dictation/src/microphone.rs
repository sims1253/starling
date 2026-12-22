//! Microphone selection: which capture device a take opens, why, and how
//! the capture path explains an input that is missing, refused, dead or
//! silent.
//!
//! The user's preference ("follow the system default" or one named device)
//! is only ever changed by the user. Each take resolves it once, at start,
//! into an [`InputRoute`]: the preferred device when it is listed,
//! otherwise the system default with a visible [`InputRoute::notice`]. A
//! running take is never moved to another device; one that disappears
//! mid-take surfaces as a fatal [`crate::recorder::RecorderFault`].
//!
//! Device identity is currently the host's device name, so two devices
//! reporting the same name resolve to the first one listed. CPAL
//! exposes stable IDs; adopting them requires migrating saved preferences.

use cpal::traits::{DeviceTrait, HostTrait};

/// A peak (|sample|, 0..=1) below this over a whole capture counts as
/// digital silence: a muted, unplugged-but-open, or permission-blocked
/// input (macOS feeds zeros to apps without microphone permission) rather
/// than a quiet room, whose noise floor sits well above it (~-80 dBFS).
pub const SILENT_PEAK: f32 = 1e-4;

/// One capture device as the host lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputDevice {
    /// The host's name for the device — also its identity (see the module
    /// docs).
    pub name: String,
    /// Whether the host currently reports it as the default input.
    pub is_default: bool,
}

impl InputDevice {
    /// Returns `true` if this capture device name looks like a Bluetooth
    /// HFP/HSP headset microphone (which drops system playback to 8 kHz call quality).
    pub fn is_bluetooth_hfp(&self) -> bool {
        is_bluetooth_hfp_name(&self.name)
    }
}

/// Detects Bluetooth HFP/HSP headset microphone names across Linux
/// (PipeWire/PulseAudio/BlueZ), macOS (CoreAudio), and Windows (WASAPI).
pub fn is_bluetooth_hfp_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    const SUBSTRINGS: &[&str] = &[
        "bluez_input",
        "bluez_source",
        "bluez_card",
        "headset_head_unit",
        "headset-head-unit",
        "hands-free",
        "handsfree",
        "hands_free",
        "bthhf",
        "bt_hf",
        "bluetooth_hfp",
        "bluetooth-hfp",
    ];
    if SUBSTRINGS.iter().any(|needle| lower.contains(needle)) {
        return true;
    }
    let has_bt_token = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| matches!(tok, "hfp" | "hsp" | "sco" | "bluez"));
    if has_bt_token {
        return true;
    }
    lower.contains("bluetooth")
        && ["headset", "mic", "input", "source", "ag", "audio"]
            .iter()
            .any(|k| lower.contains(k))
}

fn is_monitor_or_virtual_alias(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".monitor")
        || matches!(
            lower.as_str(),
            "default" | "pulse" | "pipewire" | "jack" | "null"
        )
}

/// Chooses the default input device index from `devices`, preferring a concrete
/// non-Bluetooth physical microphone when `avoid_bluetooth_hfp` is `true` and
/// `default_is_bluetooth` is `true` (or the default device name matches
/// [`is_bluetooth_hfp_name`]).
///
/// Never selects `.monitor` loopbacks or virtual sound-server aliases
/// (`default`, `pulse`, `pipewire`, `jack`, `null`), which could silently loop
/// back to the Bluetooth HFP source or record digital silence.
///
/// Returns `(selected_index, avoided_bluetooth_device_name)`.
pub fn select_default_device(
    devices: &[InputDevice],
    avoid_bluetooth_hfp: bool,
) -> Option<(usize, Option<String>)> {
    select_default_device_with_override(devices, avoid_bluetooth_hfp, None)
}

/// Same as [`select_default_device`], accepting an external sound-server
/// default source name (e.g. `pactl get-default-source` on Linux ALSA where
/// CPAL only sees the `"default"` PCM alias).
pub fn select_default_device_with_override(
    devices: &[InputDevice],
    avoid_bluetooth_hfp: bool,
    resolved_default_source: Option<&str>,
) -> Option<(usize, Option<String>)> {
    if devices.is_empty() {
        return None;
    }
    let default_idx = devices.iter().position(|d| d.is_default).unwrap_or(0);
    let default_dev = &devices[default_idx];
    if !avoid_bluetooth_hfp {
        return Some((default_idx, None));
    }
    let bt_name = if is_bluetooth_hfp_name(&default_dev.name) {
        Some(default_dev.name.clone())
    } else if resolved_default_source.is_some_and(is_bluetooth_hfp_name) {
        resolved_default_source.map(str::to_string)
    } else {
        None
    };
    let Some(avoided) = bt_name else {
        return Some((default_idx, None));
    };
    // Only pick a concrete non-BT, non-monitor, non-alias physical microphone.
    if let Some(alt_idx) = devices
        .iter()
        .position(|d| !is_bluetooth_hfp_name(&d.name) && !is_monitor_or_virtual_alias(&d.name))
    {
        return Some((alt_idx, Some(avoided)));
    }
    // No concrete non-BT mic available — keep the default so dictation still works.
    Some((default_idx, None))
}

#[cfg(target_os = "linux")]
fn resolve_linux_default_source() -> Option<String> {
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    let mut child = Command::new("pactl")
        .arg("get-default-source")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let deadline = Instant::now() + Duration::from_millis(400);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return None;
                }
                let mut out = String::new();
                if let Some(mut stdout) = child.stdout.take() {
                    use std::io::Read;
                    let _ = stdout.read_to_string(&mut out);
                }
                let trimmed = out.trim();
                return (!trimmed.is_empty()).then(|| trimmed.to_string());
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(_) => return None,
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn resolve_linux_default_source() -> Option<String> {
    None
}

/// Why a take opened the device it did.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RouteReason {
    /// No preferred device: the take follows the system default.
    FollowingDefault,
    /// The preferred device was listed and opened.
    Preferred,
    /// System default was a Bluetooth HFP/HSP mic, so a non-Bluetooth
    /// microphone was selected to preserve playback audio quality.
    BluetoothAvoided { avoided: String },
    /// The preferred device was not listed (unplugged, renamed): the take
    /// uses the system default. The preference itself is unchanged.
    PreferredMissing,
    /// The host could not list devices at all: the take uses the system
    /// default. The preference itself is unchanged.
    ListingFailed(String),
}

/// The input a take actually opened, beside the preference it was
/// resolved from.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct InputRoute {
    /// The preferred device name at the time the take started (`None`:
    /// follow the system default).
    pub preferred: Option<String>,
    /// The device actually capturing.
    pub device: String,
    pub reason: RouteReason,
}

impl InputRoute {
    /// Whether the physical microphone behind this route is chosen (and
    /// may be switched mid-take) by the sound server, not by Starling: on
    /// Linux the ALSA `default`/`pulse`/`pipewire`/`jack` PCMs hand capture
    /// to PulseAudio, PipeWire or JACK, which Starling cannot see or pin.
    pub fn follows_sound_server(&self) -> bool {
        cfg!(target_os = "linux")
            && matches!(
                self.device.as_str(),
                "default" | "pulse" | "pipewire" | "jack"
            )
    }

    /// Whether the take records from something other than the device the
    /// user asked for.
    pub fn is_fallback(&self) -> bool {
        matches!(
            self.reason,
            RouteReason::PreferredMissing | RouteReason::ListingFailed(_)
        )
    }

    /// The visible fallback notice, `None` when the take uses what the
    /// user asked for.
    pub fn notice(&self) -> Option<String> {
        let preferred = self.preferred.as_deref().unwrap_or("your microphone");
        match &self.reason {
            RouteReason::FollowingDefault | RouteReason::Preferred => None,
            RouteReason::BluetoothAvoided { avoided } => Some(format!(
                "Skipped Bluetooth headset mic ({avoided}) to keep playback audio out of \
                 8 kHz call mode, using {} instead. Select {avoided} explicitly if you want \
                 to use it.",
                self.device
            )),
            RouteReason::PreferredMissing => Some(format!(
                "{preferred} is not connected, so this recording uses the system default \
                 input ({}). Your preferred microphone is kept and will be used again once it \
                 is back.",
                self.device
            )),
            RouteReason::ListingFailed(error) => Some(format!(
                "Could not list microphones ({error}), so this recording uses the system \
                 default input ({}). Your preferred microphone ({preferred}) is kept.",
                self.device
            )),
        }
    }
}

// Keep the names saved by CPAL 0.17. ALSA used the PCM identifier, now
// exposed as the description's driver, rather than its friendly name.
fn input_device_name(description: cpal::DeviceDescription) -> String {
    #[cfg(target_os = "linux")]
    if let Some(driver) = description.driver() {
        return driver.to_string();
    }
    description.name().to_string()
}

/// The host that serves the system default input. Linux stays on ALSA, whose
/// `default` PCM already follows the sound server; [`sound_server`] only
/// serves microphones the user picked.
fn system_host() -> cpal::Host {
    #[cfg(target_os = "linux")]
    if let Ok(host) = cpal::host_from_id(cpal::HostId::Alsa) {
        return host;
    }
    cpal::default_host()
}

/// PulseAudio or PipeWire's Pulse server, when one is running.
#[cfg(target_os = "linux")]
fn sound_server() -> Option<cpal::Host> {
    cpal::available_hosts()
        .contains(&cpal::HostId::PulseAudio)
        .then(|| cpal::host_from_id(cpal::HostId::PulseAudio).ok())
        .flatten()
}

/// A microphone the user can prefer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputChoice {
    /// The value to store as the preference and pass to a capture.
    pub id: String,
    /// The name to show.
    pub label: String,
}

/// Lists the microphones worth offering: real sources only, never playback
/// monitors, ALSA plugins or sound-server aliases. Blocking, so call it off
/// the UI thread.
pub fn list_input_choices() -> Result<Vec<InputChoice>, String> {
    #[cfg(target_os = "linux")]
    if let Some(host) = sound_server() {
        let devices = host.input_devices().map_err(|err| err.to_string())?;
        return Ok(devices
            .filter_map(|device| {
                let id = device.id().ok()?.id().to_string();
                let label = device.description().ok()?.name().to_string();
                (!is_monitor_or_virtual_alias(&id)).then_some(InputChoice { id, label })
            })
            .collect());
    }
    let devices = system_host()
        .input_devices()
        .map_err(|err| err.to_string())?;
    Ok(devices
        .filter_map(|device| {
            let description = device.description().ok()?;
            let label = description.name().to_string();
            let id = input_device_name(description);
            // Without a sound server, `plughw` is each card's one PCM that
            // also converts formats and rates.
            if cfg!(target_os = "linux") {
                return id.starts_with("plughw:").then(|| InputChoice {
                    label: format!("{label} ({id})"),
                    id,
                });
            }
            Some(InputChoice { id, label })
        })
        .collect())
}

/// Finds a preferred device by the identity [`list_input_choices`] reports,
/// or by any other name the system host knows it under.
fn find_input(host: &cpal::Host, id: &str) -> Result<Option<cpal::Device>, String> {
    #[cfg(target_os = "linux")]
    if let Some(device) = sound_server()
        .and_then(|server| server.input_devices().ok())
        .and_then(|mut devices| devices.find(|d| d.id().is_ok_and(|found| found.id() == id)))
    {
        return Ok(Some(device));
    }
    Ok(host
        .input_devices()
        .map_err(|err| err.to_string())?
        .find(|device| {
            device
                .description()
                .is_ok_and(|description| input_device_name(description) == id)
        }))
}

/// The configuration to capture `device` with. A Pulse server left to choose
/// delivers about two seconds at a time, which would delay the live level and
/// lose the end of every take, so ask it for 20 ms.
pub(crate) fn stream_config(
    device: &cpal::Device,
    supported: &cpal::SupportedStreamConfig,
) -> cpal::StreamConfig {
    let mut config = supported.config();
    #[cfg(target_os = "linux")]
    if device.id().is_ok_and(|id| id.host() == cpal::HostId::PulseAudio) {
        config.buffer_size = cpal::BufferSize::Fixed(config.sample_rate / 50);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = device;
    config
}

/// Opens the device a preference resolves to now, with the route that
/// explains it. Avoids Bluetooth HFP/HSP default mics when a non-BT
/// microphone is available (unless the user explicitly selected the BT mic).
pub(crate) fn open_input(
    preferred: Option<&str>,
) -> Result<(cpal::Device, InputRoute), InputProblem> {
    open_input_with_policy(preferred, true)
}

/// Opens the device a preference resolves to with explicit Bluetooth HFP
/// avoidance policy.
pub(crate) fn open_input_with_policy(
    preferred: Option<&str>,
    avoid_bluetooth_hfp: bool,
) -> Result<(cpal::Device, InputRoute), InputProblem> {
    let host = system_host();
    let reason = match preferred {
        None => RouteReason::FollowingDefault,
        Some(name) => match find_input(&host, name) {
            Ok(Some(device)) => {
                let route = InputRoute {
                    preferred: Some(name.to_string()),
                    device: name.to_string(),
                    reason: RouteReason::Preferred,
                };
                return Ok((device, route));
            }
            Ok(None) => RouteReason::PreferredMissing,
            Err(err) => RouteReason::ListingFailed(err),
        },
    };
    let default_device = host.default_input_device();
    let default_desc = default_device.as_ref().and_then(|d| d.description().ok());
    let default_name = default_desc.clone().map(input_device_name);
    let default_friendly = default_desc.as_ref().map(|d| d.name().to_string());

    if avoid_bluetooth_hfp && matches!(reason, RouteReason::FollowingDefault) {
        let is_sound_server_alias = default_name
            .as_deref()
            .is_some_and(|n| matches!(n, "default" | "pulse" | "pipewire"));
        let resolved_source = if is_sound_server_alias {
            resolve_linux_default_source()
        } else {
            None
        };
        let default_is_bt = default_name.as_deref().is_some_and(is_bluetooth_hfp_name)
            || default_friendly
                .as_deref()
                .is_some_and(is_bluetooth_hfp_name)
            || resolved_source.as_deref().is_some_and(is_bluetooth_hfp_name);

        if default_is_bt {
            if let Ok(iter) = host.input_devices() {
                let mut candidates: Vec<(cpal::Device, InputDevice)> = Vec::new();
                for dev in iter {
                    if let Ok(desc) = dev.description() {
                        let friendly = desc.name().to_string();
                        let name = input_device_name(desc);
                        // Skip devices whose friendly description identifies them as BT HFP.
                        if is_bluetooth_hfp_name(&friendly) {
                            continue;
                        }
                        candidates.push((
                            dev,
                            InputDevice {
                                is_default: default_name.as_deref() == Some(name.as_str()),
                                name,
                            },
                        ));
                    }
                }
                let infos: Vec<InputDevice> = candidates.iter().map(|(_, i)| i.clone()).collect();
                let override_bt = resolved_source
                    .as_deref()
                    .filter(|s| is_bluetooth_hfp_name(s))
                    .or(default_friendly
                        .as_deref()
                        .filter(|s| is_bluetooth_hfp_name(s)))
                    .or(default_name.as_deref());
                if let Some((idx, Some(avoided))) =
                    select_default_device_with_override(&infos, true, override_bt)
                {
                    let (selected_dev, selected_info) = candidates.swap_remove(idx);
                    return Ok((
                        selected_dev,
                        InputRoute {
                            preferred: None,
                            device: selected_info.name,
                            reason: RouteReason::BluetoothAvoided { avoided },
                        },
                    ));
                }
            }
        }
    }

    let device = default_device.ok_or_else(|| InputProblem::NoDevice {
        detail: match (&reason, preferred) {
            (RouteReason::PreferredMissing, Some(name)) => format!(
                "{name} is not connected and there is no other microphone to fall back to."
            ),
            _ => "No microphone was found.".to_string(),
        },
    })?;
    let name = default_name.unwrap_or_else(|| "system default input".to_string());
    Ok((
        device,
        InputRoute {
            preferred: preferred.map(str::to_string),
            device: name,
            reason,
        },
    ))
}

/// Why the input cannot be used, in the terms the user can act on. Each
/// kind has its own explanation and recovery ([`InputProblem::message`],
/// [`InputProblem::recovery`]); they must never collapse into one generic
/// "microphone error".
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum InputProblem {
    /// There is no capture device to open.
    NoDevice { detail: String },
    /// The device exists but could not be opened right now (unplugged
    /// between listing and open, busy, or gone mid-take).
    Unavailable { device: String, detail: String },
    /// The operating system refused access to the microphone.
    PermissionDenied { device: String, detail: String },
    /// The device opened and delivered audio, but only digital silence.
    Silent { device: String },
    /// Anything else the backend reported (unsupported format, …).
    Failed { device: String, detail: String },
}

impl InputProblem {
    /// One sentence saying what is wrong.
    pub fn message(&self) -> String {
        match self {
            InputProblem::NoDevice { detail } => {
                format!("{detail} Connect a microphone and try again.")
            }
            InputProblem::Unavailable { device, detail } => {
                format!("{device} is unavailable: {detail}")
            }
            InputProblem::PermissionDenied { device, detail } => {
                format!("Microphone access to {device} was denied: {detail}")
            }
            InputProblem::Silent { device } => {
                format!("{device} is delivering silence — no sound at all reached Starling.")
            }
            InputProblem::Failed { device, detail } => {
                format!("{device} could not be used: {detail}")
            }
        }
    }

    /// What the user can do about it.
    pub fn recovery(&self) -> &'static str {
        match self {
            InputProblem::NoDevice { .. } => {
                "Plug in a microphone (or enable one in your sound settings), then Refresh."
            }
            InputProblem::Unavailable { .. } => {
                "Check that it is plugged in and not used exclusively by another app, then \
                 retry or pick another microphone."
            }
            InputProblem::PermissionDenied { .. } => {
                "Allow microphone access for Starling in your system privacy settings, then \
                 retry."
            }
            InputProblem::Silent { .. } => {
                "Check the device's mute switch and input level. Missing microphone permission \
                 can also look like this (macOS records silence instead of reporting an \
                 error), so check the privacy settings too."
            }
            InputProblem::Failed { .. } => "Pick another microphone, or retry.",
        }
    }

    /// The OS settings pages worth offering, most likely first. Silence
    /// gets both: a muted device and a missing permission look the same.
    pub fn settings_pages(&self) -> &'static [SettingsPage] {
        match self {
            InputProblem::PermissionDenied { .. } => &[SettingsPage::Privacy],
            InputProblem::Silent { .. } => &[SettingsPage::Sound, SettingsPage::Privacy],
            _ => &[SettingsPage::Sound],
        }
    }
}

/// An OS settings page a recovery action can open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsPage {
    /// Sound input devices and levels.
    Sound,
    /// Microphone access permission.
    Privacy,
}

impl std::fmt::Display for InputProblem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message())
    }
}

/// Classifies a backend error by its typed cpal kind first. Opaque
/// backend descriptions are inspected for the access-denied
/// wording each OS uses (WASAPI `E_ACCESSDENIED`, `EACCES`/`EPERM`), and
/// only to choose the explanation shown — never to decide whether a take
/// survives (that is [`crate::recorder::RecorderFault::is_fatal`]).
pub(crate) fn classify_backend(
    device: &str,
    kind: cpal::ErrorKind,
    detail: String,
) -> InputProblem {
    let device = device.to_string();
    if matches!(
        kind,
        cpal::ErrorKind::DeviceNotAvailable | cpal::ErrorKind::DeviceBusy
    ) {
        return InputProblem::Unavailable { device, detail };
    }
    let lower = detail.to_ascii_lowercase();
    let denied = [
        "access is denied",
        "access denied",
        "permission",
        "not permitted",
        "0x80070005",
    ]
    .iter()
    .any(|needle| lower.contains(needle));
    if kind == cpal::ErrorKind::PermissionDenied || denied {
        InputProblem::PermissionDenied { device, detail }
    } else {
        InputProblem::Failed { device, detail }
    }
}

/// The level of a capture as a whole, for the microphone test.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignalLevel {
    /// Largest |sample| (0..=1).
    pub peak: f32,
    /// Root mean square (0..=1).
    pub rms: f32,
}

impl SignalLevel {
    /// Measures `samples`; non-finite samples are ignored.
    pub fn measure(samples: &[f32]) -> Self {
        let mut peak = 0.0f32;
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for &sample in samples.iter().filter(|sample| sample.is_finite()) {
            peak = peak.max(sample.abs());
            sum += f64::from(sample) * f64::from(sample);
            count += 1;
        }
        let rms = if count == 0 {
            0.0
        } else {
            (sum / count as f64).sqrt() as f32
        };
        Self { peak, rms }
    }

    /// Digital silence (see [`SILENT_PEAK`]).
    pub fn is_silent(&self) -> bool {
        self.peak < SILENT_PEAK
    }

    /// The RMS level in dBFS, floored at -90 so silence stays printable.
    pub fn rms_dbfs(&self) -> f32 {
        (20.0 * self.rms.max(1e-9).log10()).max(-90.0)
    }
}

/// Maps a dBFS level to a 0..=1 meter fill (-60 dBFS empty, 0 dBFS full),
/// so speech lands mid-meter and room noise near the bottom.
pub fn meter_fill(dbfs: f32) -> f32 {
    ((dbfs + 60.0) / 60.0).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route(device: &str, reason: RouteReason) -> InputRoute {
        InputRoute {
            preferred: Some("USB Mic".to_string()),
            device: device.to_string(),
            reason,
        }
    }

    #[test]
    fn fallback_routes_announce_themselves_and_keep_the_preference() {
        let missing = route("Laptop Mic", RouteReason::PreferredMissing);
        assert!(missing.is_fallback());
        let notice = missing.notice().expect("a fallback is announced");
        assert!(notice.contains("USB Mic"), "{notice}");
        assert!(notice.contains("Laptop Mic"), "{notice}");
        assert!(notice.contains("kept"), "{notice}");

        let unlisted = route(
            "default",
            RouteReason::ListingFailed("ALSA lib busy".to_string()),
        );
        assert!(unlisted.is_fallback());
        let notice = unlisted.notice().expect("a fallback is announced");
        assert!(notice.contains("ALSA lib busy"), "{notice}");
        assert!(notice.contains("USB Mic"), "{notice}");

        for reason in [RouteReason::FollowingDefault, RouteReason::Preferred] {
            let route = route("Laptop Mic", reason);
            assert!(!route.is_fallback());
            assert_eq!(route.notice(), None);
        }
    }

    #[test]
    fn device_names_preserve_saved_preferences() {
        let description = cpal::DeviceDescriptionBuilder::new("USB microphone")
            .driver("hw:USB,0")
            .manufacturer("Microphone vendor")
            .build();
        let expected = if cfg!(target_os = "linux") {
            "hw:USB,0"
        } else {
            "USB microphone"
        };
        assert_eq!(input_device_name(description), expected);
        assert_eq!(
            input_device_name(cpal::DeviceDescriptionBuilder::new("default").build()),
            "default"
        );
    }

    #[test]
    fn backend_errors_classify_by_kind_then_by_denial_wording() {
        assert!(matches!(
            classify_backend("USB Mic", cpal::ErrorKind::DeviceBusy, "busy".to_string()),
            InputProblem::Unavailable { .. }
        ));
        // The typed denial must win even when the backend's message has
        // none of the English permission-denied wording below.
        assert!(matches!(
            classify_backend(
                "Mic",
                cpal::ErrorKind::PermissionDenied,
                "refused".to_string()
            ),
            InputProblem::PermissionDenied { .. }
        ));
        assert!(matches!(
            classify_backend(
                "USB Mic",
                cpal::ErrorKind::DeviceNotAvailable,
                "gone".to_string()
            ),
            InputProblem::Unavailable { .. }
        ));
        for denied in [
            "Access is denied. (0x80070005)",
            "snd_pcm_open: Permission denied",
            "Operation not permitted",
        ] {
            assert!(
                matches!(
                    classify_backend("Mic", cpal::ErrorKind::BackendError, denied.to_string()),
                    InputProblem::PermissionDenied { .. }
                ),
                "{denied}"
            );
        }
        assert!(matches!(
            classify_backend(
                "Mic",
                cpal::ErrorKind::BackendError,
                "format not supported".to_string()
            ),
            InputProblem::Failed { .. }
        ));
    }

    #[test]
    fn each_problem_has_its_own_message_and_recovery() {
        let problems = [
            InputProblem::NoDevice {
                detail: "No microphone was found.".to_string(),
            },
            InputProblem::Unavailable {
                device: "USB Mic".to_string(),
                detail: "gone".to_string(),
            },
            InputProblem::PermissionDenied {
                device: "USB Mic".to_string(),
                detail: "denied".to_string(),
            },
            InputProblem::Silent {
                device: "USB Mic".to_string(),
            },
            InputProblem::Failed {
                device: "USB Mic".to_string(),
                detail: "odd".to_string(),
            },
        ];
        let recoveries: std::collections::HashSet<_> =
            problems.iter().map(InputProblem::recovery).collect();
        assert_eq!(
            recoveries.len(),
            problems.len(),
            "recoveries must be distinct"
        );
        let messages: std::collections::HashSet<_> =
            problems.iter().map(InputProblem::message).collect();
        assert_eq!(messages.len(), problems.len(), "messages must be distinct");
        assert_eq!(problems[2].settings_pages(), &[SettingsPage::Privacy]);
        // Silence: a muted device or a missing permission — offer both.
        assert_eq!(
            problems[3].settings_pages(),
            &[SettingsPage::Sound, SettingsPage::Privacy]
        );
        assert_eq!(problems[1].settings_pages(), &[SettingsPage::Sound]);
    }

    #[test]
    fn sound_server_routes_are_recognised_on_linux_only() {
        let linux = cfg!(target_os = "linux");
        for name in ["default", "pulse", "pipewire", "jack"] {
            assert_eq!(
                route(name, RouteReason::FollowingDefault).follows_sound_server(),
                linux,
                "{name}"
            );
        }
        for name in [
            "hw:CARD=USB,DEV=0",
            "sysdefault:CARD=PCH",
            "USB Mic",
            "wslg_mic",
        ] {
            assert!(
                !route(name, RouteReason::FollowingDefault).follows_sound_server(),
                "{name}"
            );
        }
    }

    #[test]
    fn signal_level_separates_silence_from_a_quiet_room() {
        assert!(SignalLevel::measure(&[]).is_silent());
        assert!(SignalLevel::measure(&[0.0; 1600]).is_silent());
        // A quiet room's noise floor (~-70 dBFS) is not silence.
        let room: Vec<f32> = (0..1600)
            .map(|i| if i % 2 == 0 { 0.0003 } else { -0.0003 })
            .collect();
        let level = SignalLevel::measure(&room);
        assert!(!level.is_silent());
        assert!(
            (level.rms_dbfs() - (-70.5)).abs() < 1.0,
            "{}",
            level.rms_dbfs()
        );
        // Non-finite samples are ignored rather than poisoning the level.
        let level = SignalLevel::measure(&[f32::NAN, 0.5, -0.5]);
        assert_eq!(level.peak, 0.5);
        assert!((level.rms - 0.5).abs() < 1e-6);
    }

    #[test]
    fn meter_fill_spans_minus_sixty_to_zero_dbfs() {
        assert_eq!(meter_fill(-90.0), 0.0);
        assert_eq!(meter_fill(-60.0), 0.0);
        assert!((meter_fill(-30.0) - 0.5).abs() < 1e-6);
        assert_eq!(meter_fill(0.0), 1.0);
        assert_eq!(meter_fill(6.0), 1.0);
    }

    #[test]
    fn bluetooth_hfp_detection_and_default_selection() {
        for bt in [
            "bluez_input.AA_BB_CC_DD_EE_FF.headset-head-unit",
            "bluez_source.11_22_33_44_55_66.0",
            "WH-1000XM5 Hands-Free AG Audio",
            "AirPods Pro (HFP)",
            "BTHHFENUM\\BthHFPAudio",
            "Bluetooth Headset Mic",
        ] {
            assert!(is_bluetooth_hfp_name(bt), "should detect BT HFP: {bt}");
        }
        for wired in [
            "USB Headset Microphone",
            "Built-in Audio Analog Stereo",
            "Shure MV7 USB",
            "hw:CARD=USB,DEV=0",
            "MacBook Pro Microphone",
        ] {
            assert!(!is_bluetooth_hfp_name(wired), "false positive on: {wired}");
        }

        let devices = vec![
            InputDevice {
                name: "bluez_input.AA_BB_CC.headset-head-unit".into(),
                is_default: true,
            },
            InputDevice {
                name: "Built-in Audio.monitor".into(),
                is_default: false,
            },
            InputDevice {
                name: "USB Mic".into(),
                is_default: false,
            },
        ];
        let (idx, avoided) = select_default_device(&devices, true).unwrap();
        assert_eq!(idx, 2);
        assert_eq!(
            avoided.as_deref(),
            Some("bluez_input.AA_BB_CC.headset-head-unit")
        );

        // When avoidance is disabled (explicit override), keep default BT mic.
        let (idx, avoided) = select_default_device(&devices, false).unwrap();
        assert_eq!(idx, 0);
        assert_eq!(avoided, None);

        // When only BT mics exist, still return the BT mic rather than None.
        let bt_only = vec![devices[0].clone()];
        let (idx, avoided) = select_default_device(&bt_only, true).unwrap();
        assert_eq!(idx, 0);
        assert_eq!(avoided, None);

        // Only BT + virtual aliases exist -> keep default rather than choosing "null" or looping back.
        let alias_only = vec![
            InputDevice {
                name: "default".into(),
                is_default: true,
            },
            InputDevice {
                name: "null".into(),
                is_default: false,
            },
            InputDevice {
                name: "pipewire".into(),
                is_default: false,
            },
        ];
        let (idx, avoided) = select_default_device_with_override(
            &alias_only,
            true,
            Some("bluez_input.AA_BB_CC.headset-head-unit"),
        )
        .unwrap();
        assert_eq!(idx, 0);
        assert_eq!(avoided, None);

        // Resolved Linux sound-server BT source selects concrete physical non-BT mic.
        let linux_devs = vec![
            InputDevice {
                name: "default".into(),
                is_default: true,
            },
            InputDevice {
                name: "null".into(),
                is_default: false,
            },
            InputDevice {
                name: "hw:CARD=USB,DEV=0".into(),
                is_default: false,
            },
        ];
        let (idx, avoided) = select_default_device_with_override(
            &linux_devs,
            true,
            Some("bluez_input.AA_BB_CC.headset-head-unit"),
        )
        .unwrap();
        assert_eq!(idx, 2);
        assert_eq!(
            avoided.as_deref(),
            Some("bluez_input.AA_BB_CC.headset-head-unit")
        );

        // Notice explains why BT was skipped.
        let r = InputRoute {
            preferred: None,
            device: "USB Mic".into(),
            reason: RouteReason::BluetoothAvoided {
                avoided: "AirPods HFP".into(),
            },
        };
        let notice = r.notice().expect("should emit notice");
        assert!(notice.contains("AirPods HFP") && notice.contains("USB Mic"));
    }
}
