//! Dictation shortcut and activation settings.

/// How the global dictation shortcut triggers recording.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ActivationMode {
    /// Push-to-talk: recording runs while the shortcut is held.
    Hold,
    /// Each press starts or stops recording; release does nothing.
    Toggle,
    /// A short tap latches recording on (the next press stops it); holding
    /// the shortcut past the tap limit records until release.
    #[default]
    #[serde(other)]
    HoldOrToggle,
}

/// The shortcut a fresh install uses.
pub const DEFAULT_SHORTCUT: &str = "CmdOrCtrl+Shift+Space";

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct DictationSettings {
    pub shortcut: String,
    pub activation: ActivationMode,
    pub double_tap_hands_free: bool,
}

impl Default for DictationSettings {
    fn default() -> Self {
        Self {
            shortcut: DEFAULT_SHORTCUT.to_string(),
            activation: ActivationMode::default(),
            double_tap_hands_free: false,
        }
    }
}
