//! Pure visual state model for the floating recording pill.

use serde::{Deserialize, Serialize};

use crate::theme::{PillThemeMode, PillTokens};

/// Number of vertical bars rendered in the live audio waveform.
pub const WAVEFORM_BARS: usize = 14;

/// Lifecycle phase projected onto the pill.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PillPhase {
    #[default]
    Hidden,
    Starting,
    Listening,
    Finishing,
    Processing,
    Delivering,
    Delivered,
    Failed,
    Cancelled,
}

impl PillPhase {
    pub fn is_visible(self) -> bool {
        self != PillPhase::Hidden
    }

    pub fn is_recording(self) -> bool {
        matches!(self, PillPhase::Starting | PillPhase::Listening)
    }

    pub fn is_busy(self) -> bool {
        matches!(
            self,
            PillPhase::Starting
                | PillPhase::Finishing
                | PillPhase::Processing
                | PillPhase::Delivering
        )
    }

    pub fn label(self) -> &'static str {
        match self {
            PillPhase::Hidden => "",
            PillPhase::Starting => "Starting mic…",
            PillPhase::Listening => "Listening",
            PillPhase::Finishing => "Finishing…",
            PillPhase::Processing => "Processing…",
            PillPhase::Delivering => "Inserting…",
            PillPhase::Delivered => "Inserted",
            PillPhase::Failed => "Insert failed",
            PillPhase::Cancelled => "Cancelled",
        }
    }
}

/// Complete immutable snapshot rendered for one pill frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PillState {
    pub phase: PillPhase,
    /// Normalized 0..=1 rolling audio levels (oldest left, newest right).
    pub waveform: Vec<f32>,
    /// Current instantaneous RMS level (0..=1).
    pub level: f32,
    /// Elapsed recording duration in milliseconds.
    pub elapsed_ms: u64,
    /// Active dictation mode badge (e.g. `"Direct"`, `"Clean"`).
    pub mode_badge: String,
    /// Active target app context badge (e.g. `"kitty"`, `"Code"`).
    pub context_badge: Option<String>,
    /// Frozen `stable_words` portion of the streaming preview.
    pub stable_preview: String,
    /// Mutable tail of the streaming preview.
    pub live_preview: String,
    /// Optional concise failure/detail message.
    pub detail: Option<String>,
    /// Click-through enabled flag.
    pub click_through: bool,
    /// Screen-share exclusion requested flag.
    pub screen_share_excluded: bool,
    /// Honest placement note when compositor restricts positioning (e.g. GNOME Wayland).
    pub placement_note: Option<String>,
    /// Animation phase clock in seconds.
    pub frame_time_s: f32,
    /// Selected visual theme.
    pub theme: PillThemeMode,
}

impl Default for PillState {
    fn default() -> Self {
        Self {
            phase: PillPhase::Hidden,
            waveform: vec![0.0; WAVEFORM_BARS],
            level: 0.0,
            elapsed_ms: 0,
            mode_badge: "Direct".to_string(),
            context_badge: None,
            stable_preview: String::new(),
            live_preview: String::new(),
            detail: None,
            click_through: true,
            screen_share_excluded: true,
            placement_note: None,
            frame_time_s: 0.0,
            theme: PillThemeMode::Dark,
        }
    }
}

impl PillState {
    pub fn has_preview(&self) -> bool {
        !self.stable_preview.trim().is_empty()
            || !self.live_preview.trim().is_empty()
            || self.detail.as_deref().is_some_and(|d| !d.trim().is_empty())
    }

    /// Push a new audio RMS sample (0..=1) into the rolling waveform ring.
    pub fn push_level(&mut self, level: f32) {
        let clamped = if level.is_finite() {
            level.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.level = clamped;
        if self.waveform.len() != WAVEFORM_BARS {
            self.waveform.resize(WAVEFORM_BARS, 0.0);
        }
        self.waveform.remove(0);
        self.waveform.push(clamped);
    }
}

/// Logical canvas dimensions `(width, height)` excluding drop shadow padding.
pub fn pill_dimensions(state: &PillState, tokens: &PillTokens) -> (u32, u32) {
    let (width, mut height) = if state.has_preview() {
        (tokens.expanded_width, tokens.expanded_height)
    } else {
        (tokens.compact_width, tokens.compact_height)
    };
    if state.placement_note.is_some() {
        height += tokens.fallback_banner_height;
    }
    (width, height)
}

/// Format elapsed milliseconds as tabular `m:ss`.
pub fn format_elapsed(ms: u64) -> String {
    let secs = ms / 1000;
    format!("{}:{:02}", secs / 60, secs % 60)
}

/// Split a streaming partial transcript into `(stable_tail, mutable_tail)`,
/// Keep whole words within `max_chars`, including any leading ellipsis.
/// If even the final word is too long, retain its suffix.
pub fn split_preview_tail(
    full_text: &str,
    stable_words: usize,
    max_chars: usize,
) -> (String, String) {
    let words = full_text.split_whitespace();
    let count = words.clone().count();
    let stable = stable_words.min(count);
    let mut tail = Vec::new();
    let mut room = max_chars;
    // Count the separator as a potential leading ellipsis until the oldest
    // word is reached. Never remove the newest word just because it is frozen.
    for word in words.rev() {
        let len = word.chars().count();
        let needs_prefix = tail.len() + 1 < count;
        if len + usize::from(needs_prefix) > room {
            if tail.is_empty() && room > 0 {
                let skip = len.saturating_sub(room - 1);
                let suffix = format!("…{}", word.chars().skip(skip).collect::<String>());
                return if stable == count {
                    (suffix, String::new())
                } else {
                    (String::new(), suffix)
                };
            }
            break;
        }
        tail.push(word);
        room = room.saturating_sub(len + 1);
    }
    tail.reverse();
    let omitted = count - tail.len();
    let split = stable.saturating_sub(omitted);
    let mut frozen = tail[..split].join(" ");
    let mut live = tail[split..].join(" ");
    if omitted > 0 && !tail.is_empty() {
        let first = if split > 0 { &mut frozen } else { &mut live };
        first.insert(0, '…');
    }
    (frozen, live)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_elapsed_formats_minutes_and_seconds() {
        assert_eq!(format_elapsed(0), "0:00");
        assert_eq!(format_elapsed(9_900), "0:09");
        assert_eq!(format_elapsed(75_400), "1:15");
    }

    #[test]
    fn split_preview_tail_separates_stable_and_mutable_words() {
        let (stable, live) = split_preview_tail("the quick brown fox jumps", 3, 120);
        assert_eq!(stable, "the quick brown");
        assert_eq!(live, "fox jumps");

        let (stable2, live2) = split_preview_tail(
            "one two three four five six seven eight nine ten eleven twelve",
            6,
            28,
        );
        assert!(stable2.starts_with('…') || stable2.is_empty());
        assert!(live2.contains("twelve"));
    }

    #[test]
    fn preview_budget_counts_ellipsis_and_retains_the_stable_boundary() {
        assert_eq!(
            split_preview_tail("cut here now", 2, 9),
            ("…here".into(), "now".into())
        );
        assert_eq!(
            split_preview_tail("cut here now", 2, 4),
            ("".into(), "…now".into())
        );
        assert_eq!(
            split_preview_tail("冬の朝です", 1, 3),
            ("…です".into(), "".into())
        );
        assert_eq!(
            split_preview_tail("one", 0, 0),
            (String::new(), String::new())
        );
    }

    #[test]
    fn push_level_shifts_and_clamps() {
        let mut s = PillState::default();
        s.push_level(1.8);
        s.push_level(-0.4);
        assert_eq!(s.waveform.len(), WAVEFORM_BARS);
        assert_eq!(s.waveform[WAVEFORM_BARS - 2], 1.0);
        assert_eq!(s.waveform[WAVEFORM_BARS - 1], 0.0);
    }
}
