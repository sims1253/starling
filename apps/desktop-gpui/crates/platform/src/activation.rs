//! Pure recording-shortcut activation state machine (UI-free).
//!
//! Single-take guarantees enforced here:
//! - Every take gets a fresh monotonic [`TakeId`]; stale callbacks carrying
//!   an older id are ignored.
//! - Auto-repeat key-downs while the key is already down are ignored; a
//!   press after [`REPEAT_GAP`] recovers from a lost key-up.
//! - Readiness starts in [`Readiness::Starting`] and moves to
//!   [`Readiness::Listening`] once real audio arrives, firing
//!   [`Effect::Listening`] once. A take with no samples by [`START_STALL`]
//!   cancels instead of recording silence forever.
//! - Supports `Toggle`, `Hold` (with optional double-tap hands-free latch),
//!   and `HoldOrToggle`.

use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use starling_dictation::settings::{ActivationMode, DictationSettings};

pub type TakeId = u64;

/// A release this soon after its press is a tap, not a hold.
pub const TAP_MAX: Duration = Duration::from_millis(300);

/// Hold mode with double tap: how long after a tap's release the second
/// press may come to latch the take hands-free.
pub const DOUBLE_TAP_WINDOW: Duration = Duration::from_millis(400);

/// A press while the key reads as down is auto-repeat if it arrives within
/// this gap; a longer silence indicates a lost key-up event.
pub const REPEAT_GAP: Duration = Duration::from_millis(1200);

/// A take whose microphone delivers no samples within this window cancels.
pub const START_STALL: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct ActivationConfig {
    pub mode: ActivationMode,
    pub double_tap_hands_free: bool,
}

impl ActivationConfig {
    pub fn from_settings(settings: &DictationSettings) -> Self {
        Self {
            mode: settings.activation,
            double_tap_hands_free: settings.double_tap_hands_free,
        }
    }
}

impl Default for ActivationConfig {
    fn default() -> Self {
        Self {
            mode: ActivationMode::default(),
            double_tap_hands_free: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Readiness {
    Starting,
    Listening,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Latch {
    /// Held push-to-talk: release finishes the take.
    Held,
    /// Toggle or tap latch: next press finishes the take.
    Latched,
    /// Double-tap hands-free latch: next press finishes the take.
    HandsFree,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CancelReason {
    Escape,
    NoAudioYet,
    MicStalled,
    InputLost,
}

impl CancelReason {
    pub fn describe(self) -> &'static str {
        match self {
            CancelReason::Escape => "cancelled",
            CancelReason::NoAudioYet => "stopped before any audio arrived",
            CancelReason::MicStalled => "microphone delivered no audio in time",
            CancelReason::InputLost => "microphone input was lost",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    Start(TakeId),
    Finish(TakeId),
    Cancel(TakeId, CancelReason),
    Listening(TakeId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Idle,
    Active {
        take: TakeId,
        readiness: Readiness,
        latch: Latch,
        config: ActivationConfig,
        started_at: Instant,
        pressed_at: Instant,
        tap_deadline: Option<Instant>,
    },
}

/// Pure activation state machine; time is injected via arguments.
#[derive(Debug)]
pub struct Activation {
    config: ActivationConfig,
    phase: Phase,
    key_down: bool,
    last_key_event: Option<Instant>,
    last_take: TakeId,
}

impl Activation {
    pub fn new(config: ActivationConfig) -> Self {
        Self {
            config,
            phase: Phase::Idle,
            key_down: false,
            last_key_event: None,
            last_take: 0,
        }
    }

    pub fn config(&self) -> ActivationConfig {
        self.config
    }

    pub fn set_config(&mut self, config: ActivationConfig) {
        self.config = config;
    }

    pub fn last_started(&self) -> TakeId {
        self.last_take
    }

    pub fn active_take(&self) -> Option<TakeId> {
        match self.phase {
            Phase::Active { take, .. } => Some(take),
            Phase::Idle => None,
        }
    }

    pub fn readiness(&self) -> Option<Readiness> {
        match self.phase {
            Phase::Active { readiness, .. } => Some(readiness),
            Phase::Idle => None,
        }
    }

    pub fn latch(&self) -> Option<Latch> {
        match self.phase {
            Phase::Active { latch, .. } => Some(latch),
            Phase::Idle => None,
        }
    }

    pub fn is_key_down(&self) -> bool {
        self.key_down
    }

    /// System-wide or CLI shortcut press edge.
    pub fn press(&mut self, at: Instant) -> Option<Effect> {
        if self.key_down {
            let lost_release = self
                .last_key_event
                .is_some_and(|prev| at.saturating_duration_since(prev) > REPEAT_GAP);
            self.last_key_event = Some(at);
            if !lost_release {
                return None;
            }
            // Recover from a lost release while keeping `key_down = true`
            // because the user is physically pressing the key right now.
            if let Phase::Active {
                latch: Latch::Held,
                readiness,
                take,
                ..
            } = self.phase
            {
                self.phase = Phase::Idle;
                return Some(match readiness {
                    Readiness::Starting => Effect::Cancel(take, CancelReason::NoAudioYet),
                    Readiness::Listening => Effect::Finish(take),
                });
            }
        }
        self.key_down = true;
        self.last_key_event = Some(at);

        match self.phase {
            Phase::Idle => Some(self.start_take(at, self.config, match self.config.mode {
                ActivationMode::Toggle => Latch::Latched,
                ActivationMode::Hold | ActivationMode::HoldOrToggle => Latch::Held,
            })),
            Phase::Active {
                take,
                readiness,
                latch,
                tap_deadline,
                ..
            } => {
                // Second tap inside the double-tap window latches hands-free;
                // an expired tap deadline finishes/cancels the stale take first.
                if let Some(deadline) = tap_deadline {
                    if at <= deadline {
                        if let Phase::Active {
                            latch: ref mut l,
                            tap_deadline: ref mut td,
                            ..
                        } = self.phase
                        {
                            *l = Latch::HandsFree;
                            *td = None;
                        }
                        return None;
                    }
                    self.phase = Phase::Idle;
                    return Some(match readiness {
                        Readiness::Starting => Effect::Cancel(take, CancelReason::NoAudioYet),
                        Readiness::Listening => Effect::Finish(take),
                    });
                }
                match latch {
                    Latch::Latched | Latch::HandsFree => {
                        self.phase = Phase::Idle;
                        Some(match readiness {
                            Readiness::Starting => Effect::Cancel(take, CancelReason::NoAudioYet),
                            Readiness::Listening => Effect::Finish(take),
                        })
                    }
                    Latch::Held => None,
                }
            }
        }
    }

    /// System-wide shortcut release edge.
    pub fn release(&mut self, at: Instant) -> Option<Effect> {
        if !self.key_down {
            return None;
        }
        self.key_down = false;
        self.last_key_event = Some(at);

        let Phase::Active {
            take,
            readiness,
            latch,
            config,
            pressed_at,
            tap_deadline,
            ..
        } = self.phase
        else {
            return None;
        };

        if latch != Latch::Held {
            return None;
        }
        let held_for = at.saturating_duration_since(pressed_at);
        match config.mode {
            ActivationMode::Toggle => None,
            ActivationMode::HoldOrToggle if held_for <= TAP_MAX => {
                if let Phase::Active {
                    latch: ref mut l, ..
                } = self.phase
                {
                    *l = Latch::Latched;
                }
                None
            }
            ActivationMode::Hold
                if config.double_tap_hands_free
                    && held_for <= TAP_MAX
                    && tap_deadline.is_none() =>
            {
                if let Phase::Active {
                    tap_deadline: ref mut td,
                    ..
                } = self.phase
                {
                    *td = Some(at + DOUBLE_TAP_WINDOW);
                }
                None
            }
            ActivationMode::Hold | ActivationMode::HoldOrToggle => {
                self.phase = Phase::Idle;
                Some(match readiness {
                    Readiness::Starting => Effect::Cancel(take, CancelReason::NoAudioYet),
                    Readiness::Listening => Effect::Finish(take),
                })
            }
        }
    }

    /// Explicit start command (CLI `--start`, IPC `start`).
    pub fn start_command(&mut self, at: Instant) -> Option<Effect> {
        if matches!(self.phase, Phase::Active { .. }) {
            return None;
        }
        Some(self.start_take(at, self.config, Latch::Latched))
    }

    /// Explicit stop command (CLI `--stop`, IPC `stop`).
    pub fn stop_command(&mut self) -> Option<Effect> {
        let Phase::Active {
            take, readiness, ..
        } = self.phase
        else {
            return None;
        };
        self.phase = Phase::Idle;
        self.key_down = false;
        Some(match readiness {
            Readiness::Starting => Effect::Cancel(take, CancelReason::NoAudioYet),
            Readiness::Listening => Effect::Finish(take),
        })
    }

    /// Explicit toggle command (CLI `--toggle`, IPC `toggle`).
    pub fn toggle_command(&mut self, at: Instant) -> Option<Effect> {
        if matches!(self.phase, Phase::Active { .. }) {
            self.stop_command()
        } else {
            self.start_command(at)
        }
    }

    /// Cancel via Escape key, CLI `--cancel`, or overlay Cancel button.
    pub fn escape(&mut self) -> Option<Effect> {
        let Phase::Active { take, .. } = self.phase else {
            return None;
        };
        self.phase = Phase::Idle;
        self.key_down = false;
        Some(Effect::Cancel(take, CancelReason::Escape))
    }

    /// Audio samples arrived for `take`. Fires [`Effect::Listening`] once.
    pub fn samples_arrived(&mut self, take: TakeId) -> Option<Effect> {
        if let Phase::Active {
            take: active,
            ref mut readiness,
            ..
        } = self.phase
        {
            if active == take && *readiness == Readiness::Starting {
                *readiness = Readiness::Listening;
                return Some(Effect::Listening(take));
            }
        }
        None
    }

    /// Recorder failed to start for `take`.
    pub fn start_failed(&mut self, take: TakeId) {
        if matches!(self.phase, Phase::Active { take: active, .. } if active == take) {
            self.phase = Phase::Idle;
            self.key_down = false;
        }
    }

    /// Microphone input dropped mid-take.
    pub fn input_lost(&mut self, take: TakeId) -> Option<Effect> {
        if matches!(self.phase, Phase::Active { take: active, .. } if active == take) {
            self.phase = Phase::Idle;
            self.key_down = false;
            return Some(Effect::Cancel(take, CancelReason::InputLost));
        }
        None
    }

    /// Advance deadlines (mic stall timeout & double-tap latch window).
    pub fn tick(&mut self, now: Instant) -> Option<Effect> {
        let Phase::Active {
            take,
            readiness,
            started_at,
            tap_deadline,
            ..
        } = self.phase
        else {
            return None;
        };
        if let Some(deadline) = tap_deadline {
            if now >= deadline && !self.key_down {
                self.phase = Phase::Idle;
                return Some(match readiness {
                    Readiness::Starting => Effect::Cancel(take, CancelReason::NoAudioYet),
                    Readiness::Listening => Effect::Finish(take),
                });
            }
        }
        if readiness == Readiness::Starting
            && now.saturating_duration_since(started_at) >= START_STALL
        {
            self.phase = Phase::Idle;
            self.key_down = false;
            return Some(Effect::Cancel(take, CancelReason::MicStalled));
        }
        None
    }

    fn start_take(&mut self, at: Instant, config: ActivationConfig, latch: Latch) -> Effect {
        self.last_take += 1;
        let take = self.last_take;
        self.phase = Phase::Active {
            take,
            readiness: Readiness::Starting,
            latch,
            config,
            started_at: at,
            pressed_at: at,
            tap_deadline: None,
        };
        Effect::Start(take)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toggle_mode_starts_and_stops_on_presses() {
        let mut m = Activation::new(ActivationConfig {
            mode: ActivationMode::Toggle,
            double_tap_hands_free: false,
        });
        let t0 = Instant::now();
        assert_eq!(m.press(t0), Some(Effect::Start(1)));
        assert_eq!(m.release(t0 + Duration::from_millis(50)), None);
        assert_eq!(m.samples_arrived(1), Some(Effect::Listening(1)));
        assert_eq!(m.samples_arrived(1), None);
        assert_eq!(
            m.press(t0 + Duration::from_millis(400)),
            Some(Effect::Finish(1))
        );
    }

    #[test]
    fn hold_mode_double_tap_latches_hands_free() {
        let mut m = Activation::new(ActivationConfig {
            mode: ActivationMode::Hold,
            double_tap_hands_free: true,
        });
        let t0 = Instant::now();
        assert_eq!(m.press(t0), Some(Effect::Start(1)));
        assert_eq!(m.samples_arrived(1), Some(Effect::Listening(1)));
        // First quick tap release waits for second tap.
        assert_eq!(m.release(t0 + Duration::from_millis(120)), None);
        // Second press within DOUBLE_TAP_WINDOW latches hands-free.
        assert_eq!(m.press(t0 + Duration::from_millis(280)), None);
        assert_eq!(m.latch(), Some(Latch::HandsFree));
        assert_eq!(m.release(t0 + Duration::from_millis(360)), None);
        assert_eq!(m.active_take(), Some(1));
        // Next press finishes the hands-free take.
        assert_eq!(
            m.press(t0 + Duration::from_secs(2)),
            Some(Effect::Finish(1))
        );
    }

    #[test]
    fn hold_mode_single_tap_finishes_after_window_expires() {
        let mut m = Activation::new(ActivationConfig {
            mode: ActivationMode::Hold,
            double_tap_hands_free: true,
        });
        let t0 = Instant::now();
        assert_eq!(m.press(t0), Some(Effect::Start(1)));
        assert_eq!(m.samples_arrived(1), Some(Effect::Listening(1)));
        assert_eq!(m.release(t0 + Duration::from_millis(100)), None);
        assert_eq!(
            m.tick(t0 + Duration::from_millis(100) + DOUBLE_TAP_WINDOW),
            Some(Effect::Finish(1))
        );
    }

    #[test]
    fn hold_or_toggle_distinguishes_tap_and_hold() {
        let mut m = Activation::new(ActivationConfig {
            mode: ActivationMode::HoldOrToggle,
            double_tap_hands_free: false,
        });
        let t0 = Instant::now();
        // Short tap latches.
        assert_eq!(m.press(t0), Some(Effect::Start(1)));
        assert_eq!(m.release(t0 + Duration::from_millis(150)), None);
        assert_eq!(m.latch(), Some(Latch::Latched));
        assert_eq!(m.press(t0 + Duration::from_secs(1)), Some(Effect::Cancel(1, CancelReason::NoAudioYet)));
        assert_eq!(m.release(t0 + Duration::from_millis(1080)), None);

        // Long hold finishes on release.
        let t1 = t0 + Duration::from_secs(2);
        assert_eq!(m.press(t1), Some(Effect::Start(2)));
        assert_eq!(m.samples_arrived(2), Some(Effect::Listening(2)));
        assert_eq!(m.release(t1 + Duration::from_millis(600)), Some(Effect::Finish(2)));
    }

    #[test]
    fn mic_stall_cancels_active_take() {
        let mut m = Activation::new(ActivationConfig::default());
        let t0 = Instant::now();
        assert_eq!(m.press(t0), Some(Effect::Start(1)));
        assert_eq!(m.tick(t0 + START_STALL), Some(Effect::Cancel(1, CancelReason::MicStalled)));
        assert_eq!(m.active_take(), None);
    }

    #[test]
    fn auto_repeat_is_ignored_and_lost_release_recovers() {
        let mut m = Activation::new(ActivationConfig {
            mode: ActivationMode::Hold,
            double_tap_hands_free: false,
        });
        let t0 = Instant::now();
        assert_eq!(m.press(t0), Some(Effect::Start(1)));
        assert_eq!(m.samples_arrived(1), Some(Effect::Listening(1)));
        assert_eq!(m.press(t0 + Duration::from_millis(30)), None);
        assert_eq!(
            m.press(t0 + REPEAT_GAP + Duration::from_millis(50)),
            Some(Effect::Finish(1))
        );
    }
}
