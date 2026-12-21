//! UI-free focus-safe delivery controller hoisted from `crates/app/src/delivery.rs`.
//!
//! Preserves all Starling delivery invariants:
//! - Bounded focus capture at take start ([`CAPTURE_BUDGET`]) so a stalled
//!   display never hangs recording startup.
//! - Focus-safe revalidation before typing and before every chunk.
//! - AT-SPI insertion-boundary read (never password fields, bounded by
//!   [`READ_BUDGET`]).
//! - Explicit terminal-safe paste fallback (`Shift+Insert` for terminals,
//!   `Cmd+V` on macOS, `Ctrl+V` elsewhere) with clipboard save & conditional
//!   restore.
//! - "Paste last dictation" captures a fresh target — never re-targeting
//!   the original window behind the user's back.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use starling_insertion::paste::{
    ClipboardAccess, LastDictation, PasteChord, DEFAULT_PASTE_RESTORE_DELAY,
};
use starling_insertion::{FieldAnchor, InsertError, Inserter, Surrounding, TargetSnapshot};
use starling_processing::boundary::{self, BoundaryChange, BoundaryContext, BoundaryOptions};

/// How long start waits for a capture's display round trip.
pub const CAPTURE_BUDGET: Duration = Duration::from_millis(100);
/// How long after capture the focused field may be located.
pub const LOCATE_BUDGET: Duration = Duration::from_millis(250);
/// How long typing waits for surrounding text before falling back to raw text.
pub const READ_BUDGET: Duration = Duration::from_millis(200);
/// After which a stuck capture worker is abandoned.
const STUCK_CAPTURE: Duration = Duration::from_secs(5);
const MAX_ABANDONED_CAPTURES: usize = 2;

/// Slot populated asynchronously with the focused field anchor at capture time.
#[derive(Clone)]
pub struct FieldSlot(Arc<FieldCell>);

struct FieldCell {
    field: Mutex<Option<Option<FieldAnchor>>>,
    set: Condvar,
    deadline: Instant,
}

impl Default for FieldSlot {
    fn default() -> Self {
        Self(Arc::new(FieldCell {
            field: Mutex::new(None),
            set: Condvar::new(),
            deadline: Instant::now() + CAPTURE_BUDGET + LOCATE_BUDGET,
        }))
    }
}

impl FieldSlot {
    fn lock(&self) -> std::sync::MutexGuard<'_, Option<Option<FieldAnchor>>> {
        self.0.field.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn set(&self, field: Option<FieldAnchor>) {
        let mut slot = self.lock();
        if slot.is_none() {
            *slot = Some(field);
            self.0.set.notify_all();
        }
    }

    pub fn wait(&self) -> Option<FieldAnchor> {
        let mut slot = self.lock();
        while slot.is_none() {
            let left = self.0.deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return None;
            }
            slot = self
                .0
                .set
                .wait_timeout(slot, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
        slot.clone().flatten()
    }
}

struct OutGuard(Arc<AtomicBool>);
impl Drop for OutGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

#[derive(Default)]
struct Workers {
    next: u64,
    current: Option<(u64, Instant)>,
    abandoned: Vec<u64>,
}

/// Bounded worker tracker preventing a wedged display server from spawning
/// unbounded capture threads.
#[derive(Default)]
pub struct CaptureWorkers {
    state: Mutex<Workers>,
    locating: Arc<AtomicBool>,
}

impl CaptureWorkers {
    fn start(&self, stuck_after: Duration) -> Option<u64> {
        let mut workers = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((id, started)) = workers.current {
            if started.elapsed() < stuck_after || workers.abandoned.len() >= MAX_ABANDONED_CAPTURES
            {
                return None;
            }
            workers.abandoned.push(id);
        }
        workers.next += 1;
        let id = workers.next;
        workers.current = Some((id, Instant::now()));
        Some(id)
    }

    fn finish(&self, id: u64) {
        let mut workers = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if workers.current.is_some_and(|(cur, _)| cur == id) {
            workers.current = None;
        }
        workers.abandoned.retain(|&ab| ab != id);
    }
}

struct CaptureGuard(Arc<CaptureWorkers>, u64);
impl Drop for CaptureGuard {
    fn drop(&mut self) {
        self.0.finish(self.1);
    }
}

/// What was captured when a take started.
#[derive(Clone)]
pub struct CaptureRecord {
    pub target: Result<TargetSnapshot, InsertError>,
    pub at: Instant,
    pub field: FieldSlot,
}

/// Outcome of a delivery attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeliveryOutcome {
    pub delivered_text: String,
    pub evidence: String,
    pub used_paste_chord: Option<PasteChord>,
    pub clipboard_restored: Option<bool>,
    pub boundary_changes: Vec<String>,
}

/// High-level focus-safe delivery coordinator owned by `starlingd`.
pub struct DeliveryCoordinator {
    inserter: Arc<Inserter>,
    workers: Arc<CaptureWorkers>,
    reading: Arc<AtomicBool>,
    pub last_dictation: LastDictation,
}

impl DeliveryCoordinator {
    pub fn new(inserter: Arc<Inserter>) -> Self {
        Self {
            inserter,
            workers: Arc::new(CaptureWorkers::default()),
            reading: Arc::new(AtomicBool::new(false)),
            last_dictation: LastDictation::default(),
        }
    }

    pub fn inserter(&self) -> &Arc<Inserter> {
        &self.inserter
    }

    /// Capture the focused target within [`CAPTURE_BUDGET`]. When `locate`
    /// is true, asynchronously locate the focused text field for insertion
    /// boundary adjustment.
    pub fn capture(&self, locate: bool) -> CaptureRecord {
        let at = Instant::now();
        let field = FieldSlot::default();
        if !locate {
            field.set(None);
        }
        let deadline = at + CAPTURE_BUDGET;
        let Some(id) = self.workers.start(STUCK_CAPTURE) else {
            field.set(None);
            return CaptureRecord {
                target: Err(InsertError::Unavailable {
                    reason: "the display has not answered an earlier focus check".to_string(),
                }),
                at,
                field,
            };
        };
        let (tx, rx) = mpsc::channel();
        let guard = CaptureGuard(self.workers.clone(), id);
        let inserter = self.inserter.clone();
        let locating = self.workers.locating.clone();
        let slot = locate.then(|| field.clone());
        let spawned = std::thread::Builder::new()
            .name("starling-capture".into())
            .spawn(move || {
                let target = inserter.capture();
                let answered = Instant::now();
                drop(guard);
                let ok_target = target.as_ref().ok().cloned();
                let _ = tx.send((target, answered));
                if let Some(slot) = slot {
                    let located = ok_target.and_then(|t| {
                        if locating.swap(true, Ordering::SeqCst) {
                            return None;
                        }
                        let _g = OutGuard(locating);
                        let anchor = inserter.locate_field(&t)?;
                        (answered.elapsed() <= LOCATE_BUDGET).then_some(anchor)
                    });
                    slot.set(located);
                }
            });
        let target = if let Err(err) = spawned {
            field.set(None);
            Err(InsertError::Unavailable {
                reason: format!("cannot start focus check: {err}"),
            })
        } else {
            match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                Ok((target, answered)) if answered <= deadline => target,
                _ => Err(InsertError::Unavailable {
                    reason: "the display did not answer which window has focus in time".to_string(),
                }),
            }
        };
        CaptureRecord { target, at, field }
    }

    /// Deliver `text` to a previously captured target, adjusting the boundary
    /// when safe, and falling back to clipboard paste (with terminal-safe
    /// `Shift+Insert`) only when `clipboard` is supplied and synthetic typing
    /// refuses due to multiline text or caller opts into fallback.
    pub fn deliver(
        &self,
        capture: &CaptureRecord,
        text: &str,
        stored_id: Option<String>,
        mode: Option<String>,
        allow_unverified: bool,
        clipboard: Option<&dyn ClipboardAccess>,
    ) -> Result<DeliveryOutcome, InsertError> {
        self.last_dictation.record(text, stored_id, mode);
        let target = capture.target.clone()?;
        if !self.inserter.verifies(&target) && !allow_unverified {
            return Err(InsertError::Unavailable {
                reason: "target cannot be verified on this compositor; opt in or paste manually"
                    .to_string(),
            });
        }

        let (to_send, changes) = self
            .boundary_adjust(&target, &capture.field, text)
            .unwrap_or_else(|| (text.to_string(), Vec::new()));

        match self.inserter.insert(&target, &to_send, &|| None) {
            Ok(receipt) => Ok(DeliveryOutcome {
                delivered_text: to_send,
                evidence: receipt.evidence.to_string(),
                used_paste_chord: None,
                clipboard_restored: None,
                boundary_changes: changes,
            }),
            Err(InsertError::MultilineUnsupported) if clipboard.is_some() => {
                let outcome = self.inserter.paste_fallback(
                    clipboard.unwrap(),
                    &target,
                    &to_send,
                    None,
                    DEFAULT_PASTE_RESTORE_DELAY,
                    &|| None,
                )?;
                Ok(DeliveryOutcome {
                    delivered_text: to_send,
                    evidence: outcome.receipt.evidence.to_string(),
                    used_paste_chord: Some(outcome.chord),
                    clipboard_restored: Some(outcome.clipboard_restored),
                    boundary_changes: changes,
                })
            }
            Err(err) => Err(err),
        }
    }

    /// Explicitly paste the last remembered dictation into a **freshly
    /// captured** focused target.
    pub fn paste_last(
        &self,
        clipboard: &dyn ClipboardAccess,
        allow_unverified: bool,
    ) -> Result<DeliveryOutcome, InsertError> {
        let entry = self.last_dictation.peek().ok_or_else(|| InsertError::Rejected {
            reason: "no recent dictation available to paste".to_string(),
        })?;
        let capture = self.capture(false);
        let target = capture.target?;
        if !self.inserter.verifies(&target) && !allow_unverified {
            return Err(InsertError::Unavailable {
                reason: "target cannot be verified on this compositor; opt in or paste manually"
                    .to_string(),
            });
        }
        let outcome = self.inserter.paste_fallback(
            clipboard,
            &target,
            &entry.text,
            None,
            DEFAULT_PASTE_RESTORE_DELAY,
            &|| None,
        )?;
        Ok(DeliveryOutcome {
            delivered_text: entry.text,
            evidence: outcome.receipt.evidence.to_string(),
            used_paste_chord: Some(outcome.chord),
            clipboard_restored: Some(outcome.clipboard_restored),
            boundary_changes: Vec::new(),
        })
    }

    fn boundary_adjust(
        &self,
        target: &TargetSnapshot,
        field: &FieldSlot,
        text: &str,
    ) -> Option<(String, Vec<String>)> {
        let anchor = field.wait();
        if self.reading.swap(true, Ordering::SeqCst) {
            return None;
        }
        let read_guard = OutGuard(self.reading.clone());
        let inserter = self.inserter.clone();
        let target = target.clone();
        let text = text.to_string();
        let (tx, rx) = mpsc::channel();
        let spawned = std::thread::Builder::new()
            .name("starling-boundary".into())
            .spawn(move || {
                let _g = read_guard;
                // Ask the backend directly too (e.g. macOS AXUIElement), falling
                // back to the captured AT-SPI field anchor on Linux.
                let surrounding = inserter.surrounding_text(&target, anchor.as_ref());
                let adjusted = match surrounding {
                    Surrounding::Text(s) => {
                        let ctx = BoundaryContext {
                            before: &s.before,
                            after: &s.after,
                            showing_hint: false,
                        };
                        let res = boundary::adjust(&text, &ctx, &BoundaryOptions::default());
                        (!res.is_unchanged()).then(|| {
                            let changes = res
                                .changes
                                .iter()
                                .map(|c| match c {
                                    BoundaryChange::LeadingSpace => "leading_space".to_string(),
                                    BoundaryChange::FirstLetterCase => {
                                        "first_letter_case".to_string()
                                    }
                                })
                                .collect();
                            (res.text, changes)
                        })
                    }
                    _ => None,
                };
                let _ = tx.send(adjusted);
            });
        if spawned.is_err() {
            return None;
        }
        rx.recv_timeout(READ_BUDGET).ok().flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use starling_insertion::paste::{MemoryClipboard, PasteChord};
    use starling_insertion::testing::{FakeBackend, FakeTarget};

    #[test]
    fn deliver_falls_back_to_shift_insert_for_multiline_terminal_paste() {
        let fake = Arc::new(FakeBackend::new());
        fake.focus(FakeTarget::named("alacritty", "zsh"));
        let inserter = Arc::new(Inserter::with_backends(vec![Box::new(fake.clone())]));
        let coord = DeliveryCoordinator::new(inserter);
        let capture = coord.capture(false);
        let clipboard = MemoryClipboard::new(Some("original"));

        let outcome = coord
            .deliver(
                &capture,
                "echo one\necho two",
                Some("s1".into()),
                Some("direct".into()),
                false,
                Some(&clipboard),
            )
            .unwrap();
        assert_eq!(outcome.used_paste_chord, Some(PasteChord::ShiftInsert));
        assert_eq!(outcome.clipboard_restored, Some(true));
        assert_eq!(clipboard.current_text().as_deref(), Some("original"));
    }

    #[test]
    fn paste_last_captures_fresh_target() {
        let fake = Arc::new(FakeBackend::new());
        fake.focus(FakeTarget::named("Notes", "one"));
        let inserter = Arc::new(Inserter::with_backends(vec![Box::new(fake.clone())]));
        let coord = DeliveryCoordinator::new(inserter);
        coord.last_dictation.record("remembered", None, None);

        // User switches to kitty before pasting last dictation.
        fake.focus(FakeTarget::named("kitty", "bash"));
        let clipboard = MemoryClipboard::new(Some("keep"));
        let outcome = coord.paste_last(&clipboard, false).unwrap();
        assert_eq!(outcome.delivered_text, "remembered");
        assert_eq!(outcome.used_paste_chord, Some(PasteChord::ShiftInsert));
        assert_eq!(clipboard.current_text().as_deref(), Some("keep"));
    }
}
