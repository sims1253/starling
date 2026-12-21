//! The scripted [`FakeBackend`] (feature `test-doubles`): focus,
//! identity and failures under test control, with no X server or
//! Windows session; and the scripted field reader [`FakeFields`].

use std::sync::{Arc, Mutex, MutexGuard};

use crate::{
    format_ref, insertion_guards, merge_excluded_pids, BackendKind, FieldAnchor, FieldReader,
    InsertError, InsertReceipt, InsertionBackend, Surrounding, SurroundingText, TargetCheck,
    TargetSnapshot, EVIDENCE_SYNTHETIC_KEYS,
};

/// One scripted focused target.
#[derive(Debug, Clone)]
pub struct FakeTarget {
    pub app: Option<String>,
    pub title: Option<String>,
    pub pid: Option<u32>,
}

impl FakeTarget {
    /// A target of another app (pid 4213).
    pub fn named(app: &str, title: &str) -> FakeTarget {
        FakeTarget {
            app: Some(app.to_string()),
            title: Some(title.to_string()),
            pid: Some(4213),
        }
    }

    /// A target owned by the test process itself.
    pub fn owned_by_this_process() -> FakeTarget {
        FakeTarget {
            app: Some("Starling".to_string()),
            title: Some("Starling notes".to_string()),
            pid: Some(std::process::id()),
        }
    }
}

/// What `insert` does once the guards pass.
#[derive(Debug, Clone)]
pub enum InsertBehavior {
    Type,
    FailWith(InsertError),
}

struct State {
    availability: Result<(), InsertError>,
    focus: Option<FakeTarget>,
    /// Minted per [`FakeBackend::focus`] call, so repeated captures of one
    /// focus yield the same ref.
    focus_id: u32,
    destroyed_ref: Option<String>,
    insert_behavior: InsertBehavior,
    revalidate_failure: Option<InsertError>,
    verifies_target: bool,
    /// How long `capture` takes, like a display slow to answer.
    capture_delay: std::time::Duration,
    /// How long `availability` takes, and how often it was asked.
    availability_delay: std::time::Duration,
    availability_checks: usize,
    /// `capture` panics, like a backend with a bug.
    capture_panics: bool,
    key_hook: Option<KeyHook>,
    paste_hook: Option<PasteHook>,
    paste_chords: Vec<(String, crate::paste::PasteChord)>,
    insertions: Vec<(String, String)>,
    /// Every key `insert_guarded` sent, in arrival order, as one field
    /// would receive them.
    field: String,
    /// What the backend's own `surrounding_text` answers.
    surrounding: Surrounding,
}

/// Runs before each character `insert_guarded` types, with its index.
type KeyHook = Arc<dyn Fn(usize) + Send + Sync>;
/// Runs after a paste chord is recorded.
type PasteHook = Arc<dyn Fn(crate::paste::PasteChord) + Send + Sync>;

impl State {
    fn current_ref(&self) -> Option<String> {
        let target = self.focus.as_ref()?;
        Some(format_ref(
            BackendKind::Fake,
            self.focus_id,
            self.focus_id,
            target.pid,
        ))
    }
}

pub struct FakeBackend {
    state: Mutex<State>,
    excluded_pids: Vec<u32>,
}

impl Default for FakeBackend {
    fn default() -> Self {
        FakeBackend::new()
    }
}

impl FakeBackend {
    /// A ready backend with nothing focused, refusing only this process.
    pub fn new() -> FakeBackend {
        FakeBackend::with_excluded_pids(Vec::new())
    }

    pub fn with_excluded_pids(excluded_pids: Vec<u32>) -> FakeBackend {
        FakeBackend {
            state: Mutex::new(State {
                availability: Ok(()),
                focus: None,
                focus_id: 0,
                destroyed_ref: None,
                insert_behavior: InsertBehavior::Type,
                revalidate_failure: None,
                verifies_target: true,
                capture_delay: std::time::Duration::ZERO,
                availability_delay: std::time::Duration::ZERO,
                availability_checks: 0,
                capture_panics: false,
                key_hook: None,
                paste_hook: None,
                paste_chords: Vec::new(),
                insertions: Vec::new(),
                field: String::new(),
                surrounding: Surrounding::Unsupported,
            }),
            excluded_pids: merge_excluded_pids(excluded_pids),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().expect("fake backend state")
    }

    /// Focus `target`; refs captured under an earlier focus now revalidate
    /// as `Changed`.
    pub fn focus(&self, target: FakeTarget) {
        let mut state = self.state();
        state.focus_id += 1;
        state.focus = Some(target);
        state.destroyed_ref = None;
    }

    /// Clear focus entirely.
    pub fn blur(&self) {
        self.state().focus = None;
    }

    /// Close the focused window: its ref revalidates as `Gone`.
    pub fn destroy_target(&self) {
        let mut state = self.state();
        state.destroyed_ref = state.current_ref();
        state.focus = None;
    }

    pub fn set_availability(&self, availability: Result<(), InsertError>) {
        self.state().availability = availability;
    }

    pub fn set_insert_behavior(&self, behavior: InsertBehavior) {
        self.state().insert_behavior = behavior;
    }

    /// Make every `revalidate` (including the one inside `insert`) fail
    /// with `error` until called again with `None`.
    pub fn fail_revalidate(&self, error: Option<InsertError>) {
        self.state().revalidate_failure = error;
    }

    /// Behave like a backend without target identity (Wayland): only
    /// [`InsertionBackend::verifies_target`] changes, so tests can drive
    /// the callers' gating.
    pub fn set_verifies_target(&self, verifies: bool) {
        self.state().verifies_target = verifies;
    }

    /// Make `capture` take `delay` before it answers (with the focus as
    /// it is then).
    pub fn set_capture_delay(&self, delay: std::time::Duration) {
        self.state().capture_delay = delay;
    }

    /// Make `capture` panic (after its delay) until called with `false`.
    pub fn set_capture_panics(&self, panics: bool) {
        self.state().capture_panics = panics;
    }

    /// Make `availability` take `delay` before it answers, like a
    /// display that connects but is slow to reply.
    pub fn set_availability_delay(&self, delay: std::time::Duration) {
        self.state().availability_delay = delay;
    }

    /// How many times `availability` was asked.
    pub fn availability_checks(&self) -> usize {
        self.state().availability_checks
    }

    /// Run `hook` with each character's index before `insert_guarded`
    /// checks its `stop` for that character: lets a test change what the
    /// caller sees mid-typing.
    pub fn on_key(&self, hook: impl Fn(usize) + Send + Sync + 'static) {
        self.state().key_hook = Some(Arc::new(hook));
    }

    /// What the backend itself reports as surrounding text from now on.
    pub fn set_surrounding(&self, surrounding: Surrounding) {
        self.state().surrounding = surrounding;
    }

    /// The `(target_ref, text)` pairs `insert` accepted, in order.
    pub fn insertions(&self) -> Vec<(String, String)> {
        self.state().insertions.clone()
    }

    /// Every key sent so far, across inserts, in the order it arrived:
    /// what a single field would hold, so overlapping inserts show up
    /// mixed.
    pub fn field(&self) -> String {
        self.state().field.clone()
    }

    /// Hook invoked when [`FakeBackend::send_paste_chord`] fires.
    pub fn on_paste_chord(&self, hook: impl Fn(crate::paste::PasteChord) + Send + Sync + 'static) {
        self.state().paste_hook = Some(Arc::new(hook));
    }

    pub fn paste_chords(&self) -> Vec<(String, crate::paste::PasteChord)> {
        self.state().paste_chords.clone()
    }
}

impl InsertionBackend for FakeBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Fake
    }

    fn verifies_target(&self) -> bool {
        self.state().verifies_target
    }

    fn availability(&self) -> Result<(), InsertError> {
        let delay = {
            let mut state = self.state();
            state.availability_checks += 1;
            state.availability_delay
        };
        if !delay.is_zero() {
            std::thread::sleep(delay);
        }
        self.state().availability.clone()
    }

    fn capture(&self) -> Result<TargetSnapshot, InsertError> {
        let delay = self.state().capture_delay;
        if !delay.is_zero() {
            std::thread::sleep(delay);
        }
        let state = self.state();
        if state.capture_panics {
            drop(state);
            panic!("fake backend: capture panicked");
        }
        let (Some(target), Some(target_ref)) = (state.focus.clone(), state.current_ref()) else {
            return Err(InsertError::Rejected {
                reason: "no window has input focus".to_string(),
            });
        };
        if target
            .pid
            .is_some_and(|pid| self.excluded_pids.contains(&pid))
        {
            return Err(InsertError::TargetIsStarling);
        }
        Ok(TargetSnapshot {
            backend: BackendKind::Fake,
            target_ref,
            app: target.app,
            title: target.title,
            pid: target.pid,
        })
    }

    fn revalidate(&self, target: &TargetSnapshot) -> Result<TargetCheck, InsertError> {
        let state = self.state();
        if let Some(error) = &state.revalidate_failure {
            return Err(error.clone());
        }
        if state.destroyed_ref.as_ref() == Some(&target.target_ref) {
            return Ok(TargetCheck::Gone);
        }
        let actual = state
            .current_ref()
            .unwrap_or_else(|| "fake:none".to_string());
        Ok(if actual == target.target_ref {
            TargetCheck::Same
        } else {
            TargetCheck::Changed {
                expected: target.target_ref.clone(),
                actual,
            }
        })
    }

    fn surrounding_text(&self, _target: &TargetSnapshot) -> Surrounding {
        self.state().surrounding.clone()
    }

    fn insert(&self, target: &TargetSnapshot, text: &str) -> Result<InsertReceipt, InsertError> {
        self.insert_guarded(target, text, &|| None)
    }

    /// Checks the target right before typing, then `stop` before every
    /// character like the Wayland backend: a failed check types nothing,
    /// a stop part-way is a partial delivery. The text is recorded only
    /// when every character went out.
    fn insert_guarded(
        &self,
        target: &TargetSnapshot,
        text: &str,
        stop: &dyn Fn() -> Option<InsertError>,
    ) -> Result<InsertReceipt, InsertError> {
        insertion_guards(text, target.pid, &self.excluded_pids)?;
        match self.revalidate(target)? {
            TargetCheck::Same => {}
            TargetCheck::Changed { expected, actual } => {
                return Err(InsertError::TargetChanged { expected, actual })
            }
            TargetCheck::Gone => return Err(InsertError::TargetGone),
        }
        let (hook, behavior) = {
            let state = self.state();
            // The live pid decides ownership, like the real backends' checks.
            let live_pid = state.focus.as_ref().and_then(|focus| focus.pid);
            if live_pid.is_some_and(|pid| self.excluded_pids.contains(&pid)) {
                return Err(InsertError::TargetIsStarling);
            }
            (state.key_hook.clone(), state.insert_behavior.clone())
        };
        if let InsertBehavior::FailWith(error) = behavior {
            return Err(error);
        }
        let total_chars = text.chars().count();
        for (index, character) in text.chars().enumerate() {
            if let Some(hook) = &hook {
                hook(index);
            }
            match stop() {
                None => self.state().field.push(character),
                Some(error) if index == 0 => return Err(error),
                Some(error) => {
                    return Err(InsertError::PartialDelivery {
                        delivered_chars: index,
                        total_chars,
                        cause: Box::new(error),
                    })
                }
            }
        }
        self.state()
            .insertions
            .push((target.target_ref.clone(), text.to_string()));
        Ok(InsertReceipt {
            evidence: EVIDENCE_SYNTHETIC_KEYS,
        })
    }

    fn send_paste_chord(
        &self,
        target: &TargetSnapshot,
        chord: crate::paste::PasteChord,
        stop: &dyn Fn() -> Option<InsertError>,
    ) -> Result<(), InsertError> {
        if let Some(error) = stop() {
            return Err(error);
        }
        match self.revalidate(target)? {
            TargetCheck::Same => {}
            TargetCheck::Changed { expected, actual } => {
                return Err(InsertError::TargetChanged { expected, actual })
            }
            TargetCheck::Gone => return Err(InsertError::TargetGone),
        }
        let hook = {
            let mut state = self.state();
            let live_pid = state.focus.as_ref().and_then(|focus| focus.pid);
            if live_pid.is_some_and(|pid| self.excluded_pids.contains(&pid)) {
                return Err(InsertError::TargetIsStarling);
            }
            state.paste_chords.push((target.target_ref.clone(), chord));
            state.paste_hook.clone()
        };
        if let Some(hook) = hook {
            hook(chord);
        }
        Ok(())
    }
}

/// The scripted field reader: one focused field at a time, a text
/// field (`before`) or a password field, located like AT-SPI does and
/// read only while it is still the focused one.
#[derive(Default)]
pub struct FakeFields {
    state: Mutex<FieldsState>,
    released: std::sync::Condvar,
}

#[derive(Default)]
struct FieldsState {
    /// The focused field and what it holds before the caret; `None`
    /// before: a password field.
    focused: Option<(FieldAnchor, Option<String>)>,
    next_path: u32,
    locates: usize,
    /// How long `locate` takes, like a big accessibility tree.
    locate_delay: std::time::Duration,
    /// `read` does not answer until released, like an application busy
    /// elsewhere.
    reads_held: bool,
    /// Reads that returned a field's text.
    text_reads: usize,
}

impl FakeFields {
    pub fn new() -> FakeFields {
        FakeFields::default()
    }

    fn state(&self) -> MutexGuard<'_, FieldsState> {
        self.state.lock().expect("fake fields state")
    }

    fn focus(&self, before: Option<&str>) {
        let mut state = self.state();
        state.next_path += 1;
        let anchor = FieldAnchor {
            bus_name: ":1.42".to_string(),
            path: format!("/org/a11y/atspi/accessible/{}", state.next_path),
            pid: 4213,
        };
        state.focused = Some((anchor, before.map(str::to_string)));
    }

    /// A new text field takes focus, holding `before` before its caret.
    /// Fields located earlier are no longer read.
    pub fn focus_text(&self, before: &str) {
        self.focus(Some(before));
    }

    /// A password field takes focus.
    pub fn focus_password(&self) {
        self.focus(None);
    }

    /// The focused text field's text before the caret changes (typing).
    pub fn set_before(&self, before: &str) {
        if let Some((_, Some(text))) = self.state().focused.as_mut() {
            *text = before.to_string();
        }
    }

    /// Nothing is focused any more.
    pub fn blur(&self) {
        self.state().focused = None;
    }

    /// Make `locate` take `delay` before it answers.
    pub fn set_locate_delay(&self, delay: std::time::Duration) {
        self.state().locate_delay = delay;
    }

    /// Hold every `read` until released, or release them.
    pub fn hold_reads(&self, held: bool) {
        self.state().reads_held = held;
        self.released.notify_all();
    }

    pub fn locates(&self) -> usize {
        self.state().locates
    }

    /// How many reads returned a field's text.
    pub fn text_reads(&self) -> usize {
        self.state().text_reads
    }
}

impl FieldReader for FakeFields {
    fn locate(&self, _target: &TargetSnapshot) -> Option<FieldAnchor> {
        let delay = self.state().locate_delay;
        if !delay.is_zero() {
            std::thread::sleep(delay);
        }
        let mut state = self.state();
        state.locates += 1;
        state.focused.as_ref().map(|(anchor, _)| anchor.clone())
    }

    fn read(&self, _target: &TargetSnapshot, field: &FieldAnchor) -> Surrounding {
        let mut state = self.state();
        while state.reads_held {
            state = self.released.wait(state).expect("fake fields state");
        }
        let before = match &state.focused {
            Some((anchor, _)) if anchor != field => return Surrounding::Unsupported,
            None => return Surrounding::Unsupported,
            Some((_, None)) => return Surrounding::Protected,
            Some((_, Some(before))) => before.clone(),
        };
        state.text_reads += 1;
        Surrounding::Text(SurroundingText {
            before,
            after: String::new(),
            selection: None,
        })
    }
}

/// Lets one reader be shared between an [`crate::Inserter`] and the test
/// scripting it.
impl FieldReader for Arc<FakeFields> {
    fn locate(&self, target: &TargetSnapshot) -> Option<FieldAnchor> {
        (**self).locate(target)
    }

    fn read(&self, target: &TargetSnapshot, field: &FieldAnchor) -> Surrounding {
        (**self).read(target, field)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_is_stable_and_refuses_nothing_focused_or_starling() {
        let fake = FakeBackend::new();
        assert!(matches!(fake.capture(), Err(InsertError::Rejected { .. })));

        fake.focus(FakeTarget::named("Notes", "Meeting notes"));
        let target = fake.capture().unwrap();
        assert_eq!(target.app.as_deref(), Some("Notes"));
        assert_eq!(target.pid, Some(4213));
        assert_eq!(fake.capture().unwrap().target_ref, target.target_ref);

        fake.focus(FakeTarget::owned_by_this_process());
        assert_eq!(fake.capture(), Err(InsertError::TargetIsStarling));
    }

    #[test]
    fn revalidate_tracks_focus_changes_blur_and_destruction() {
        let fake = FakeBackend::new();
        fake.focus(FakeTarget::named("Notes", "Meeting notes"));
        let notes = fake.capture().unwrap();
        assert_eq!(fake.revalidate(&notes), Ok(TargetCheck::Same));

        fake.focus(FakeTarget::named("Browser", "A tab"));
        let browser = fake.capture().unwrap();
        assert_eq!(
            fake.revalidate(&notes),
            Ok(TargetCheck::Changed {
                expected: notes.target_ref.clone(),
                actual: browser.target_ref.clone(),
            })
        );

        fake.blur();
        assert!(matches!(
            fake.revalidate(&browser),
            Ok(TargetCheck::Changed { actual, .. }) if actual == "fake:none"
        ));

        fake.focus(FakeTarget::named("Notes", "Meeting notes"));
        let notes_again = fake.capture().unwrap();
        fake.destroy_target();
        assert_eq!(fake.revalidate(&notes_again), Ok(TargetCheck::Gone));
    }

    #[test]
    fn insert_records_only_what_passes_the_guards() {
        let fake = FakeBackend::new();
        fake.focus(FakeTarget::named("Notes", "Meeting notes"));
        let target = fake.capture().unwrap();
        fake.insert(&target, "Café, bitte.").unwrap();
        assert_eq!(
            fake.insert(&target, "no\nenter"),
            Err(InsertError::MultilineUnsupported)
        );
        fake.focus(FakeTarget::named("Browser", "A tab"));
        assert!(matches!(
            fake.insert(&target, "somewhere else"),
            Err(InsertError::TargetChanged { .. })
        ));
        assert_eq!(
            fake.insertions(),
            vec![(target.target_ref.clone(), "Café, bitte.".to_string())]
        );
    }

    #[test]
    fn excluded_pids_refuse_at_capture_and_at_insert() {
        // A host-configured exclusion: pid 555 is the app, not this process.
        let fake = FakeBackend::with_excluded_pids(vec![555]);
        fake.focus(FakeTarget {
            app: None,
            title: None,
            pid: Some(555),
        });
        assert_eq!(fake.capture(), Err(InsertError::TargetIsStarling));

        // A target captured elsewhere is refused once its pid is excluded.
        let other = FakeBackend::new();
        other.focus(FakeTarget::named("Notes", "Meeting notes"));
        let target = other.capture().unwrap();
        let strict = FakeBackend::with_excluded_pids(vec![4213]);
        assert_eq!(
            strict.insert(&target, "hello"),
            Err(InsertError::TargetIsStarling)
        );
        assert!(strict.insertions().is_empty());
    }
}
