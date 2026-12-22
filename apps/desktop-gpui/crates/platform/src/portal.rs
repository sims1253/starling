//! Wayland global shortcuts through the XDG
//! `org.freedesktop.portal.GlobalShortcuts` portal (KDE, GNOME 48+, Hyprland).
//!
//! The desktop owns the keys: Starling proposes a trigger, the desktop asks the
//! user, and later reports what was chosen. [`GlobalHotkeyListener`] is the
//! only caller and hides this behind the same key events as an X11 grab.
//!
//! [`GlobalHotkeyListener`]: crate::shortcut::GlobalHotkeyListener

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};
use zbus::zvariant::{as_value, Type};
use zbus::{Connection, MatchRule, Message, MessageStream, ObjectPath, OwnedVariant, Variant};

use crate::shortcut::{
    BindingAction, BindingSet, DesktopShortcut, GlobalHotkeyEvent, ListenerEvent,
};
use crate::xdg_entry::{self, APP_ID};

const SERVICE: &str = "org.freedesktop.portal.Desktop";
const PATH: &str = "/org/freedesktop/portal/desktop";
const SHORTCUTS: &str = "org.freedesktop.portal.GlobalShortcuts";
const REQUEST: &str = "org.freedesktop.portal.Request";
const SESSION: &str = "org.freedesktop.portal.Session";

const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
const RETRY_MIN: Duration = Duration::from_secs(1);
const RETRY_MAX: Duration = Duration::from_secs(60);

/// A running portal worker. Dropping it ends the portal session.
pub(crate) struct Portal {
    configure: UnboundedSender<()>,
    bound: Arc<AtomicBool>,
    version: u32,
}

impl Portal {
    /// Starts binding `set`, or returns `None` when this desktop has no
    /// GlobalShortcuts portal. With `ask` false nothing is bound, and so no
    /// dialog appears, until [`Self::configure`].
    pub(crate) fn start(
        set: &BindingSet,
        ask: bool,
        events: mpsc::Sender<ListenerEvent>,
    ) -> Option<Self> {
        let entries = dirs::data_dir().map(|dir| dir.join("applications"));
        Self::start_on(None, entries, set, ask, events)
    }

    /// `bus` is the D-Bus address, or `None` for the session bus.
    fn start_on(
        bus: Option<String>,
        entries: Option<PathBuf>,
        set: &BindingSet,
        ask: bool,
        events: mpsc::Sender<ListenerEvent>,
    ) -> Option<Self> {
        let (configure, mut commands) = unbounded_channel();
        let bound = Arc::new(AtomicBool::new(false));
        let worker = Worker {
            bus,
            shortcuts: set
                .all()
                .iter()
                .map(|(action, shortcut)| (*action, shortcut.xdg_trigger()))
                .collect(),
            bound: bound.clone(),
            events,
        };
        let (found, version) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("starling-portal".into())
            .spawn(move || {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build();
                let Ok(runtime) = runtime else { return };
                runtime.block_on(async move {
                    let probe = tokio::time::timeout(PROBE_TIMEOUT, worker.probe()).await;
                    match probe {
                        Ok(Ok(version)) => {
                            if found.send(version).is_err() {
                                return;
                            }
                        }
                        Ok(Err(err)) => {
                            log::info!("no GlobalShortcuts portal: {err}");
                            return;
                        }
                        Err(_) => {
                            log::warn!("the desktop portal did not answer");
                            return;
                        }
                    }
                    if let Some(dir) = entries {
                        if let Err(err) = ensure_desktop_entry(&dir) {
                            log::warn!("could not write {APP_ID}.desktop: {err}");
                        }
                    }
                    worker.run(ask, &mut commands).await;
                });
            })
            .ok()?;
        Some(Self {
            configure,
            bound,
            version: version.recv().ok()?,
        })
    }

    /// Opens the desktop's own shortcut dialog.
    pub(crate) fn configure(&self) -> Result<(), String> {
        if self.version < 2 && self.bound.load(Ordering::SeqCst) {
            return Err("change it in your desktop's shortcut settings".to_string());
        }
        self.configure
            .send(())
            .map_err(|_| "the desktop portal connection has ended".to_string())
    }
}

/// Why a portal session ended.
enum End {
    /// The listener was dropped.
    Quit,
    /// Nothing more happens until the user asks for a shortcut again.
    Stopped(DesktopShortcut),
    /// The portal is unreachable or restarting.
    Unreachable(String),
}

impl From<zbus::Error> for End {
    fn from(err: zbus::Error) -> Self {
        End::Unreachable(err.to_string())
    }
}

enum Step {
    Signal(Message),
    Configure,
}

/// Results of the portal requests used here.
#[derive(Deserialize, Type)]
#[zvariant(signature = "dict")]
struct Results {
    #[serde(default, with = "as_value::optional")]
    session_handle: Option<String>,
    #[serde(default, with = "as_value::optional")]
    shortcuts: Option<Vec<Bound>>,
}

type Bound = (String, HashMap<String, OwnedVariant>);

struct Worker {
    bus: Option<String>,
    shortcuts: Vec<(BindingAction, Option<String>)>,
    bound: Arc<AtomicBool>,
    events: mpsc::Sender<ListenerEvent>,
}

impl Worker {
    async fn connect(&self) -> zbus::Result<Connection> {
        match &self.bus {
            Some(address) => {
                zbus::connection::Builder::address(address.as_str())
                    .build()
                    .await
            }
            None => Connection::session().await,
        }
    }

    /// The portal's version. It uses its own connection, because the portal
    /// only accepts an app id before a connection's first portal call.
    async fn probe(&self) -> zbus::Result<u32> {
        let reply = self
            .connect()
            .await?
            .call_method(
                Some(SERVICE),
                PATH,
                Some("org.freedesktop.DBus.Properties"),
                "Get",
                &(SHORTCUTS, "version"),
            )
            .await?;
        let version: OwnedVariant = reply.body().deserialize()?;
        Ok(u32::try_from(version)?)
    }

    fn report(&self, state: DesktopShortcut) {
        let bound = matches!(state, DesktopShortcut::Bound { .. });
        self.bound.store(bound, Ordering::SeqCst);
        let _ = self.events.send(ListenerEvent::Desktop(state));
    }

    fn key(&self, action: BindingAction, pressed: bool) {
        let _ = self.events.send(ListenerEvent::Key(GlobalHotkeyEvent {
            action,
            pressed,
            at: Instant::now(),
        }));
    }

    async fn run(&self, ask: bool, commands: &mut UnboundedReceiver<()>) {
        let mut retry = RETRY_MIN;
        let mut end = if ask {
            self.session(commands).await
        } else {
            End::Stopped(DesktopShortcut::Declined)
        };
        loop {
            match end {
                End::Quit => return,
                End::Stopped(state) => {
                    // Clicks made while the dialog was open are answered by it.
                    // Later ones, made after the report, must not be lost.
                    while commands.try_recv().is_ok() {}
                    self.report(state);
                    if commands.recv().await.is_none() {
                        return;
                    }
                }
                End::Unreachable(reason) => {
                    if self.bound.load(Ordering::SeqCst) {
                        retry = RETRY_MIN;
                    }
                    self.report(DesktopShortcut::Failed { reason });
                    tokio::select! {
                        () = tokio::time::sleep(retry) => {}
                        command = commands.recv() => if command.is_none() { return },
                    }
                    retry = (retry * 2).min(RETRY_MAX);
                }
            }
            end = self.session(commands).await;
        }
    }

    /// Binds and serves one portal session until it ends. Keys still down at
    /// that point are released, so a take can never stay stuck.
    async fn session(&self, commands: &mut UnboundedReceiver<()>) -> End {
        let mut held = Vec::new();
        let end = match self.serve(commands, &mut held).await {
            Ok(never) => match never {},
            Err(end) => end,
        };
        for action in held {
            self.key(action, false);
        }
        end
    }

    async fn serve(
        &self,
        commands: &mut UnboundedReceiver<()>,
        held: &mut Vec<BindingAction>,
    ) -> Result<std::convert::Infallible, End> {
        self.report(DesktopShortcut::Waiting);
        let bus = self.connect().await?;
        // One ordered stream for request responses, keys and session changes,
        // in place before the first call so that no response can be missed.
        let rule = MatchRule::builder()
            .msg_type(zbus::message::Type::Signal)
            .sender(SERVICE)
            .path_namespace(PATH)
            .build()?;
        let signals = MessageStream::for_match_rule(rule, &bus, None).await?;
        let owner = MatchRule::builder()
            .msg_type(zbus::message::Type::Signal)
            .sender("org.freedesktop.DBus")
            .interface("org.freedesktop.DBus")
            .member("NameOwnerChanged")
            .arg(0, SERVICE)
            .build()?;
        let owner = MessageStream::for_match_rule(owner, &bus, None).await?;
        let mut portal = Session {
            commands,
            signals,
            owner,
            bus,
        };

        let register = portal
            .bus
            .call_method(
                Some(SERVICE),
                PATH,
                Some("org.freedesktop.host.portal.Registry"),
                "Register",
                &(APP_ID, HashMap::<&str, Variant>::new()),
            )
            .await;
        if let Err(err) = register {
            // Portals before 1.20 identify the app themselves.
            log::debug!("portal registration: {err}");
        }

        let options = HashMap::from([
            ("handle_token", Variant::from("starling_create")),
            ("session_handle_token", Variant::from("starling")),
        ]);
        let created = portal
            .request("CreateSession", "starling_create", &(options,))
            .await?;
        let session = created
            .session_handle
            .ok_or_else(|| End::Unreachable("the portal returned no session".to_string()))?;
        let handle = ObjectPath::try_from(session.as_str()).map_err(zbus::Error::from)?;

        let wanted: Vec<(&str, HashMap<&str, Variant>)> = self
            .shortcuts
            .iter()
            .map(|(action, trigger)| {
                let mut about = HashMap::from([("description", action.description().into())]);
                if let Some(trigger) = trigger {
                    about.insert("preferred_trigger", trigger.as_str().into());
                }
                (action.portal_id(), about)
            })
            .collect();
        let options = HashMap::from([("handle_token", Variant::from("starling_bind"))]);
        let bound = portal
            .request("BindShortcuts", "starling_bind", &(&handle, wanted, "", options))
            .await?;
        let trigger = trigger(&bound.shortcuts.unwrap_or_default())
            .ok_or(End::Stopped(DesktopShortcut::Declined))?;
        self.report(DesktopShortcut::Bound { trigger });

        loop {
            let signal = match portal.next().await? {
                Step::Configure => {
                    let options = HashMap::<&str, Variant>::new();
                    portal
                        .bus
                        .call_method(
                            Some(SERVICE),
                            PATH,
                            Some(SHORTCUTS),
                            "ConfigureShortcuts",
                            &(&handle, "", options),
                        )
                        .await?;
                    continue;
                }
                Step::Signal(signal) => signal,
            };
            let header = signal.header();
            let (Some(interface), Some(member)) = (header.interface(), header.member()) else {
                continue;
            };
            match (interface.as_str(), member.as_str()) {
                (SESSION, "Closed") if header.path() == Some(&handle) => {
                    return Err(End::Stopped(DesktopShortcut::Failed {
                        reason: "your desktop ended the shortcut session".to_string(),
                    }));
                }
                (SHORTCUTS, edge @ ("Activated" | "Deactivated")) => {
                    let body = signal.body();
                    let Ok((from, id, _, _)) =
                        body.deserialize::<(ObjectPath, String, u64, HashMap<String, OwnedVariant>)>()
                    else {
                        continue;
                    };
                    let action = self.shortcuts.iter().find(|(a, _)| a.portal_id() == id);
                    let Some(&(action, _)) = action.filter(|_| from == handle) else {
                        continue;
                    };
                    let down = held.contains(&action);
                    let pressed = edge == "Activated";
                    if down == pressed {
                        continue; // Key repeat, or a release without its press.
                    }
                    if pressed {
                        held.push(action);
                    } else {
                        held.retain(|a| *a != action);
                    }
                    self.key(action, pressed);
                }
                (SHORTCUTS, "ShortcutsChanged") => {
                    let body = signal.body();
                    if let Ok((from, changed)) = body.deserialize::<(ObjectPath, Vec<Bound>)>() {
                        if from == handle {
                            if let Some(trigger) = self::trigger(&changed) {
                                self.report(DesktopShortcut::Bound { trigger });
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
}

/// How the desktop describes the dictation key in `shortcuts`. `None` when it
/// is not listed; empty when the desktop does not say.
fn trigger(shortcuts: &[Bound]) -> Option<String> {
    let (_, about) = shortcuts
        .iter()
        .find(|(id, _)| id == BindingAction::Dictate.portal_id())?;
    let text = about
        .get("trigger_description")
        .and_then(|v| v.downcast_ref::<&str>().ok());
    Some(text.unwrap_or_default().trim().to_string())
}

struct Session<'a> {
    commands: &'a mut UnboundedReceiver<()>,
    signals: MessageStream,
    owner: MessageStream,
    bus: Connection,
}

impl Session<'_> {
    async fn next(&mut self) -> Result<Step, End> {
        tokio::select! {
            biased;
            signal = self.signals.next() => match signal {
                Some(signal) => Ok(Step::Signal(signal?)),
                None => Err(End::Unreachable("the session bus closed".to_string())),
            },
            changed = self.owner.next() => {
                // Every session dies with the portal process that held it.
                drop(changed);
                Err(End::Unreachable("the desktop portal restarted".to_string()))
            }
            command = self.commands.recv() => command.map(|()| Step::Configure).ok_or(End::Quit),
        }
    }

    /// Calls a portal method that answers through a `Request` object, which
    /// can take as long as the user leaves a dialog open.
    async fn request<B>(&mut self, method: &str, token: &str, body: &B) -> Result<Results, End>
    where
        B: Serialize + zbus::zvariant::DynamicType,
    {
        self.bus
            .call_method(Some(SERVICE), PATH, Some(SHORTCUTS), method, body)
            .await?;
        let sender = self.bus.unique_name().map(|n| n.as_str()).unwrap_or_default();
        let sender = sender.trim_start_matches(':').replace('.', "_");
        let path = format!("{PATH}/request/{sender}/{token}");
        loop {
            let Step::Signal(signal) = self.next().await? else {
                continue;
            };
            let header = signal.header();
            if header.path().is_none_or(|p| p.as_str() != path)
                || header.interface().is_none_or(|i| i.as_str() != REQUEST)
            {
                continue;
            }
            let (code, results): (u32, Results) = signal.body().deserialize()?;
            return match code {
                0 => Ok(results),
                1 => Err(End::Stopped(DesktopShortcut::Declined)),
                _ => Err(End::Stopped(DesktopShortcut::Failed {
                    reason: "your desktop could not set up the shortcut".to_string(),
                })),
            };
        }
    }
}

/// Portals look the app id up among installed desktop entries. Packages do not
/// install one, so add a hidden entry unless there already is one.
fn ensure_desktop_entry(dir: &Path) -> std::io::Result<()> {
    let file = format!("{APP_ID}.desktop");
    let system = std::env::var("XDG_DATA_DIRS")
        .ok()
        .filter(|dirs| !dirs.is_empty())
        .unwrap_or_else(|| "/usr/local/share:/usr/share".to_string());
    let installed = system
        .split(':')
        .filter(|d| !d.is_empty())
        .any(|d| Path::new(d).join("applications").join(&file).is_file());
    if installed || dir.join(&file).is_file() {
        return Ok(());
    }
    let exe = std::env::current_exe()?;
    xdg_entry::write(dir, &[&exe.to_string_lossy()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shortcut::Shortcut;
    use crate::test_bus::TestBus;
    use std::sync::Mutex;
    use zbus::message::Header;
    use zbus::OwnedObjectPath;

    struct Bus {
        bus: TestBus,
        entries: tempfile::TempDir,
    }

    impl Bus {
        fn start() -> Self {
            Self {
                bus: TestBus::start(),
                entries: tempfile::tempdir().unwrap(),
            }
        }

        fn listen(&self, ask: bool) -> (Option<Portal>, mpsc::Receiver<ListenerEvent>) {
            let shortcut = Shortcut::parse("Ctrl+Shift+Space").unwrap();
            let set = BindingSet::new()
                .with_binding(BindingAction::Dictate, shortcut)
                .unwrap();
            let (tx, rx) = mpsc::channel();
            let entries = Some(self.entries.path().to_path_buf());
            (
                Portal::start_on(Some(self.bus.address.clone()), entries, &set, ask, tx),
                rx,
            )
        }
    }

    /// The user's answers and what the portal was asked.
    #[derive(Default)]
    struct Desk {
        response: u32,
        log: Vec<String>,
        client: String,
    }

    #[derive(Clone, Default)]
    struct Registry(Arc<Mutex<Desk>>);

    #[zbus::interface(name = "org.freedesktop.host.portal.Registry")]
    impl Registry {
        fn register(&self, app_id: String, _options: HashMap<String, OwnedVariant>) {
            self.0.lock().unwrap().log.push(format!("register {app_id}"));
        }
    }

    struct Shortcuts {
        desk: Arc<Mutex<Desk>>,
        version: u32,
    }

    async fn respond(
        bus: &Connection,
        header: &Header<'_>,
        options: &HashMap<String, OwnedVariant>,
        code: u32,
        results: HashMap<&str, Variant<'_>>,
    ) -> OwnedObjectPath {
        let sender = header.sender().unwrap();
        let token: &str = options["handle_token"].downcast_ref().unwrap();
        let path = format!(
            "{PATH}/request/{}/{token}",
            sender.as_str().trim_start_matches(':').replace('.', "_")
        );
        // Before the method returns, as the specification allows.
        bus.emit_signal(Some(sender), path.as_str(), REQUEST, "Response", &(code, results))
            .await
            .unwrap();
        OwnedObjectPath::try_from(path).unwrap()
    }

    const HANDLE: &str = "/org/freedesktop/portal/desktop/session/1_0/starling";

    #[zbus::interface(name = "org.freedesktop.portal.GlobalShortcuts")]
    impl Shortcuts {
        #[zbus(property, name = "version")]
        fn version(&self) -> u32 {
            self.version
        }

        async fn create_session(
            &self,
            options: HashMap<String, OwnedVariant>,
            #[zbus(header)] header: Header<'_>,
            #[zbus(connection)] bus: &Connection,
        ) -> OwnedObjectPath {
            self.desk.lock().unwrap().client = header.sender().unwrap().to_string();
            let results = HashMap::from([
                ("session_handle", Variant::from(HANDLE)),
                ("unknown_key", Variant::from(7u32)),
            ]);
            respond(bus, &header, &options, 0, results).await
        }

        async fn bind_shortcuts(
            &self,
            _session: OwnedObjectPath,
            shortcuts: Vec<Bound>,
            _parent: String,
            options: HashMap<String, OwnedVariant>,
            #[zbus(header)] header: Header<'_>,
            #[zbus(connection)] bus: &Connection,
        ) -> OwnedObjectPath {
            let (id, about) = &shortcuts[0];
            let wanted: &str = about["preferred_trigger"].downcast_ref().unwrap();
            let code = {
                let mut desk = self.desk.lock().unwrap();
                desk.log.push(format!("bind {id} {wanted}"));
                desk.response
            };
            let bound = vec![(
                id.as_str(),
                HashMap::from([("trigger_description", Variant::from("Ctrl+Shift+Space"))]),
            )];
            let results = if code == 0 {
                HashMap::from([("shortcuts", Variant::from(bound))])
            } else {
                HashMap::new()
            };
            respond(bus, &header, &options, code, results).await
        }

        fn configure_shortcuts(
            &self,
            _session: OwnedObjectPath,
            _parent: String,
            _options: HashMap<String, OwnedVariant>,
        ) {
            self.desk.lock().unwrap().log.push("configure".to_string());
        }
    }

    struct Mock {
        desk: Arc<Mutex<Desk>>,
        bus: Connection,
        runtime: tokio::runtime::Runtime,
    }

    impl Mock {
        fn start(bus: &Bus, version: u32, response: u32) -> Self {
            let desk = Arc::new(Mutex::new(Desk {
                response,
                ..Default::default()
            }));
            let shortcuts = Shortcuts {
                desk: desk.clone(),
                version,
            };
            let runtime = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(1)
                .enable_all()
                .build()
                .unwrap();
            let bus = runtime
                .block_on(async {
                    zbus::connection::Builder::address(bus.bus.address.as_str())
                        .serve_at(PATH, Registry(desk.clone()))
                        .serve_at(PATH, shortcuts)
                        .name(SERVICE)
                        .build()
                        .await
                })
                .unwrap();
            Self { desk, bus, runtime }
        }

        fn emit<B: Serialize + zbus::zvariant::DynamicType>(
            &self,
            path: &str,
            interface: &str,
            member: &str,
            body: &B,
        ) {
            let client = self.desk.lock().unwrap().client.clone();
            self.runtime
                .block_on(self.bus.emit_signal(
                    Some(client.as_str()),
                    path,
                    interface,
                    member,
                    body,
                ))
                .unwrap();
        }

        fn key(&self, member: &str) {
            let handle = ObjectPath::try_from(HANDLE).unwrap();
            let options = HashMap::<&str, Variant>::new();
            self.emit(PATH, SHORTCUTS, member, &(handle, "record", 1u64, options));
        }

        fn log(&self) -> Vec<String> {
            self.desk.lock().unwrap().log.clone()
        }
    }

    fn state(events: &mpsc::Receiver<ListenerEvent>) -> DesktopShortcut {
        match events.recv_timeout(Duration::from_secs(10)).unwrap() {
            ListenerEvent::Desktop(state) => state,
            ListenerEvent::Key(key) => panic!("unexpected {key:?}"),
        }
    }

    fn pressed(events: &mpsc::Receiver<ListenerEvent>) -> bool {
        match events.recv_timeout(Duration::from_secs(10)).unwrap() {
            ListenerEvent::Key(key) => {
                assert_eq!(key.action, BindingAction::Dictate);
                key.pressed
            }
            ListenerEvent::Desktop(state) => panic!("unexpected {state:?}"),
        }
    }

    fn bound(trigger: &str) -> DesktopShortcut {
        DesktopShortcut::Bound {
            trigger: trigger.to_string(),
        }
    }

    #[test]
    fn binds_delivers_edges_and_follows_changes_made_in_the_desktop() {
        let bus = Bus::start();
        let mock = Mock::start(&bus, 2, 0);
        let (portal, events) = bus.listen(true);
        let portal = portal.unwrap();
        assert_eq!(state(&events), DesktopShortcut::Waiting);
        assert_eq!(state(&events), bound("Ctrl+Shift+Space"));
        assert_eq!(
            mock.log(),
            ["register dev.starling.Starling", "bind record CTRL+SHIFT+space"]
        );
        assert!(bus.entries.path().join("dev.starling.Starling.desktop").is_file());

        mock.key("Deactivated"); // Without a press: dropped.
        mock.key("Activated");
        mock.key("Activated"); // Key repeat: dropped.
        mock.key("Deactivated");
        assert!(pressed(&events));
        assert!(!pressed(&events));

        portal.configure().unwrap();
        let handle = ObjectPath::try_from(HANDLE).unwrap();
        let about = HashMap::from([("trigger_description", Variant::from("Meta+D"))]);
        mock.emit(
            PATH,
            SHORTCUTS,
            "ShortcutsChanged",
            &(handle, vec![("record", about)]),
        );
        assert_eq!(state(&events), bound("Meta+D"));

        // A session that ends mid-hold must not leave a take running.
        mock.key("Activated");
        assert!(pressed(&events));
        let details = HashMap::<&str, Variant>::new();
        mock.emit(HANDLE, SESSION, "Closed", &(details,));
        assert!(!pressed(&events));
        assert!(matches!(state(&events), DesktopShortcut::Failed { .. }));
        assert!(mock.log().contains(&"configure".to_string()));
    }

    #[test]
    fn a_declined_shortcut_is_only_asked_for_again_on_request() {
        let bus = Bus::start();
        let mock = Mock::start(&bus, 1, 1);
        let (portal, events) = bus.listen(true);
        assert_eq!(state(&events), DesktopShortcut::Waiting);
        assert_eq!(state(&events), DesktopShortcut::Declined);
        drop(portal);

        mock.desk.lock().unwrap().log.clear();
        let (portal, events) = bus.listen(false);
        let portal = portal.unwrap();
        assert_eq!(state(&events), DesktopShortcut::Declined);
        assert!(mock.log().is_empty());

        mock.desk.lock().unwrap().response = 0;
        portal.configure().unwrap();
        assert_eq!(state(&events), DesktopShortcut::Waiting);
        assert_eq!(state(&events), bound("Ctrl+Shift+Space"));
        // Version 1 has no dialog for a shortcut that is already bound.
        assert!(portal.configure().is_err());
    }

    #[test]
    fn a_restarted_portal_is_bound_again() {
        let bus = Bus::start();
        assert!(bus.listen(true).0.is_none(), "no portal: use an X11 grab");
        let mock = Mock::start(&bus, 2, 0);
        let (_portal, events) = bus.listen(true);
        assert_eq!(state(&events), DesktopShortcut::Waiting);
        assert_eq!(state(&events), bound("Ctrl+Shift+Space"));
        mock.key("Activated");
        assert!(pressed(&events));
        mock.runtime.block_on(mock.bus.clone().close()).unwrap();
        assert!(!pressed(&events));
        assert!(matches!(state(&events), DesktopShortcut::Failed { .. }));
        let _mock = Mock::start(&bus, 2, 0);
        loop {
            match state(&events) {
                DesktopShortcut::Bound { .. } => break,
                DesktopShortcut::Declined => panic!("nobody declined"),
                _ => {}
            }
        }
    }
}
