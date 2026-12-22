//! `org.kde.StatusNotifierItem` with a `com.canonical.dbusmenu` menu.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, mpsc};

use futures_util::StreamExt;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use zbus::object_server::SignalEmitter;
use zbus::{Connection, MatchRule, MessageStream, ObjectPath, OwnedVariant, Variant};

use super::{TrayAction, icon, label, tooltip};

const ITEM: &str = "/StatusNotifierItem";
const MENU_PATH: &str = "/MenuBar";
const WATCHER: &str = "org.kde.StatusNotifierWatcher";

pub(super) struct Tray {
    recording: UnboundedSender<bool>,
}

impl Tray {
    pub(super) fn start(menu: Vec<TrayAction>, actions: mpsc::Sender<TrayAction>) -> Option<Self> {
        Self::start_on(None, menu, actions)
    }

    /// `bus` is the D-Bus address, or `None` for the session bus.
    fn start_on(
        bus: Option<String>,
        menu: Vec<TrayAction>,
        actions: mpsc::Sender<TrayAction>,
    ) -> Option<Self> {
        let (recording, changes) = unbounded_channel();
        std::thread::Builder::new()
            .name("starling-tray".into())
            .spawn(move || {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build();
                let Ok(runtime) = runtime else { return };
                if let Err(err) = runtime.block_on(run(bus, menu, actions, changes)) {
                    log::info!("no tray icon: {err}");
                }
            })
            .ok()?;
        Some(Self { recording })
    }

    pub(super) fn set_recording(&self, recording: bool) {
        let _ = self.recording.send(recording);
    }
}

async fn run(
    bus: Option<String>,
    menu: Vec<TrayAction>,
    actions: mpsc::Sender<TrayAction>,
    mut changes: UnboundedReceiver<bool>,
) -> zbus::Result<()> {
    let recording = Arc::new(AtomicBool::new(false));
    let item = Item {
        recording: recording.clone(),
        actions: actions.clone(),
    };
    let menu = Menu {
        entries: menu,
        recording: recording.clone(),
        revision: AtomicU32::new(1),
        actions,
    };
    let builder = match bus {
        Some(address) => zbus::connection::Builder::address(address.as_str()),
        None => zbus::connection::Builder::session(),
    };
    let bus = builder
        .serve_at(ITEM, item)
        .serve_at(MENU_PATH, menu)
        .build()
        .await?;

    // The panel can start after Starling and restart at any time.
    let owner = MatchRule::builder()
        .msg_type(zbus::message::Type::Signal)
        .sender("org.freedesktop.DBus")
        .interface("org.freedesktop.DBus")
        .member("NameOwnerChanged")
        .arg(0, WATCHER)
        .build()?;
    let mut owner = MessageStream::for_match_rule(owner, &bus, None).await?;
    register(&bus).await;
    loop {
        tokio::select! {
            change = owner.next() => match change {
                Some(_) => register(&bus).await,
                None => return Ok(()),
            },
            change = changes.recv() => {
                let Some(now) = change else { return Ok(()) };
                recording.store(now, Ordering::SeqCst);
                let server = bus.object_server();
                let item = server.interface::<_, Item>(ITEM).await?;
                Item::new_icon(item.signal_emitter()).await?;
                Item::new_tool_tip(item.signal_emitter()).await?;
                let menu = server.interface::<_, Menu>(MENU_PATH).await?;
                let revision = menu.get().await.revision.fetch_add(1, Ordering::SeqCst) + 1;
                Menu::layout_updated(menu.signal_emitter(), revision, 0).await?;
            }
        }
    }
}

async fn register(bus: &Connection) {
    let name = bus.unique_name().map(|n| n.as_str()).unwrap_or_default();
    let reply = bus
        .call_method(
            Some(WATCHER),
            "/StatusNotifierWatcher",
            Some(WATCHER),
            "RegisterStatusNotifierItem",
            &name,
        )
        .await;
    if let Err(err) = reply {
        log::debug!("no tray to register with: {err}");
    }
}

type Pixmap = (i32, i32, Vec<u8>);

struct Item {
    recording: Arc<AtomicBool>,
    actions: mpsc::Sender<TrayAction>,
}

impl Item {
    fn recording(&self) -> bool {
        self.recording.load(Ordering::SeqCst)
    }
}

#[zbus::interface(name = "org.kde.StatusNotifierItem")]
impl Item {
    fn activate(&self, _x: i32, _y: i32) {
        let _ = self.actions.send(TrayAction::Open);
    }

    fn secondary_activate(&self, _x: i32, _y: i32) {
        let _ = self.actions.send(TrayAction::ToggleDictation);
    }

    fn context_menu(&self, _x: i32, _y: i32) {}

    fn scroll(&self, _delta: i32, _orientation: &str) {}

    #[zbus(property)]
    fn category(&self) -> &str {
        "ApplicationStatus"
    }

    #[zbus(property)]
    fn id(&self) -> &str {
        "starling"
    }

    #[zbus(property)]
    fn title(&self) -> &str {
        "Starling"
    }

    #[zbus(property)]
    fn status(&self) -> &str {
        "Active"
    }

    #[zbus(property)]
    fn window_id(&self) -> i32 {
        0
    }

    #[zbus(property)]
    fn icon_name(&self) -> &str {
        ""
    }

    #[zbus(property)]
    fn icon_pixmap(&self) -> Vec<Pixmap> {
        let mut argb = icon(self.recording());
        for pixel in argb.chunks_exact_mut(4) {
            pixel.rotate_right(1);
        }
        vec![(64, 64, argb)]
    }

    #[zbus(property)]
    fn tool_tip(&self) -> (String, Vec<Pixmap>, String, String) {
        let text = tooltip(self.recording()).to_string();
        (String::new(), Vec::new(), text, String::new())
    }

    #[zbus(property)]
    fn item_is_menu(&self) -> bool {
        false
    }

    #[zbus(property)]
    fn menu(&self) -> ObjectPath<'static> {
        ObjectPath::from_static_str_unchecked(MENU_PATH)
    }

    #[zbus(signal)]
    async fn new_icon(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;

    #[zbus(signal)]
    async fn new_tool_tip(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;
}

type Properties = HashMap<String, OwnedVariant>;
type Layout = (i32, Properties, Vec<OwnedVariant>);

struct Menu {
    entries: Vec<TrayAction>,
    recording: Arc<AtomicBool>,
    revision: AtomicU32,
    actions: mpsc::Sender<TrayAction>,
}

fn owned<'a>(value: impl Into<Variant<'a>>) -> OwnedVariant {
    value
        .into()
        .try_to_owned()
        .expect("holds no file descriptor")
}

impl Menu {
    /// Entries are numbered from 1; 0 is the menu itself.
    fn entry(&self, id: i32) -> Option<TrayAction> {
        self.entries.get(usize::try_from(id - 1).ok()?).copied()
    }

    fn properties(&self, id: i32) -> Properties {
        match self.entry(id) {
            Some(action) => {
                let recording = self.recording.load(Ordering::SeqCst);
                HashMap::from([("label".to_string(), owned(label(action, recording)))])
            }
            None => HashMap::from([("children-display".to_string(), owned("submenu"))]),
        }
    }

    fn click(&self, id: i32, event: &str) {
        if let (Some(action), "clicked") = (self.entry(id), event) {
            let _ = self.actions.send(action);
        }
    }
}

#[zbus::interface(name = "com.canonical.dbusmenu")]
impl Menu {
    fn get_layout(&self, parent: i32, depth: i32, _names: Vec<String>) -> (u32, Layout) {
        let children = if parent == 0 && depth != 0 {
            (1..=self.entries.len() as i32)
                .map(|id| owned((id, self.properties(id), Vec::<OwnedVariant>::new())))
                .collect()
        } else {
            Vec::new()
        };
        let revision = self.revision.load(Ordering::SeqCst);
        (revision, (parent, self.properties(parent), children))
    }

    fn get_group_properties(&self, ids: Vec<i32>, _names: Vec<String>) -> Vec<(i32, Properties)> {
        let ids = if ids.is_empty() {
            (0..=self.entries.len() as i32).collect()
        } else {
            ids
        };
        ids.into_iter()
            .map(|id| (id, self.properties(id)))
            .collect()
    }

    fn get_property(&self, id: i32, name: &str) -> zbus::fdo::Result<OwnedVariant> {
        self.properties(id)
            .remove(name)
            .ok_or_else(|| zbus::fdo::Error::InvalidArgs(format!("no property {name}")))
    }

    fn event(&self, id: i32, event: &str, _data: OwnedVariant, _timestamp: u32) {
        self.click(id, event);
    }

    fn event_group(&self, events: Vec<(i32, String, OwnedVariant, u32)>) -> Vec<i32> {
        for (id, event, _, _) in events {
            self.click(id, &event);
        }
        Vec::new()
    }

    fn about_to_show(&self, _id: i32) -> bool {
        false
    }

    fn about_to_show_group(&self, _ids: Vec<i32>) -> (Vec<i32>, Vec<i32>) {
        (Vec::new(), Vec::new())
    }

    #[zbus(property)]
    fn version(&self) -> u32 {
        3
    }

    #[zbus(property)]
    fn text_direction(&self) -> &str {
        "ltr"
    }

    #[zbus(property)]
    fn status(&self) -> &str {
        "normal"
    }

    #[zbus(property)]
    fn icon_theme_path(&self) -> Vec<String> {
        Vec::new()
    }

    #[zbus(signal)]
    async fn layout_updated(
        emitter: &SignalEmitter<'_>,
        revision: u32,
        parent: i32,
    ) -> zbus::Result<()>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_bus::TestBus;
    use std::time::{Duration, Instant};

    /// Stands in for the panel; remembers who registered.
    struct Watcher(mpsc::Sender<String>);

    #[zbus::interface(name = "org.kde.StatusNotifierWatcher")]
    impl Watcher {
        fn register_status_notifier_item(&self, service: String) {
            let _ = self.0.send(service);
        }
    }

    fn block_on<T>(future: impl std::future::Future<Output = T>) -> T {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .unwrap();
        let value = runtime.block_on(future);
        runtime.shutdown_background();
        value
    }

    #[test]
    fn a_panel_started_later_shows_the_menu_and_reports_clicks() {
        let bus = TestBus::start();
        let (tx, actions) = mpsc::channel();
        let menu = vec![TrayAction::ToggleDictation, TrayAction::Quit];
        let tray = Tray::start_on(Some(bus.address.clone()), menu, tx).unwrap();
        block_on(async {
            let (registered, items) = mpsc::channel();
            let panel = zbus::connection::Builder::address(bus.address.as_str())
                .serve_at("/StatusNotifierWatcher", Watcher(registered))
                .build()
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(100)).await;
            panel.request_name(WATCHER).await.unwrap();
            let item = tokio::task::spawn_blocking(move || {
                items.recv_timeout(Duration::from_secs(5)).unwrap()
            })
            .await
            .unwrap();

            let labels = || async {
                let reply = panel
                    .call_method(
                        Some(item.as_str()),
                        MENU_PATH,
                        Some("com.canonical.dbusmenu"),
                        "GetGroupProperties",
                        &(Vec::<i32>::new(), Vec::<String>::new()),
                    )
                    .await
                    .unwrap();
                let rows: Vec<(i32, Properties)> = reply.body().deserialize().unwrap();
                rows.into_iter()
                    .filter_map(|(id, mut p)| {
                        Some((id, String::try_from(p.remove("label")?).ok()?))
                    })
                    .collect::<Vec<_>>()
            };
            let expect = |toggle: &str| vec![(1, toggle.into()), (2, "Quit Starling".into())];
            assert_eq!(labels().await, expect("Start dictation"));

            tray.set_recording(true);
            let deadline = Instant::now() + Duration::from_secs(5);
            while labels().await != expect("Stop dictation") {
                assert!(Instant::now() < deadline, "the menu never changed");
                tokio::time::sleep(Duration::from_millis(20)).await;
            }

            panel
                .call_method(
                    Some(item.as_str()),
                    MENU_PATH,
                    Some("com.canonical.dbusmenu"),
                    "Event",
                    &(2, "clicked", Variant::from(0), 0u32),
                )
                .await
                .unwrap();
        });
        assert_eq!(
            actions.recv_timeout(Duration::from_secs(5)),
            Ok(TrayAction::Quit)
        );
    }
}
