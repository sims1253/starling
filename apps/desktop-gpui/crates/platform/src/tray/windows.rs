//! `Shell_NotifyIconW` with a popup menu, on a thread that owns a hidden window.

use std::cell::RefCell;
use std::mem::{size_of, zeroed};
use std::ptr::{null, null_mut};
use std::sync::mpsc;
use std::thread::JoinHandle;

use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::{BI_RGB, BITMAPINFOHEADER};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::Shell::{
    NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY, NOTIFYICONDATAW,
    Shell_NotifyIconW,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreateIconFromResourceEx, CreatePopupMenu, CreateWindowExW, DefWindowProcW,
    DestroyIcon, DestroyMenu, DestroyWindow, DispatchMessageW, GetCursorPos, GetMessageW, HICON,
    LR_DEFAULTCOLOR, MF_STRING, MSG, PostMessageW, PostQuitMessage, RegisterClassW,
    RegisterWindowMessageW, SetForegroundWindow, TPM_NONOTIFY, TPM_RETURNCMD, TrackPopupMenu,
    WM_APP, WM_CLOSE, WM_DESTROY, WM_LBUTTONUP, WM_RBUTTONUP, WNDCLASSW, WS_OVERLAPPED,
};

use super::{TrayAction, icon, label, tooltip};

const WM_TRAY: u32 = WM_APP + 1;
const WM_RECORDING: u32 = WM_APP + 2;
const SIZE: usize = 64;

pub(super) struct Tray {
    /// `HWND` as an integer, because handles are not `Send`.
    window: usize,
    thread: Option<JoinHandle<()>>,
}

struct State {
    menu: Vec<TrayAction>,
    actions: mpsc::Sender<TrayAction>,
    recording: bool,
    icon: HICON,
    /// Broadcast by a restarted Explorer, which has forgotten every icon.
    taskbar_created: u32,
}

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
}

impl Tray {
    pub(super) fn start(menu: Vec<TrayAction>, actions: mpsc::Sender<TrayAction>) -> Option<Self> {
        let (created, window) = mpsc::sync_channel(1);
        let thread = std::thread::Builder::new()
            .name("starling-tray".into())
            .spawn(move || unsafe { run(menu, actions, &created) })
            .ok()?;
        let window = window.recv().ok().filter(|window| *window != 0)?;
        Some(Self {
            window,
            thread: Some(thread),
        })
    }

    pub(super) fn set_recording(&self, recording: bool) {
        unsafe { PostMessageW(self.window as HWND, WM_RECORDING, recording as WPARAM, 0) };
    }
}

impl Drop for Tray {
    fn drop(&mut self) {
        unsafe { PostMessageW(self.window as HWND, WM_CLOSE, 0, 0) };
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

unsafe fn run(
    menu: Vec<TrayAction>,
    actions: mpsc::Sender<TrayAction>,
    created: &mpsc::SyncSender<usize>,
) {
    let class = wide("StarlingTray");
    let instance = GetModuleHandleW(null());
    let mut window_class: WNDCLASSW = zeroed();
    window_class.lpfnWndProc = Some(window_proc);
    window_class.hInstance = instance;
    window_class.lpszClassName = class.as_ptr();
    RegisterClassW(&window_class);
    STATE.set(Some(State {
        menu,
        actions,
        recording: false,
        icon: load_icon(false),
        taskbar_created: RegisterWindowMessageW(wide("TaskbarCreated").as_ptr()),
    }));
    // A message-only window would miss the TaskbarCreated broadcast.
    let window = CreateWindowExW(
        0,
        class.as_ptr(),
        class.as_ptr(),
        WS_OVERLAPPED,
        0,
        0,
        0,
        0,
        null_mut(),
        null_mut(),
        instance,
        null(),
    );
    let _ = created.send(window as usize);
    if window.is_null() {
        return;
    }
    notify(window, NIM_ADD);
    let mut message: MSG = zeroed();
    while GetMessageW(&mut message, null_mut(), 0, 0) > 0 {
        DispatchMessageW(&message);
    }
    if let Some(state) = STATE.take() {
        DestroyIcon(state.icon);
    }
}

unsafe extern "system" fn window_proc(
    window: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match message {
        WM_TRAY => match lparam as u32 {
            WM_LBUTTONUP => send(TrayAction::Open),
            WM_RBUTTONUP => popup(window),
            _ => {}
        },
        WM_RECORDING => {
            let recording = wparam != 0;
            let old = STATE.with_borrow_mut(|state| {
                let state = state.as_mut()?;
                state.recording = recording;
                Some(std::mem::replace(&mut state.icon, load_icon(recording)))
            });
            notify(window, NIM_MODIFY);
            if let Some(old) = old {
                DestroyIcon(old);
            }
        }
        WM_CLOSE => {
            notify(window, NIM_DELETE);
            DestroyWindow(window);
        }
        WM_DESTROY => PostQuitMessage(0),
        _ => {
            let restarted = STATE
                .with_borrow(|state| state.as_ref().is_some_and(|s| s.taskbar_created == message));
            if restarted {
                notify(window, NIM_ADD);
            }
            return DefWindowProcW(window, message, wparam, lparam);
        }
    }
    0
}

fn send(action: TrayAction) {
    STATE.with_borrow(|state| {
        if let Some(state) = state {
            let _ = state.actions.send(action);
        }
    });
}

unsafe fn popup(window: HWND) {
    // The menu runs its own message loop, so the state must not stay borrowed.
    let Some((entries, recording)) =
        STATE.with_borrow(|state| state.as_ref().map(|s| (s.menu.clone(), s.recording)))
    else {
        return;
    };
    let menu = CreatePopupMenu();
    for (i, action) in entries.iter().enumerate() {
        AppendMenuW(
            menu,
            MF_STRING,
            i + 1,
            wide(label(*action, recording)).as_ptr(),
        );
    }
    let mut at: POINT = zeroed();
    GetCursorPos(&mut at);
    // Without this the menu stays open when the user clicks elsewhere.
    SetForegroundWindow(window);
    let picked = TrackPopupMenu(
        menu,
        TPM_RETURNCMD | TPM_NONOTIFY,
        at.x,
        at.y,
        0,
        window,
        null(),
    );
    DestroyMenu(menu);
    if let Some(action) = usize::try_from(picked - 1)
        .ok()
        .and_then(|i| entries.get(i))
    {
        send(*action);
    }
}

unsafe fn notify(window: HWND, operation: u32) {
    let Some((icon, recording)) =
        STATE.with_borrow(|state| state.as_ref().map(|s| (s.icon, s.recording)))
    else {
        return;
    };
    let mut data: NOTIFYICONDATAW = zeroed();
    data.cbSize = size_of::<NOTIFYICONDATAW>() as u32;
    data.hWnd = window;
    data.uID = 1;
    data.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
    data.uCallbackMessage = WM_TRAY;
    data.hIcon = icon;
    for (slot, unit) in data.szTip.iter_mut().zip(wide(tooltip(recording))) {
        *slot = unit;
    }
    Shell_NotifyIconW(operation, &data);
}

/// Builds an icon from the in-memory form of an `.ico` image: a bitmap header,
/// bottom-up BGRA rows, and an empty transparency mask.
unsafe fn load_icon(recording: bool) -> HICON {
    let mut header: BITMAPINFOHEADER = zeroed();
    header.biSize = size_of::<BITMAPINFOHEADER>() as u32;
    header.biWidth = SIZE as i32;
    header.biHeight = 2 * SIZE as i32; // Colour and mask together.
    header.biPlanes = 1;
    header.biBitCount = 32;
    header.biCompression = BI_RGB;
    let header: [u8; size_of::<BITMAPINFOHEADER>()] = std::mem::transmute(header);
    let mut image = header.to_vec();
    for row in icon(recording).chunks_exact(SIZE * 4).rev() {
        for pixel in row.chunks_exact(4) {
            image.extend([pixel[2], pixel[1], pixel[0], pixel[3]]);
        }
    }
    image.resize(image.len() + SIZE * SIZE / 8, 0);
    CreateIconFromResourceEx(
        image.as_ptr(),
        image.len() as u32,
        1,
        0x0003_0000,
        SIZE as i32,
        SIZE as i32,
        LR_DEFAULTCOLOR,
    )
}
