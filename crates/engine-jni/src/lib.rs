//! Pure-Rust Android JNI bridge (`libstarling_jni.so`) backed by `starling-engine`.
//!
//! Zero GGML, zero `cpp/fast`, zero C++.
//! - Every JNI entrypoint catches Rust panics so nothing unwinds across the C boundary.
//! - Handles are monotonic integer IDs mapped to `Arc<EngineHandle>` / `Arc<VadHandle>`,
//!   preventing use-after-free when `cancel(handle)` races with `free(handle)` and
//!   making double-free / invalid-handle calls harmless no-ops.
//! - Cancellation uses cooperative `CancelToken` with both direct `cancel(handle)`
//!   and scoped JVM polling for `transcribeCancellable`.

pub mod session;

use jni::JNIEnv;
use jni::objects::{JClass, JFloatArray, JObject, JString, ReleaseMode};
use jni::sys::{JNI_FALSE, jboolean, jfloat, jint, jlong, jstring};
use session::{ABI_VERSION, CANCELLED_ERROR, EngineHandle, VadHandle};
use starling_engine::{AsrOptions, CancelToken, TranscriptMode};
use std::cell::RefCell;
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(25);

static NEXT_ENGINE_HANDLE: AtomicI64 = AtomicI64::new(1);
static ENGINE_HANDLES: OnceLock<Mutex<HashMap<jlong, Arc<EngineHandle>>>> = OnceLock::new();

static NEXT_VAD_HANDLE: AtomicI64 = AtomicI64::new(1);
static VAD_HANDLES: OnceLock<Mutex<HashMap<jlong, Arc<VadHandle>>>> = OnceLock::new();

fn engine_table() -> &'static Mutex<HashMap<jlong, Arc<EngineHandle>>> {
    ENGINE_HANDLES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn vad_table() -> &'static Mutex<HashMap<jlong, Arc<VadHandle>>> {
    VAD_HANDLES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn insert_engine(handle: EngineHandle) -> jlong {
    let id = NEXT_ENGINE_HANDLE.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut map) = engine_table().lock() {
        map.insert(id, Arc::new(handle));
    }
    id
}

fn get_engine(id: jlong) -> Option<Arc<EngineHandle>> {
    if id <= 0 {
        return None;
    }
    engine_table().lock().ok()?.get(&id).cloned()
}

fn remove_engine(id: jlong) -> Option<Arc<EngineHandle>> {
    if id <= 0 {
        return None;
    }
    engine_table().lock().ok()?.remove(&id)
}

fn insert_vad(handle: VadHandle) -> jlong {
    let id = NEXT_VAD_HANDLE.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut map) = vad_table().lock() {
        map.insert(id, Arc::new(handle));
    }
    id
}

fn get_vad(id: jlong) -> Option<Arc<VadHandle>> {
    if id <= 0 {
        return None;
    }
    vad_table().lock().ok()?.get(&id).cloned()
}

fn remove_vad(id: jlong) -> Option<Arc<VadHandle>> {
    if id <= 0 {
        return None;
    }
    vad_table().lock().ok()?.remove(&id)
}

thread_local! {
    static LAST_THREAD_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
}

fn set_thread_error(msg: impl Into<String>) {
    LAST_THREAD_ERROR.with(|slot| {
        *slot.borrow_mut() = Some(msg.into());
    });
}

fn clear_thread_error() {
    LAST_THREAD_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

fn take_thread_error() -> Option<String> {
    LAST_THREAD_ERROR.with(|slot| slot.borrow_mut().take())
}

fn clear_exception(env: &mut JNIEnv<'_>) {
    if env.exception_check().unwrap_or(false) {
        let _ = env.exception_clear();
    }
}

fn to_jstring(env: &mut JNIEnv<'_>, value: &str) -> Result<jstring, String> {
    match env.new_string(value) {
        Ok(s) => Ok(s.into_raw()),
        Err(e) => {
            clear_exception(env);
            Err(format!("failed to allocate Java string: {e}"))
        }
    }
}

fn read_jstring(env: &mut JNIEnv<'_>, s: &JString<'_>) -> Result<String, String> {
    if s.is_null() {
        return Err("null string argument".to_owned());
    }
    match env.get_string(s) {
        Ok(js) => Ok(js.into()),
        Err(e) => {
            clear_exception(env);
            Err(format!("failed to read Java string: {e}"))
        }
    }
}

fn catch_jni<R, F>(default: R, f: F) -> R
where
    F: FnOnce() -> R,
{
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_owned()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unexpected panic in native engine".to_owned()
            };
            set_thread_error(msg);
            default
        }
    }
}

fn with_float_slice<R, F>(
    env: &mut JNIEnv<'_>,
    samples: &JFloatArray<'_>,
    f: F,
) -> Result<R, String>
where
    F: FnOnce(&[f32]) -> R,
{
    if samples.is_null() {
        return Err("null audio sample array".to_owned());
    }
    let len = match env.get_array_length(samples) {
        Ok(n) if n >= 0 => n as usize,
        Ok(_) => return Err("negative audio sample array length".to_owned()),
        Err(e) => {
            clear_exception(env);
            return Err(format!("failed to read audio sample length: {e}"));
        }
    };
    if len == 0 {
        return Ok(f(&[]));
    }
    // Safety: `ReleaseMode::NoCopyBack` maps to JNI_ABORT so the engine never mutates
    // or copies back the input PCM buffer.
    let elems = match unsafe { env.get_array_elements(samples, ReleaseMode::NoCopyBack) } {
        Ok(e) => e,
        Err(e) => {
            clear_exception(env);
            return Err(format!("failed to read audio samples: {e}"));
        }
    };
    let elem_len = elems.len();
    let ptr = elems.as_ptr();
    let slice = if elem_len == 0 || ptr.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, elem_len) }
    };
    Ok(f(slice))
}

/// Checks `cancel.requested()` on the current thread; returns `None` if the
/// method is missing (clearing the exception to match `starling_jni.cpp`).
fn poll_cancel_on_env(env: &mut JNIEnv<'_>, cancel: &JObject<'_>) -> Option<bool> {
    if cancel.is_null() {
        return None;
    }
    let class = match env.get_object_class(cancel) {
        Ok(c) => c,
        Err(_) => {
            clear_exception(env);
            return None;
        }
    };
    let method_ok = env.get_method_id(&class, "requested", "()Z").is_ok();
    let _ = env.delete_local_ref(class);
    if !method_ok {
        clear_exception(env);
        return None;
    }
    match env.call_method(cancel, "requested", "()Z", &[]) {
        Ok(val) => Some(val.z().unwrap_or(false)),
        Err(_) => {
            clear_exception(env);
            Some(false)
        }
    }
}

struct DoneNotifier {
    pair: Arc<(Mutex<bool>, Condvar)>,
}

impl Drop for DoneNotifier {
    fn drop(&mut self) {
        if let Ok(mut done) = self.pair.0.lock() {
            *done = true;
            self.pair.1.notify_all();
        }
    }
}

enum PreparedCancel {
    None,
    AlreadyCancelled,
    Watch {
        vm: jni::JavaVM,
        global: jni::objects::GlobalRef,
    },
}

fn prepare_cancel(env: &mut JNIEnv<'_>, cancel: Option<&JObject<'_>>) -> PreparedCancel {
    let Some(obj) = cancel else {
        return PreparedCancel::None;
    };
    match poll_cancel_on_env(env, obj) {
        Some(true) => PreparedCancel::AlreadyCancelled,
        None => PreparedCancel::None,
        Some(false) => {
            let vm = match env.get_java_vm() {
                Ok(v) => v,
                Err(_) => {
                    clear_exception(env);
                    return PreparedCancel::None;
                }
            };
            let global = match env.new_global_ref(obj) {
                Ok(g) => g,
                Err(_) => {
                    clear_exception(env);
                    return PreparedCancel::None;
                }
            };
            PreparedCancel::Watch { vm, global }
        }
    }
}

fn run_with_prepared_cancel<R, F>(prepared: PreparedCancel, token: CancelToken, f: F) -> R
where
    F: FnOnce(&CancelToken) -> R,
{
    match prepared {
        PreparedCancel::None => f(&token),
        PreparedCancel::AlreadyCancelled => {
            token.cancel();
            f(&token)
        }
        PreparedCancel::Watch { vm, global } => {
            // Keep `global` on the calling (already-attached) JNI thread so its
            // Drop never triggers an extra AttachCurrentThread/DeleteGlobalRef/Detach
            // cycle on the watcher thread.
            let global_ref = &global;
            let done_pair = Arc::new((Mutex::new(false), Condvar::new()));
            let worker_pair = Arc::clone(&done_pair);
            let worker_token = token.clone();

            std::thread::scope(|scope| {
                scope.spawn(move || {
                    let (lock, cvar) = &*worker_pair;
                    let mut done = lock.lock().unwrap_or_else(|e| e.into_inner());
                    let mut env_guard = None;
                    while !*done && !worker_token.is_cancelled() {
                        let (next_done, _) = cvar
                            .wait_timeout(done, CANCEL_POLL_INTERVAL)
                            .unwrap_or_else(|e| e.into_inner());
                        done = next_done;
                        if *done || worker_token.is_cancelled() {
                            break;
                        }
                        // Release lock while calling back into the JVM.
                        drop(done);
                        if env_guard.is_none() {
                            match vm.attach_current_thread() {
                                Ok(g) => env_guard = Some(g),
                                Err(_) => break,
                            }
                        }
                        if let Some(ref mut jenv) = env_guard {
                            match jenv.call_method(global_ref.as_obj(), "requested", "()Z", &[]) {
                                Ok(v) => {
                                    if v.z().unwrap_or(false) {
                                        worker_token.cancel();
                                        break;
                                    }
                                }
                                Err(_) => {
                                    clear_exception(jenv);
                                }
                            }
                        }
                        done = lock.lock().unwrap_or_else(|e| e.into_inner());
                    }
                    // `env_guard` drops here, automatically detaching the watcher thread.
                });
                let _notifier = DoneNotifier { pair: done_pair };
                f(&token)
            })
        }
    }
}

fn transcribe_impl(
    env: &mut JNIEnv<'_>,
    handle: jlong,
    samples: &JFloatArray<'_>,
    sample_rate: jint,
    options_override: Option<AsrOptions>,
    cancel_obj: Option<&JObject<'_>>,
    json_output: bool,
) -> jstring {
    clear_thread_error();
    let Some(engine) = get_engine(handle) else {
        set_thread_error("invalid engine handle");
        return std::ptr::null_mut();
    };
    let prepared_cancel = prepare_cancel(env, cancel_obj);
    let result = with_float_slice(env, samples, |pcm| {
        let token = CancelToken::new();
        run_with_prepared_cancel(prepared_cancel, token, |tok| {
            engine.transcribe(pcm, sample_rate, options_override, tok.clone())
        })
    });
    match result {
        Ok(Ok(out)) => {
            let text_res = if json_output {
                serde_json::to_string(&out)
                    .map_err(|e| format!("failed to serialize transcript JSON: {e}"))
                    .and_then(|s| to_jstring(env, &s))
            } else {
                to_jstring(env, &out.text)
            };
            match text_res {
                Ok(js) => {
                    engine.clear_last_error();
                    js
                }
                Err(e) => {
                    engine.set_last_error(e);
                    std::ptr::null_mut()
                }
            }
        }
        Ok(Err(err)) => {
            if err == CANCELLED_ERROR {
                engine.set_last_error(CANCELLED_ERROR);
            } else {
                engine.set_last_error(err);
            }
            std::ptr::null_mut()
        }
        Err(err) => {
            engine.set_last_error(err);
            std::ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_starling_mobile_engine_StarlingNative_abiVersion(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
) -> jint {
    ABI_VERSION
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_starling_mobile_engine_StarlingNative_load(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    model_path: JString<'_>,
    kind: jint,
) -> jlong {
    catch_jni(0, || {
        clear_thread_error();
        let path_str = match read_jstring(&mut env, &model_path) {
            Ok(s) => s,
            Err(e) => {
                set_thread_error(e);
                return 0;
            }
        };
        match EngineHandle::load(PathBuf::from(path_str), kind) {
            Ok(handle) => insert_engine(handle),
            Err(err) => {
                set_thread_error(err);
                0
            }
        }
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_starling_mobile_engine_StarlingNative_transcribe(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    samples: JFloatArray<'_>,
    sample_rate: jint,
) -> jstring {
    catch_jni(std::ptr::null_mut(), || {
        transcribe_impl(&mut env, handle, &samples, sample_rate, None, None, false)
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_starling_mobile_engine_StarlingNative_transcribeCancellable(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    samples: JFloatArray<'_>,
    sample_rate: jint,
    cancel: JObject<'_>,
) -> jstring {
    catch_jni(std::ptr::null_mut(), || {
        transcribe_impl(
            &mut env,
            handle,
            &samples,
            sample_rate,
            None,
            Some(&cancel),
            false,
        )
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_dev_starling_mobile_engine_StarlingNative_transcribeWithOptions(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    samples: JFloatArray<'_>,
    sample_rate: jint,
    language: JString<'_>,
    clean_mode: jboolean,
    punctuation: jboolean,
    word_timestamps: jboolean,
    cancel: JObject<'_>,
) -> jstring {
    catch_jni(std::ptr::null_mut(), || {
        clear_thread_error();
        let lang = if language.is_null() {
            None
        } else {
            match read_jstring(&mut env, &language) {
                Ok(s) => {
                    let trimmed = s.trim();
                    (!trimmed.is_empty()).then(|| trimmed.to_owned())
                }
                Err(e) => {
                    if let Some(engine) = get_engine(handle) {
                        engine.set_last_error(e);
                    } else {
                        set_thread_error(e);
                    }
                    return std::ptr::null_mut();
                }
            }
        };
        let opts = AsrOptions {
            language: lang,
            mode: if clean_mode != JNI_FALSE {
                TranscriptMode::Clean
            } else {
                TranscriptMode::Verbatim
            },
            punctuation: punctuation != JNI_FALSE,
            word_timestamps: word_timestamps != JNI_FALSE,
            draft_text: None,
        };
        let cancel_opt = if cancel.is_null() {
            None
        } else {
            Some(&cancel)
        };
        transcribe_impl(
            &mut env,
            handle,
            &samples,
            sample_rate,
            Some(opts),
            cancel_opt,
            true,
        )
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_starling_mobile_engine_StarlingNative_cancel(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) {
    catch_jni((), || {
        if let Some(engine) = get_engine(handle) {
            engine.cancel_active();
        }
    });
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_starling_mobile_engine_StarlingNative_setDecodeOptions(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    language: JString<'_>,
    clean_mode: jboolean,
    punctuation: jboolean,
    word_timestamps: jboolean,
) {
    catch_jni((), || {
        clear_thread_error();
        let Some(engine) = get_engine(handle) else {
            set_thread_error("invalid engine handle");
            return;
        };
        let lang = if language.is_null() {
            None
        } else {
            match read_jstring(&mut env, &language) {
                Ok(s) => Some(s),
                Err(e) => {
                    engine.set_last_error(e);
                    return;
                }
            }
        };
        if let Err(e) = engine.set_decode_options(
            lang,
            clean_mode != JNI_FALSE,
            punctuation != JNI_FALSE,
            word_timestamps != JNI_FALSE,
        ) {
            engine.set_last_error(e);
        }
    });
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_starling_mobile_engine_StarlingNative_describe(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jstring {
    catch_jni(std::ptr::null_mut(), || {
        let Some(engine) = get_engine(handle) else {
            return std::ptr::null_mut();
        };
        to_jstring(&mut env, &engine.describe()).unwrap_or(std::ptr::null_mut())
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_starling_mobile_engine_StarlingNative_telemetryJson(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jstring {
    catch_jni(std::ptr::null_mut(), || {
        let Some(engine) = get_engine(handle) else {
            return std::ptr::null_mut();
        };
        match engine
            .telemetry_json()
            .and_then(|json| to_jstring(&mut env, &json))
        {
            Ok(s) => s,
            Err(e) => {
                engine.set_last_error(e);
                std::ptr::null_mut()
            }
        }
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_starling_mobile_engine_StarlingNative_recommendedMemoryBytes(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    model_bytes: jlong,
    kind: jint,
) -> jlong {
    session::recommended_memory_bytes(model_bytes, kind)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_starling_mobile_engine_StarlingNative_free(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) {
    catch_jni((), || {
        drop(remove_engine(handle));
    });
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_starling_mobile_engine_StarlingNative_lastError(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) -> jstring {
    catch_jni(std::ptr::null_mut(), || {
        let msg = if handle == 0 {
            take_thread_error()
        } else {
            match get_engine(handle) {
                Some(e) => e.last_error(),
                None => take_thread_error().or_else(|| Some("invalid engine handle".to_owned())),
            }
        };
        match msg {
            Some(s) => to_jstring(&mut env, &s).unwrap_or(std::ptr::null_mut()),
            None => std::ptr::null_mut(),
        }
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_starling_mobile_engine_StarlingNative_vadLoad(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    weights_path: JString<'_>,
) -> jlong {
    catch_jni(0, || {
        clear_thread_error();
        let path_str = match read_jstring(&mut env, &weights_path) {
            Ok(s) => s,
            Err(e) => {
                set_thread_error(e);
                return 0;
            }
        };
        match VadHandle::load(&PathBuf::from(path_str)) {
            Ok(vad) => insert_vad(vad),
            Err(e) => {
                set_thread_error(e);
                0
            }
        }
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_starling_mobile_engine_StarlingNative_vadProcessWindow(
    mut env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
    samples: JFloatArray<'_>,
) -> jfloat {
    catch_jni(-1.0, || {
        clear_thread_error();
        let Some(vad) = get_vad(handle) else {
            set_thread_error("invalid VAD handle");
            return -1.0;
        };
        match with_float_slice(&mut env, &samples, |pcm| vad.process_window(pcm)) {
            Ok(Ok(prob)) => prob,
            Ok(Err(e)) | Err(e) => {
                set_thread_error(e);
                -1.0
            }
        }
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_starling_mobile_engine_StarlingNative_vadReset(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) {
    catch_jni((), || {
        if let Some(vad) = get_vad(handle) {
            vad.reset();
        }
    });
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_starling_mobile_engine_StarlingNative_vadFree(
    _env: JNIEnv<'_>,
    _class: JClass<'_>,
    handle: jlong,
) {
    catch_jni((), || {
        drop(remove_vad(handle));
    });
}
