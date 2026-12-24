import { readFile, rm } from 'node:fs/promises'
import { app, dialog, shell, type BrowserWindow, type MessageBoxOptions } from 'electron'
import { Effect, Schedule } from 'effect'
import { editor, parseDictionary } from './draft.ts'
import type { Intent, Snapshot } from './protocol.ts'
import { endpoint, exchange, launch, ResidentError } from './transport.ts'
import { findUpdate, releasePage } from './update.ts'
import type { Command, Event, Resident, Status } from './wire.ts'

const empty: Resident = {
  status: null,
  report: null,
  models: [],
  devices: null,
  computeDevices: null,
  history: [],
  offset: 0,
  total: 0,
  error: null,
  announcement: '',
  level: 0,
}
const pageSize = 10
const saved: Partial<Record<Command['type'], string>> = {
  set_hotkey: 'Shortcut updated.',
  set_input_device: 'Microphone updated. The next recording uses it.',
  set_backend: 'Inference device updated. The next load or recording uses it.',
  set_audio_export_dir: 'Recording copies updated.',
  set_language: 'Language updated. The next recording uses it.',
  set_audio_retention: 'Recording cleanup updated.',
  set_start_at_login: 'Startup updated.',
}
function problem(error: ResidentError) {
  return { code: error.code, message: error.message }
}

export const makeResident = Effect.fn(function* (
  window: BrowserWindow,
  publish: (snapshot: Snapshot) => void,
) {
  const path = endpoint()
  const { snapshot, change, revise, edit } = editor(
    {
      revision: 0,
      resident: empty,
      takes: [],
      modes: [],
      installed: [],
      words: [],
      draft: { raw: '', value: '', tier: 'Raw' },
      undo: false,
      redo: false,
      recording: null,
      tail: '',
      test: '',
      delivered: '',
      backend: null,
      compositor: '',
      portal: '',
      paste: '',
      update: null,
    },
    publish,
  )
  const current = () => snapshot().resident!
  function project(patch: Partial<Resident>, local: Partial<Snapshot> = {}) {
    change({ ...local, resident: { ...current(), ...patch } })
  }
  function status(s: Status, fresh = false) {
    const previous = current().status
    if (
      previous &&
      (previous.modelLoaded !== s.modelLoaded ||
        previous.activeModelId !== s.activeModelId ||
        previous.backendPreference !== s.backendPreference)
    )
      refresh({ type: 'list_models' })
    // The last take's failure says nothing about a new one.
    const started = s.activeTake !== null && s.activeTake !== previous?.activeTake
    project(
      {
        ...(fresh ? empty : started ? { error: null } : {}),
        status: s,
        level: s.activeTake === null ? 0 : current().level,
      },
      {
        recording: s.stagedTarget ?? null,
        tail: s.livePreview,
      },
    )
  }
  let session = new AbortController()
  // The subscription orders state changes. A delayed control reply must
  // never rewind a newer event or a subsequent connection's snapshot.
  // The byte budget can split pages early. Remember the actual boundaries.
  const newer: number[] = []
  let historyRead = 0,
    modelRead = 0,
    dictionaryRead = 0
  async function request(command: Command) {
    const { signal } = session
    const history = command.type === 'list_history' && ++historyRead
    const models =
      [
        'list_models',
        'load_model',
        'unload_model',
        'install_model',
        'cancel_download',
        'delete_model',
        'select_model',
      ].includes(command.type) && ++modelRead
    const dictionary =
      (command.type === 'get_dictionary' || command.type === 'set_dictionary') && ++dictionaryRead
    const reply = await exchange(path, signal, command)
    signal.throwIfAborted()
    switch (reply.type) {
      case 'ack':
        return reply.message ?? ''
      case 'system_check':
        project({ report: reply.report })
        return 'System check complete.'
      case 'dictionary':
        if (dictionary === dictionaryRead) change({ words: reply.entries })
        return 'Dictionary updated.'
      case 'history':
        if (history === historyRead) {
          const { offset } = current()
          if (reply.offset > offset) newer.push(offset)
          if (reply.offset < offset) newer.pop()
          project({ history: reply.takes, total: reply.total, offset: reply.offset })
        }
        return ''
      case 'models':
        if (models === modelRead) project({ models: reply.models })
        return ''
      case 'input_devices':
        project({ devices: reply.devices })
        return ''
      case 'compute_devices':
        project({ computeDevices: reply.devices })
        return ''
      case 'reprocessed':
        refreshHistory()
        return reply.fallbackReason ?? 'New version ready.'
      case 'status':
        return saved[command.type] ?? ''
      default:
        throw new ResidentError('unexpected_reply', 'Unexpected response from starlingd.')
    }
  }
  function refresh(command: Command) {
    const owner = session
    void request(command).catch((error) => {
      if (!owner.signal.aborted) project({ error: problem(ResidentError.from(error)) })
    })
  }
  function refreshHistory() {
    refresh({ type: 'list_history', offset: current().offset, limit: pageSize })
  }
  function event(e: Event) {
    const s = current().status!
    switch (e.type) {
      case 'state_changed':
        return status(e.status)
      case 'mode_changed':
        return project({ status: { ...s, mode: e.mode } })
      case 'pill_config':
        return project({ status: { ...s, pillTheme: e.theme } })
      case 'audio_level':
        if (s.stagedTarget) project({ level: e.level })
        return
      case 'live_text':
        return project(
          { status: { ...s, stableWords: e.stableWords, livePreview: e.text } },
          { tail: e.text },
        )
      case 'announcement':
        return project({ announcement: e.message })
      case 'error':
        return project({ error: { code: e.code, message: e.message } })
      case 'delivery_result':
        return project({
          announcement: e.ok ? (e.evidence ?? 'Delivered.') : (e.error ?? 'Delivery failed.'),
        })
      case 'dictionary_changed':
        dictionaryRead++
        return change({ words: e.entries })
      case 'model_status': {
        modelRead++
        const model = current().models.find((m) => m.id === e.modelId)
        if (model?.install.state === 'downloading' && e.install.state === 'installed')
          project({ announcement: model.label + ' downloaded.' })
        // Only the list knows how much disk space the model now takes.
        const changed = model && model.install.state !== e.install.state
        const installed = [model?.install.state, e.install.state].includes('installed')
        if (!model || (changed && installed)) refresh({ type: 'list_models' })
        return project({
          status: { ...s, engineBackend: e.backend, engineDevice: e.device },
          models: current().models.map((m) =>
            m.id === e.modelId
              ? { ...m, install: e.install, active: e.active, loaded: e.loaded }
              : e.active
                ? { ...m, active: false, loaded: false }
                : m,
          ),
        })
      }
      case 'cleanup_result':
        if (e.fallbackReason) project({ announcement: e.fallbackReason })
        return
      case 'history_updated':
        return refreshHistory()
      case 'quitting':
        return app.quit()
      case 'final_transcript': {
        if (!e.stagedTarget) return
        if (e.fallbackReason) project({ announcement: e.fallbackReason })
        const local = { recording: null, tail: '' }
        if (e.stagedTarget === 'test') {
          if (e.text.length <= 64000) return change({ ...local, test: e.text })
        } else {
          const append = (text: string) => [snapshot().draft.value, text].filter(Boolean).join(' ')
          const raw = append(e.rawText),
            value = append(e.text)
          if (Math.max(raw.length, value.length) <= 64000) {
            const tier = ({ raw: 'Raw', polish: 'Polish', enhanced: 'Enhanced' } as const)[e.tierUsed]
            return revise({ raw, value, tier }, local)
          }
        }
        return project(
          { error: { code: 'too_long', message: 'Transcript too long. Draft preserved.' } },
          local,
        )
      }
    }
  }

  let nextLaunch = 0
  let launchError: ResidentError | undefined
  const connect = Effect.tryPromise({
    try: async (signal) => {
      const owner = (session = new AbortController())
      const abort = () => owner.abort()
      signal.addEventListener('abort', abort, { once: true })
      try {
        await exchange(
          path,
          owner.signal,
          { type: 'subscribe' },
          {
            ready: ({ status: s }) => {
              launchError = undefined
              newer.length = 0
              status(s, true)
              refreshHistory()
              refresh({ type: 'get_dictionary' })
              refresh({ type: 'list_models' })
              // Older v1 starlingd daemons do not implement list_compute_devices;
              // fall back to an empty discovered list (Auto + CPU options remain
              // available) instead of surfacing a connection error on startup.
              void request({ type: 'list_compute_devices' }).catch(() => {
                if (!owner.signal.aborted) project({ computeDevices: [] })
              })
            },
            event,
          },
        )
      } finally {
        signal.removeEventListener('abort', abort)
        owner.abort()
      }
    },
    catch: ResidentError.from,
  }).pipe(
    Effect.tapError((error) =>
      Effect.promise(async () => {
        if (
          ['ENOENT', 'ECONNREFUSED'].includes(error.code) &&
          process.env.STARLING_AUTOSTART !== '0' &&
          Date.now() >= nextLaunch
        ) {
          nextLaunch = Date.now() + 10000
          try {
            await launch(path)
            launchError = undefined
          } catch (cause) {
            launchError = new ResidentError(
              'launch_failed',
              'Could not start starlingd. Check STARLINGD_BIN or PATH. ' + ResidentError.from(cause).message,
            )
          }
        }
        project({ ...empty, error: problem(launchError ?? error) }, { words: [], tail: '', recording: null })
      }),
    ),
    Effect.retry({ schedule: Schedule.spaced(750) }),
  )
  yield* Effect.forkScoped(connect)
  yield* Effect.tryPromise((signal) => findUpdate(app.getAppPath(), signal)).pipe(
    Effect.tap((update) => Effect.sync(() => update && change({ update }))),
    Effect.ignore,
    Effect.forkScoped,
  )

  /** A recording as WAV, taking over the temporary file starlingd writes. */
  async function audio(captureId: string) {
    const reply = await exchange(path, session.signal, { type: 'get_take_audio', captureId })
    if (reply.type !== 'take_audio')
      throw new ResidentError('unexpected_reply', 'Unexpected response from starlingd.')
    const wav = await readFile(reply.path)
    await rm(reply.path, { force: true })
    return wav
  }

  function command(intent: Intent, s: Status): Command | string {
    switch (intent._tag) {
      case 'Check':
        return { type: 'system_check' }
      case 'Dictation':
        return { type: 'set_mode', mode: intent.mode }
      case 'Language':
        return { type: 'set_language', language: intent.language }
      case 'Retention':
        return { type: 'set_audio_retention', days: intent.days }
      case 'StartAtLogin':
        return { type: 'set_start_at_login', enabled: intent.enabled }
      case 'DeleteTake':
        return { type: 'delete_take', captureId: intent.captureId }
      case 'PasteLast':
        return { type: 'paste_last' }
      case 'Start':
        if (s.activeTake !== null) return 'Another take is active.'
        return { type: 'start_staged', target: intent.target }
      case 'Stop':
      case 'Cancel':
        if (!s.stagedTarget || s.activeTake === null) return 'No staged recording.'
        return { type: intent._tag === 'Cancel' ? 'cancel' : 'stop' }
      case 'Pill':
        return { type: 'set_pill', enabled: intent.enabled, theme: intent.theme }
      case 'Cleanup':
        return { type: 'set_cleanup_tier', tier: intent.tier }
      case 'Hotkey':
        return { type: 'set_hotkey', hotkey: intent.hotkey }
      case 'DesktopHotkey':
        return { type: 'configure_hotkey' }
      case 'Microphone':
        return { type: 'set_input_device', device: intent.device }
      case 'Microphones':
        return { type: 'list_input_devices' }
      case 'Backend':
        return { type: 'set_backend', backend: intent.backend }
      case 'ComputeDevices':
        return { type: 'list_compute_devices' }
      case 'ExportFolder':
        return { type: 'set_audio_export_dir', path: null }
      case 'Import': {
        const entries = parseDictionary(intent.json)
        return typeof entries === 'string' ? entries : { type: 'set_dictionary', entries }
      }
      case 'Register':
        return { type: 'install_model', modelId: intent.modelId }
      case 'Catalog':
        return { type: intent.action, modelId: intent.modelId }
      case 'Load':
        return { type: intent.enabled ? 'load_model' : 'unload_model' }
      case 'History': {
        const { offset, history, total } = current()
        const next = intent.direction === 'newer' ? newer.at(-1) : offset + Math.max(1, history.length)
        if (next === undefined || (intent.direction === 'older' && next >= total)) return ''
        return { type: 'list_history', offset: next, limit: pageSize }
      }
      case 'Reprocess':
        return {
          type: 'reprocess_take',
          captureId: intent.captureId,
          modelId: intent.modelId,
          mode: s.mode,
          tier: s.cleanupTier,
        }
      default:
        return 'Command unavailable.'
    }
  }
  /** What the user has to agree to before `command` destroys something. */
  function warning(command: Command, s: Status): MessageBoxOptions | null {
    const warn = (message: string, detail: string, action: string) => ({
      type: 'warning' as const,
      message,
      detail,
      buttons: ['Cancel', action],
      defaultId: 0,
      cancelId: 0,
    })
    switch (command.type) {
      case 'delete_model':
        return warn(
          'Remove ' + command.modelId + '?',
          'Starling deletes its files for this model, including the GPU cache.',
          'Remove',
        )
      case 'delete_take':
        return warn('Delete this recording?', 'Its audio and every version of its text go with it.', 'Delete')
      case 'set_audio_retention': {
        const { days } = command
        // Keeping audio for longer deletes nothing.
        if (days === null || (s.audioRetentionDays !== null && days >= s.audioRetentionDays)) return null
        return warn(
          `Delete the audio of recordings older than ${days} days?`,
          'This starts now and continues every day. The text stays, but those recordings can no longer be ' +
            'played or processed again.',
          'Delete old audio',
        )
      }
      default:
        return null
    }
  }
  const send = Effect.fn(function* (intent: Intent) {
    switch (intent._tag) {
      case 'Edit':
      case 'Undo':
      case 'Redo':
      case 'Clean':
      case 'Deliver':
        return yield* edit(intent)
      case 'OpenUpdate': {
        const { update } = snapshot()
        if (update) void shell.openExternal(releasePage(update))
        return ''
      }
    }
    const s = current().status
    if (!s) return 'Waiting for starlingd.'
    const cmd = command(intent, s)
    if (typeof cmd === 'string') return cmd
    const owner = session
    project({ error: null })
    return yield* Effect.tryPromise({
      try: async () => {
        if (intent._tag === 'Register' && cmd.type === 'install_model') {
          const picked = await dialog.showOpenDialog(window, {
            title: 'Choose checkpoint for ' + intent.modelId,
            properties: [intent.directory ? 'openDirectory' : 'openFile'],
          })
          if (picked.canceled || !picked.filePaths[0]) return 'Installation cancelled.'
          owner.signal.throwIfAborted()
          return request({ ...cmd, sourcePath: picked.filePaths[0] })
        }
        if (intent._tag === 'ExportFolder' && intent.enabled) {
          const picked = await dialog.showOpenDialog(window, {
            title: 'Choose a folder for recording copies',
            ...(s.audioExportDir ? { defaultPath: s.audioExportDir } : {}),
            properties: ['openDirectory', 'createDirectory'],
          })
          if (picked.canceled || !picked.filePaths[0]) return 'Folder unchanged.'
          owner.signal.throwIfAborted()
          return request({ type: 'set_audio_export_dir', path: picked.filePaths[0] })
        }
        const confirm = warning(cmd, s)
        if (confirm && (await dialog.showMessageBox(window, confirm)).response !== 1)
          return 'Nothing was deleted.'
        owner.signal.throwIfAborted()
        return request(cmd)
      },
      catch: ResidentError.from,
    }).pipe(Effect.catch((error) => Effect.succeed({ notice: error.message, error: problem(error) })))
  })
  return { snapshot, send, audio }
})
