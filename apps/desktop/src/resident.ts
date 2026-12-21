import { dialog, type BrowserWindow } from 'electron'
import { Effect, Schedule } from 'effect'
import { editor, parseDictionary } from './draft.ts'
import type { Intent, Snapshot } from './protocol.ts'
import { endpoint, exchange, launch, ResidentError } from './transport.ts'
import type { Command, Event, Resident, Status } from './wire.ts'

const empty: Resident = {
  status: null,
  report: null,
  models: [],
  history: [],
  offset: 0,
  total: 0,
  error: null,
  announcement: '',
  level: 0,
}
const pageSize = 10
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
    },
    publish,
  )
  const current = () => snapshot().resident!
  function project(patch: Partial<Resident>, local: Partial<Snapshot> = {}) {
    change({ ...local, resident: { ...current(), ...patch } })
  }
  function status(s: Status, fresh = false) {
    const previous = current().status
    if (previous && (previous.modelLoaded !== s.modelLoaded || previous.activeModelId !== s.activeModelId))
      refresh({ type: 'list_models' })
    project(
      { ...(fresh ? empty : {}), status: s, level: s.activeTake === null ? 0 : current().level },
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
      ['list_models', 'load_model', 'unload_model', 'install_model', 'delete_model', 'select_model'].includes(
        command.type,
      ) && ++modelRead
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
      case 'reprocessed':
        refreshHistory()
        return reply.fallbackReason ?? 'New version ready.'
      case 'status':
        return ''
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
      case 'model_status':
        modelRead++
        if (!current().models.length) refresh({ type: 'list_models' })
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
      case 'cleanup_result':
        if (e.fallbackReason) project({ announcement: e.fallbackReason })
        return
      case 'history_updated':
        return refreshHistory()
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
              if (s.engineBackend !== undefined) {
                refreshHistory()
                refresh({ type: 'get_dictionary' })
                refresh({ type: 'list_models' })
              }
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

  function command(intent: Intent, s: Status): Command | string {
    switch (intent._tag) {
      case 'Check':
        return { type: 'system_check' }
      case 'SaveMode':
        return { type: 'set_mode', mode: intent.mode.name }
      case 'PasteLast':
        return { type: 'paste_last' }
      case 'Start':
        if (s.activeTake !== null) return 'Another take is active.'
        if (s.stagedTarget === undefined) return 'This daemon does not support staged recordings.'
        return { type: 'start_staged', target: intent.target }
      case 'Stop':
      case 'Cancel':
        if (!s.stagedTarget || s.activeTake === null) return 'No staged recording.'
        return { type: intent._tag === 'Cancel' ? 'cancel' : 'stop' }
    }
    if (s.engineBackend === undefined) return 'Update starlingd to use this feature.'
    switch (intent._tag) {
      case 'Pill':
        return { type: 'set_pill', enabled: intent.enabled, theme: intent.theme }
      case 'Cleanup':
        return { type: 'set_cleanup_tier', tier: intent.tier }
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
          tier: s.cleanupTier ?? 'raw',
        }
      default:
        return 'Command unavailable.'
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
        if (cmd.type === 'delete_model') {
          const confirm = await dialog.showMessageBox(window, {
            type: 'warning',
            message: 'Remove ' + cmd.modelId + '?',
            detail: 'Starling will delete managed files for this model.',
            buttons: ['Cancel', 'Remove'],
            defaultId: 0,
            cancelId: 0,
          })
          if (confirm.response !== 1) return 'Removal cancelled.'
        }
        owner.signal.throwIfAborted()
        return request(cmd)
      },
      catch: ResidentError.from,
    }).pipe(Effect.catch((error) => Effect.succeed({ notice: error.message, error: problem(error) })))
  })
  return { snapshot, send }
})
