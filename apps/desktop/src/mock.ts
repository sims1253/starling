import { clean, editor, parseDictionary } from './draft.ts'
import { Effect, Fiber, Scope, Semaphore } from 'effect'
import { command, type Intent, type Mode, type Snapshot } from './protocol.ts'
import samples from '../samples.json'

declare const __CLIPS__: Record<string, { duration: number; peaks: number[] }>
const modes: Mode[] = [
  {
    id: 'everyday',
    name: 'Everyday',
    hotkey: 'Alt+Space',
    model: 'nano',
    tier: 'Polish',
    appId: '',
    windowTitle: '',
  },
  {
    id: 'notes',
    name: 'Field notes',
    hotkey: 'Alt+N',
    model: 'cohere',
    tier: 'Raw',
    appId: '',
    windowTitle: '',
  },
]
const empty = { raw: '', value: '', tier: 'Raw' } as const
function seed(): Snapshot {
  const takes = samples.map(([title, transcript], i) => {
    const date = new Date()
    date.setDate(date.getDate() - Math.floor(i / 3))
    date.setHours([10, 9, 8, 17, 14, 11, 16][i], [42, 18, 5, 50, 12, 24, 37][i], 0, 0)
    const raw = transcript.toLowerCase().replace(/[.,?]/g, '')
    return {
      id: String(i),
      title,
      date: date.toISOString(),
      raw,
      versions: [{ text: transcript, mode: 'Everyday', model: 'nano' as const, tier: 'Polish' as const }],
      ...(__CLIPS__[i] ?? { duration: 0, peaks: [] }),
    }
  })
  return {
    revision: 0,
    takes,
    modes,
    installed: ['nano', 'cohere', 'parakeet', 'cleanup'],
    words: [],
    draft: empty,
    undo: false,
    redo: false,
    tail: '',
    recording: null,
    test: '',
    delivered: '',
    backend: null,
    compositor:
      process.platform !== 'linux'
        ? 'Not applicable'
        : process.env.WAYLAND_DISPLAY
          ? 'Wayland detected · compositor unknown'
          : 'Wayland not detected',
    portal: process.platform === 'linux' ? 'Not probed' : 'Not applicable',
    paste: 'Sandbox only · system insertion unverified',
  }
}

type DaemonIntent = Exclude<Intent, { _tag: 'Copy' }>

export function makeMock(scope: Scope.Scope, publish: (snapshot: Snapshot) => void, slowCleanup = false) {
  let state = seed()
  let live: Fiber.Fiber<void> | undefined
  const { change, revise, edit } = editor(
    state,
    (next) => {
      state = next
      publish(next)
    },
    slowCleanup,
  )
  const lock = Semaphore.makeUnsafe(1)
  const execute = Effect.fn(function* (intent: DaemonIntent) {
    switch (intent._tag) {
      case 'Start': {
        if (state.recording) return 'A sample is already running.'
        const test = intent.target === 'test'
        change({ recording: intent.target, tail: '', ...(test ? { test: '' } : {}) })
        const phrases = test
          ? ['The first', 'The first birds', 'The first birds are singing.']
          : ['um', 'um the river', 'um the river is quiet', 'um the river is quiet this morning']
        live = yield* Effect.forEach(
          phrases,
          (partial) => Effect.sleep(550).pipe(Effect.tap(() => Effect.sync(() => change({ tail: partial })))),
          { discard: true },
        ).pipe(Effect.forkIn(scope))
        return 'Streaming a sample. Stop to keep it.'
      }
      case 'Stop':
      case 'Cancel': {
        if (!state.recording) return ''
        if (live) yield* Fiber.interrupt(live)
        live = undefined
        const reset = { recording: null, tail: '' }
        if (intent._tag === 'Cancel' || !state.tail) {
          change(reset)
          return 'Sample discarded.'
        }
        if (state.recording === 'test') change({ ...reset, test: state.tail })
        else {
          const raw = [state.draft.raw, state.tail].filter(Boolean).join(' ')
          if (raw.length > 64000) {
            change(reset)
            return 'Sample too long. Draft preserved.'
          }
          revise({ raw, value: raw, tier: 'Raw' }, reset)
        }
        return 'Sample added.'
      }
      case 'SaveMode': {
        const m = intent.mode
        if (!m.name.trim() || !m.hotkey.trim()) return 'Enter a mode name and hotkey.'
        if (!state.installed.includes(m.model)) return 'Install this model first.'
        if (
          state.modes.some(
            (other) =>
              other.id !== m.id &&
              (other.name.toLowerCase() === m.name.trim().toLowerCase() ||
                other.hotkey.toLowerCase() === m.hotkey.trim().toLowerCase()),
          )
        )
          return 'Choose a unique name and hotkey.'
        const saved = { ...m, id: m.id || crypto.randomUUID(), name: m.name.trim(), hotkey: m.hotkey.trim() }
        const exists = state.modes.some((other) => other.id === m.id)
        if (m.id && !exists) return 'Unknown mode.'
        change({
          modes: exists
            ? state.modes.map((other) => (other.id === m.id ? saved : other))
            : [...state.modes, saved],
        })
        return { notice: 'Mode saved for this session.', savedModeId: saved.id }
      }
      case 'Import': {
        const words = parseDictionary(intent.json)
        if (typeof words === 'string') return words
        change({ words })
        return 'Dictionary updated.'
      }
      case 'Install': {
        if (!intent.enabled && state.modes.some((m) => m.model === intent.model))
          return 'Change the modes using this model first.'
        const installed = new Set(state.installed)
        if (intent.enabled) installed.add(intent.model)
        else installed.delete(intent.model)
        change({ installed: [...installed] })
        return intent.enabled ? 'Simulated installation complete.' : 'Model removed from this session.'
      }
      case 'Process': {
        const take = state.takes.find((t) => t.id === intent.id)
        const mode = state.modes.find((m) => m.id === intent.mode)
        if (!mode || !take?.duration || !state.installed.includes(intent.model))
          return 'Select an installed model and a recording.'
        const corr = crypto.randomUUID()
        const decision = command('mode.set', corr, { mode: mode.id, source: 'manual' })
        // In the mock the mode decision and route freeze are synchronous.
        const route = decision.envelope.payload.mode + '.' + intent.model
        const job = command('jobs.submit', corr, { captureRef: take.id, route, budget: 'desktop' })
        const tier = mode.tier === 'Enhanced' && !state.installed.includes('cleanup') ? 'Polish' : mode.tier
        const version = {
          mode: mode.name,
          model: intent.model,
          tier,
          text: clean(take.raw, tier, state.words),
        }
        if (version.text.length > 64000) return 'Result too long. Check your replacements.'
        change({
          takes: state.takes.map((t) =>
            t.id === job.envelope.payload.captureRef ? { ...t, versions: [...t.versions, version] } : t,
          ),
        })
        return tier === mode.tier
          ? 'New sample version ready.'
          : 'Local cleanup unavailable. Produced a Polish version.'
      }
      default:
        return yield* edit(intent)
    }
  })
  return { snapshot: () => state, send: (intent: DaemonIntent) => lock.withPermits(1)(execute(intent)) }
}
