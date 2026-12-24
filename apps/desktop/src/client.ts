import { Command, Component, Mount, UiSchema } from '@effect/ui'
import { Context, Effect, Layer, Queue, Schedule, Schema as S, Stream } from 'effect'
import { Intent, Mode, Snapshot, type Bridge } from './protocol.ts'

export const pages = [
  'History',
  'Scratchpad',
  'Modes',
  'Dictionary',
  'Models',
  'Settings',
  'Diagnostics',
  'Quick setup',
] as const
const Page = S.Literals(pages)
export type Page = typeof Page.Type
export const blank: Mode = {
  id: '',
  name: '',
  hotkey: '',
  appId: '',
  windowTitle: '',
  model: 'nano',
  tier: 'Polish',
}
export const State = S.Struct({
  data: S.NullOr(Snapshot),
  page: Page,
  search: S.String,
  id: S.String,
  version: S.Number,
  model: S.String,
  mode: S.String,
  form: Mode,
  json: S.String,
  notice: S.String,
  noticeId: S.Number,
  refresh: S.Number,
  pending: S.Number,
  typing: S.String,
  time: S.Number,
  playing: S.Boolean,
  mic: S.Boolean,
  capturing: S.Boolean,
  level: S.Number,
  permission: S.String,
  paste: S.String,
  focused: S.Boolean,
})
export type State = typeof State.Type
export const Msg = UiSchema.TaggedEnum({
  Project: { data: S.NullOr(Snapshot) },
  Page: { page: Page },
  Search: { value: S.String },
  Open: { id: S.String },
  ChooseVersion: { version: S.Number },
  Route: { model: S.String, mode: S.String },
  Form: { form: Mode },
  Json: { value: S.String },
  Discard: {},
  Request: { intent: Intent },
  Result: {
    notice: S.String,
    edit: S.Boolean,
    data: S.NullOr(Snapshot),
    created: S.NullOr(S.Struct({ id: S.String, name: S.String })),
  },
  Announce: { notice: S.String },
  Expired: { id: S.Number },
  Playback: { time: S.Number, playing: S.Boolean },
  Control: { seek: S.NullOr(S.Number) },
  Mic: {},
  Capture: { on: S.Boolean },
  Reading: { level: S.Number, permission: S.String, done: S.Boolean },
  Paste: { value: S.String },
  Focus: { focused: S.Boolean },
})
export type Msg = typeof Msg.Type

// global-hotkey resolves letters through the keyboard layout on X11 and
// Windows, but by physical position on macOS.
const mac = navigator.platform.startsWith('Mac')
export function shortcut(e: {
  key: string
  code: string
  ctrl: boolean
  alt: boolean
  shift: boolean
  meta: boolean
}) {
  if (!e.code || ['Control', 'Alt', 'AltGraph', 'Shift', 'Meta'].includes(e.key)) return
  const key = !mac && /^[a-z]$/i.test(e.key) ? e.key.toUpperCase() : e.code.replace(/^(Key|Digit)(?=.$)/, '')
  return [e.ctrl && 'Ctrl', e.alt && 'Alt', e.shift && 'Shift', e.meta && (mac ? 'Cmd' : 'Super'), key]
    .filter(Boolean)
    .join('+')
}

export class Desktop extends Context.Service<Desktop, Bridge>()('starling/Desktop') {}
export const connection = Layer.succeed(Desktop, window.starling)

// Subscribe before reading to avoid losing an update during the handshake.
// Retrying a command can duplicate a delivery. Only the read channel reconnects.
export const projections = Stream.callback<Snapshot | null, never, Desktop>(
  Effect.fnUntraced(function* (queue) {
    const service = yield* Desktop
    const emit = (data: Snapshot | null) => {
      Queue.offerUnsafe(queue, data)
    }
    yield* Effect.acquireRelease(
      Effect.sync(() => service.subscribe(emit)),
      (off) => Effect.sync(off),
    )
    yield* Effect.tryPromise(() => service.snapshot()).pipe(
      Effect.timeout(3000),
      Effect.match({ onSuccess: emit, onFailure: () => emit(null) }),
    )
  }),
).pipe(
  Stream.takeUntil((s) => s === null),
  Stream.repeat(Schedule.spaced(1000)),
  Stream.map((data) => Msg.Project({ data })),
)

export class Send extends Command.Service<Send>()('starling/Send', {
  args: { intent: Intent },
  success: Msg,
  mode: 'queue',
}) {
  static readonly layer = this.toLayer(
    Effect.gen(function* () {
      const service = yield* Desktop
      return ({ intent }) =>
        Effect.tryPromise(() => service.send(intent)).pipe(
          Effect.timeout(
            [
              'Register',
              'ExportFolder',
              'Catalog',
              'Load',
              'Reprocess',
              'Retention',
              'DeleteTake',
              'ComputeDevices',
              'Backend',
              'Check',
            ].includes(intent._tag)
              ? 300000
              : 5000,
          ),
          Effect.match({
            onSuccess: ({ notice, data, savedModeId, error }) =>
              Msg.Result({
                notice: error ? error.code + ' · ' + error.message : notice,
                data,
                edit: intent._tag === 'Edit',
                created:
                  intent._tag === 'SaveMode' && !intent.mode.id && savedModeId
                    ? { id: savedModeId, name: intent.mode.name }
                    : null,
              }),
            onFailure: () =>
              Msg.Result({
                data: null,
                created: null,
                notice: 'No receipt. Check the current state before retrying.',
                edit: intent._tag === 'Edit',
              }),
          }),
        )
    }),
  )
}

export const WatchAudio = Mount.makeStream('WatchAudio', {}, (audio: HTMLAudioElement) =>
  Stream.mergeAll(
    ['timeupdate', 'playing', 'pause', 'ended', 'seeked', 'emptied', 'loadedmetadata'].map((event) =>
      Stream.fromEventListener(audio, event),
    ),
    { concurrency: 'unbounded' },
  ).pipe(
    Stream.map(() => Msg.Playback({ time: audio.currentTime, playing: !audio.paused })),
    Stream.ensuring(Effect.sync(() => audio.pause())),
  ),
)
export const Control = Command.make('Control', { args: { seek: S.NullOr(S.Number) } }, ({ seek }) =>
  Effect.tryPromise(async () => {
    const audio = document.querySelector('audio')
    if (!audio) return Component.noop
    if (seek !== null) audio.currentTime = seek
    else if (audio.paused) await audio.play()
    else audio.pause()
    // An audio element that has not loaded yet moves without an event.
    return Msg.Playback({ time: audio.currentTime, playing: !audio.paused })
  }).pipe(
    Effect.match({
      onSuccess: (message) => message,
      onFailure: () => Msg.Announce({ notice: 'Playback unavailable.' }),
    }),
  ),
)

// The optional signal check neither records nor transcribes. Closing the page
// tears down the meter, including when a permission prompt finishes late.
export const microphone = Stream.callback<Msg>(
  Effect.fnUntraced(function* (queue) {
    let closed = false
    let context: AudioContext | undefined
    let input: MediaStream | undefined
    let timer: number | undefined
    const stop = () => {
      closed = true
      window.clearInterval(timer)
      input?.getTracks().forEach((track) => track.stop())
      void context?.close()
    }
    yield* Effect.addFinalizer(() => Effect.sync(stop))
    const reading = (level: number, permission: string, done = false) => {
      Queue.offerUnsafe(queue, Msg.Reading({ level, permission, done }))
    }
    void navigator.mediaDevices
      .getUserMedia({ audio: true })
      .then((stream) => {
        input = stream
        if (closed) {
          stop()
          return
        }
        context = new AudioContext()
        const analyser = context.createAnalyser()
        context.createMediaStreamSource(stream).connect(analyser)
        const samples = new Float32Array(analyser.fftSize)
        let peak = 0,
          ticks = 0
        timer = window.setInterval(() => {
          analyser.getFloatTimeDomainData(samples)
          const level = Math.min(100, Math.round(Math.max(...samples.map(Math.abs)) * 100))
          peak = Math.max(peak, level)
          if (++ticks >= 60)
            reading(
              peak,
              peak ? 'Permission granted · signal detected' : 'Permission granted · no signal',
              true,
            )
          else reading(level, 'Listening for six seconds')
        }, 100)
      })
      .catch(() => reading(0, 'Microphone unavailable or permission denied', true))
  }),
)
