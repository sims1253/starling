import { Schema as S } from 'effect'

export const Theme = S.Literals(['dark', 'light', 'high_contrast'])
export const Cleanup = S.Literals(['raw', 'polish', 'enhanced'])
const Target = S.Literals(['scratch', 'test'])
const optionalText = S.NullOr(S.String)
export const Dictionary = S.Array(
  S.Struct({
    word: S.String.check(S.isMaxLength(128)),
    replacement: S.String.check(S.isMaxLength(128)),
  }),
).check(S.isMaxLength(500))
const Status = S.Struct({
  protocolVersion: S.Literal(1),
  pid: S.Number,
  mode: S.String,
  phase: S.Literals([
    'idle',
    'starting',
    'listening',
    'finishing',
    'processing',
    'delivering',
    'delivered',
    'failed',
    'cancelled',
  ]),
  activeTake: S.NullOr(S.Number),
  elapsedMs: S.Number,
  lastDictationAvailable: S.Boolean,
  livePreview: S.String,
  stableWords: S.Number,
  audioAttached: S.Boolean,
  shortcutBackend: S.String,
  a11yBackend: S.String,
  a11yAvailable: S.Boolean,
  pillPlacement: S.String,
  pillPlacementReason: optionalText,
  // Foundation v1 predates staged capture and the desktop catalog.
  pillEnabled: S.optionalKey(S.Boolean),
  pillTheme: S.optionalKey(Theme),
  stagedTarget: S.optionalKey(S.NullOr(Target)),
  cleanupTier: S.optionalKey(Cleanup),
  activeModelId: S.optionalKey(optionalText),
  modelLoaded: S.optionalKey(S.Boolean),
  engineBackend: S.optionalKey(S.String),
  engineDevice: S.optionalKey(optionalText),
  vadBackend: S.optionalKey(S.String),
})
export type Status = typeof Status.Type
const Report = S.Struct({
  ok: S.Boolean,
  lines: S.Array(S.Struct({ topic: S.String, verdict: S.String, summary: S.String, fix: optionalText })),
})
const Install = S.Union([
  S.Struct({ state: S.Literals(['not_installed', 'verifying', 'installed']) }),
  S.Struct({ state: S.Literal('downloading'), done: S.Number, total: S.Number }),
  S.Struct({ state: S.Literal('failed'), message: S.String }),
])
const Models = S.Array(
  S.Struct({
    id: S.String,
    label: S.String,
    note: S.String,
    downloadAvailable: S.Boolean,
    install: Install,
    active: S.Boolean,
    loaded: S.Boolean,
  }),
)
const Record = S.Struct({
  id: S.String,
  createdUtc: S.String,
  durationMs: S.Number,
  status: S.String,
  audioFormat: S.String,
  rawText: S.String,
  problems: S.Array(S.String),
  versions: S.Array(
    S.Struct({
      text: S.String,
      modelId: optionalText,
      mode: optionalText,
      tier: Cleanup,
      fallbackReason: optionalText,
    }),
  ),
})
export const Failure = S.Struct({ code: S.String, message: S.String })
export const Resident = S.Struct({
  status: S.NullOr(Status),
  report: S.NullOr(Report),
  models: Models,
  history: S.Array(Record),
  offset: S.Number,
  total: S.Number,
  error: S.NullOr(Failure),
  announcement: S.String,
  level: S.Number,
})
export type Resident = typeof Resident.Type

export type Command =
  | {
      type:
        | 'subscribe'
        | 'system_check'
        | 'get_dictionary'
        | 'list_models'
        | 'stop'
        | 'cancel'
        | 'paste_last'
        | 'load_model'
        | 'unload_model'
    }
  | { type: 'start_staged'; target: typeof Target.Type }
  | { type: 'set_mode'; mode: string }
  | { type: 'set_cleanup_tier'; tier: typeof Cleanup.Type }
  | { type: 'set_pill'; enabled: boolean; theme: typeof Theme.Type }
  | { type: 'set_dictionary'; entries: typeof Dictionary.Type }
  | { type: 'select_model' | 'delete_model'; modelId: string }
  | { type: 'install_model'; modelId: string; sourcePath?: string }
  | { type: 'list_history'; offset: number; limit: number }
  | { type: 'reprocess_take'; captureId: string; modelId: string; mode: string; tier: typeof Cleanup.Type }

const ErrorFrame = S.Struct({ type: S.Literal('error'), ...Failure.fields })
const Reply = S.Union([
  ErrorFrame,
  S.Struct({ type: S.Literal('subscribed'), protocol: S.Literal(1), status: Status }),
  S.Struct({ type: S.Literal('status'), status: Status }),
  S.Struct({ type: S.Literal('ack'), ok: S.Boolean, message: optionalText }),
  S.Struct({ type: S.Literal('system_check'), report: Report }),
  S.Struct({
    type: S.Literal('models'),
    models: Models,
    activeBackend: S.String,
    activeDevice: optionalText,
    modelLoaded: S.Boolean,
    activeModelId: optionalText,
  }),
  S.Struct({ type: S.Literal('dictionary'), entries: Dictionary }),
  S.Struct({ type: S.Literal('history'), takes: S.Array(Record), offset: S.Number, total: S.Number }),
  S.Struct({ type: S.Literal('reprocessed'), take: Record, fallbackReason: optionalText }),
])
export type Reply = typeof Reply.Type
const Event = S.Union([
  ErrorFrame,
  S.Struct({ type: S.Literal('state_changed'), status: Status }),
  S.Struct({ type: S.Literal('mode_changed'), mode: S.String }),
  S.Struct({ type: S.Literal('audio_level'), level: S.Number, elapsedMs: S.Number }),
  S.Struct({ type: S.Literal('live_text'), text: S.String, stableWords: S.Number }),
  S.Struct({ type: S.Literal('announcement'), message: S.String, priority: S.String }),
  S.Struct({
    type: S.Literal('delivery_result'),
    ok: S.Boolean,
    evidence: optionalText,
    error: optionalText,
  }),
  S.Struct({ type: S.Literal('pill_config'), theme: Theme }),
  S.Struct({
    type: S.Literal('final_transcript'),
    stagedTarget: S.NullOr(Target),
    rawText: S.String,
    text: S.String,
    tierUsed: Cleanup,
    fallbackReason: optionalText,
  }),
  S.Struct({ type: S.Literal('dictionary_changed'), entries: Dictionary }),
  S.Struct({
    type: S.Literal('model_status'),
    modelId: S.String,
    install: Install,
    active: S.Boolean,
    loaded: S.Boolean,
    backend: S.String,
    device: optionalText,
  }),
  S.Struct({
    type: S.Literal('cleanup_result'),
    captureId: S.String,
    requestedTier: Cleanup,
    usedTier: Cleanup,
    fallbackReason: optionalText,
  }),
  S.Struct({ type: S.Literal('history_updated'), captureId: S.String, action: S.String }),
  S.Struct({ type: S.Literals(['active_app', 'vad_state']) }),
])
export type Event = typeof Event.Type
export const Response = S.Union([
  S.Struct({ kind: S.Literal('reply'), v: S.Literal(1), id: S.String, reply: Reply }),
  S.Struct({ kind: S.Literal('event'), v: S.Literal(1), event: Event }),
])
