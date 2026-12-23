import { Schema as S } from 'effect'

export const Theme = S.Literals(['dark', 'light', 'high_contrast'])
export const Cleanup = S.Literals(['raw', 'polish', 'enhanced'])
export const DictationMode = S.Literals(['Direct', 'Clean'])
const Target = S.Literals(['scratch', 'test'])
const optionalText = S.NullOr(S.String)
export const Dictionary = S.Array(
  S.Struct({
    word: S.String.check(S.isMaxLength(128)),
    replacement: S.String.check(S.isMaxLength(128)),
  }),
).check(S.isMaxLength(500))
export const Status = S.Struct({
  protocolVersion: S.Literal(1),
  pid: S.Number,
  mode: DictationMode,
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
  allowUnverified: S.Boolean,
  shortcutBackend: S.String,
  hotkey: S.String,
  hotkeyError: optionalText,
  inputDevice: optionalText,
  audioExportDir: optionalText,
  language: optionalText,
  audioRetentionDays: S.NullOr(S.Number),
  startAtLogin: S.Boolean,
  toggleCommand: S.String,
  a11yBackend: S.String,
  a11yAvailable: S.Boolean,
  pillPlacement: S.String,
  pillPlacementReason: optionalText,
  pillEnabled: S.Boolean,
  pillTheme: Theme,
  stagedTarget: S.NullOr(Target),
  cleanupTier: Cleanup,
  activeModelId: optionalText,
  modelLoaded: S.Boolean,
  backendPreference: S.optionalKey(S.String),
  engineBackend: S.String,
  engineDevice: optionalText,
  vadBackend: S.String,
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
    family: S.String,
    note: S.String,
    sizeBytes: S.NullOr(S.Number),
    diskBytes: S.NullOr(S.Number),
    languages: S.Array(S.String),
    recommended: S.Boolean,
    downloadAvailable: S.Boolean,
    install: Install,
    active: S.Boolean,
    loaded: S.Boolean,
  }),
)
const Devices = S.Array(S.Struct({ id: S.String, label: S.String }))
const ComputeDevices = S.Array(
  S.Struct({
    id: S.String,
    label: S.String,
    backend: S.String,
    kind: S.String,
  }),
)
const Record = S.Struct({
  id: S.String,
  createdUtc: S.String,
  durationMs: S.Number,
  status: S.String,
  audioFormat: S.String,
  rawText: S.String,
  peaks: S.Array(S.Number),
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
  devices: S.NullOr(Devices),
  computeDevices: S.NullOr(ComputeDevices),
  history: S.Array(Record),
  offset: S.Number,
  total: S.Number,
  error: S.NullOr(Failure),
  announcement: S.String,
  level: S.Number,
})
export type Resident = typeof Resident.Type

// Keep command field names available to the same contract check as responses.
export const Command = S.Union([
  S.Struct({
    type: S.Literals([
      'subscribe',
      'system_check',
      'get_dictionary',
      'list_models',
      'list_compute_devices',
      'list_input_devices',
      'stop',
      'cancel',
      'paste_last',
      'load_model',
      'unload_model',
    ]),
  }),
  S.Struct({ type: S.Literal('start_staged'), target: Target }),
  S.Struct({ type: S.Literal('set_mode'), mode: DictationMode }),
  S.Struct({ type: S.Literal('set_cleanup_tier'), tier: Cleanup }),
  S.Struct({ type: S.Literal('set_pill'), enabled: S.Boolean, theme: Theme }),
  S.Struct({ type: S.Literal('set_hotkey'), hotkey: S.String }),
  S.Struct({ type: S.Literal('configure_hotkey') }),
  S.Struct({ type: S.Literal('set_input_device'), device: optionalText }),
  S.Struct({ type: S.Literal('set_backend'), backend: S.String }),
  S.Struct({ type: S.Literal('set_audio_export_dir'), path: optionalText }),
  S.Struct({ type: S.Literal('set_language'), language: optionalText }),
  S.Struct({ type: S.Literal('set_audio_retention'), days: S.NullOr(S.Int) }),
  S.Struct({ type: S.Literal('set_start_at_login'), enabled: S.Boolean }),
  S.Struct({ type: S.Literals(['delete_take', 'get_take_audio']), captureId: S.String }),
  S.Struct({ type: S.Literal('set_dictionary'), entries: Dictionary }),
  S.Struct({ type: S.Literals(['select_model', 'delete_model', 'cancel_download']), modelId: S.String }),
  S.Struct({ type: S.Literal('install_model'), modelId: S.String, sourcePath: S.optionalKey(S.String) }),
  S.Struct({ type: S.Literal('list_history'), offset: S.Int, limit: S.Int }),
  S.Struct({
    type: S.Literal('reprocess_take'),
    captureId: S.String,
    modelId: S.String,
    mode: DictationMode,
    tier: Cleanup,
  }),
])
export type Command = typeof Command.Type

const ErrorFrame = S.Struct({ type: S.Literal('error'), ...Failure.fields })
export const Reply = S.Union([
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
  S.Struct({ type: S.Literal('input_devices'), devices: Devices }),
  S.Struct({ type: S.Literal('compute_devices'), devices: ComputeDevices }),
  S.Struct({ type: S.Literal('history'), takes: S.Array(Record), offset: S.Number, total: S.Number }),
  S.Struct({ type: S.Literal('take_audio'), path: S.String }),
  S.Struct({
    type: S.Literal('reprocessed'),
    take: Record,
    text: S.String,
    tierUsed: Cleanup,
    fallbackReason: optionalText,
  }),
])
export type Reply = typeof Reply.Type
export const Event = S.Union([
  ErrorFrame,
  S.Struct({ type: S.Literal('state_changed'), status: Status }),
  S.Struct({ type: S.Literal('mode_changed'), mode: DictationMode }),
  S.Struct({ type: S.Literal('audio_level'), level: S.Number, elapsedMs: S.Number }),
  S.Struct({ type: S.Literal('live_text'), text: S.String, stableWords: S.Number }),
  S.Struct({ type: S.Literal('announcement'), message: S.String, priority: S.String }),
  S.Struct({
    type: S.Literal('delivery_result'),
    ok: S.Boolean,
    evidence: optionalText,
    error: optionalText,
  }),
  S.Struct({
    type: S.Literal('pill_config'),
    theme: Theme,
    clickThrough: S.Boolean,
    screenShareExcluded: S.Boolean,
  }),
  S.Struct({
    type: S.Literal('final_transcript'),
    mode: DictationMode,
    backend: S.String,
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
  S.Struct({ type: S.Literals(['active_app', 'quitting']) }),
  S.Struct({ type: S.Literal('vad_state'), speechDetected: S.Boolean }),
])
export type Event = typeof Event.Type
export const Response = S.Union([
  S.Struct({ kind: S.Literal('reply'), v: S.Literal(1), id: S.String, reply: Reply }),
  S.Struct({ kind: S.Literal('event'), v: S.Literal(1), event: Event }),
])
