import { Schema as S } from 'effect'
import { Resident, Cleanup, DictationMode, Dictionary, Theme, type Failure } from './wire.ts'
export { Dictionary }

const short = S.String.check(S.isMaxLength(128))
const text = S.String.check(S.isMaxLength(64000))
export const tiers = ['Raw', 'Polish', 'Enhanced'] as const
const Tier = S.Literals(tiers)
export type Tier = typeof Tier.Type
export const catalog = {
  nano: ['Cohere 2.0-nano 450M', 'Light · everyday dictation'],
  cohere: ['Cohere 2.0 2B', 'Heavy · detailed recordings'],
  phonon: ['Phonon-2.5', 'Streaming fallback'],
  parakeet: ['Parakeet TDT', 'Streaming fallback'],
  cleanup: ['Local cleanup', 'Optional · Enhanced drafts'],
} as const
export const speech = ['nano', 'cohere', 'phonon', 'parakeet'] as const
const Speech = S.Literals(speech)
const Model = S.Literals([...speech, 'cleanup'])
export type Model = typeof Model.Type
export const Mode = S.Struct({
  id: short,
  name: short,
  hotkey: short,
  model: Speech,
  tier: Tier,
  appId: short,
  windowTitle: short,
})
export type Mode = typeof Mode.Type
const Version = S.Struct({ text: S.String, model: Speech, mode: short, tier: Tier })
export const Take = S.Struct({
  id: short,
  title: short,
  date: S.String,
  raw: S.String,
  versions: S.Array(Version),
  duration: S.Number,
  peaks: S.Array(S.Number),
})
export type Take = typeof Take.Type
export const Snapshot = S.Struct({
  revision: S.Number,
  resident: S.optionalKey(Resident),
  takes: S.Array(Take),
  modes: S.Array(Mode),
  installed: S.Array(Model),
  words: Dictionary,
  draft: S.Struct({ raw: text, value: text, tier: Tier }),
  undo: S.Boolean,
  redo: S.Boolean,
  tail: S.String,
  recording: S.NullOr(S.Literals(['scratch', 'test'])),
  test: text,
  delivered: text,
  backend: S.NullOr(S.Literals(['CUDA', 'Metal', 'Vulkan', 'ROCm', 'CPU'])),
  compositor: S.String,
  portal: S.String,
  paste: S.String,
  /** Tag of a newer nightly, when there is one. */
  update: S.NullOr(S.String),
})
export type Snapshot = typeof Snapshot.Type

// UI intents are private to the bridge. Only the host adapter creates v1 frames.
export const Intent = S.TaggedUnion({
  Check: {},
  PasteLast: {},
  Pill: { enabled: S.Boolean, theme: Theme },
  Cleanup: { tier: Cleanup },
  Dictation: { mode: DictationMode },
  Language: { language: S.NullOr(short) },
  Retention: { days: S.NullOr(S.Int.check(S.isGreaterThan(0))) },
  StartAtLogin: { enabled: S.Boolean },
  DeleteTake: { captureId: short },
  OpenUpdate: {},
  Hotkey: { hotkey: short },
  // The desktop's own dialog, where a Wayland desktop owns the keys.
  DesktopHotkey: {},
  Microphone: { device: S.NullOr(S.String.check(S.isMaxLength(1024))) },
  Microphones: {},
  Backend: { backend: short },
  ComputeDevices: {},
  // Main opens the folder dialog, so the renderer never names a path.
  ExportFolder: { enabled: S.Boolean },
  Register: { modelId: short, directory: S.Boolean },
  Catalog: {
    action: S.Literals(['select_model', 'install_model', 'cancel_download', 'delete_model']),
    modelId: short,
  },
  Load: { enabled: S.Boolean },
  History: { direction: S.Literals(['newer', 'older']) },
  Reprocess: { captureId: short, modelId: short },
  Process: { id: short, mode: short, model: Speech },
  Edit: { value: text },
  Clean: { tier: Tier },
  Undo: {},
  Redo: {},
  Start: { target: S.Literals(['scratch', 'test']) },
  Stop: {},
  Cancel: {},
  SaveMode: { mode: Mode },
  Import: { json: text },
  Install: { model: Model, enabled: S.Boolean },
  Deliver: { expected: text },
  Copy: { value: S.String.check(S.isMaxLength(128000)) },
})
export type Intent = typeof Intent.Type
export interface Bridge {
  snapshot(): Promise<Snapshot>
  send(
    intent: Intent,
  ): Promise<{ notice: string; data: Snapshot; savedModeId?: string; error?: typeof Failure.Type }>
  subscribe(listener: (snapshot: Snapshot | null) => void): () => void
}
declare global {
  interface Window {
    starling: Bridge
  }
}
