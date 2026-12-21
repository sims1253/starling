import { Effect, Schema } from 'effect'
import { Dictionary, type Intent, type Snapshot, type Tier } from './protocol.ts'
export function clean(raw: string, tier: Tier, words: Snapshot['words']) {
  if (tier === 'Raw') return raw
  let value = raw.trim().replace(/[ \t]+/g, ' ')
  if (tier === 'Enhanced') value = value.replace(/\b(um+|uh+)\b[, ]*/gi, '').replace(/\b(\w+) +\1\b/gi, '$1')
  for (const { word, replacement } of words) {
    if (value.length > 64000) return value
    const literal = word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
    value = value.replace(
      new RegExp('(?<![\\p{L}\\p{N}])' + literal + '(?![\\p{L}\\p{N}])', 'giu'),
      () => replacement || word,
    )
  }
  value = value.replace(/(^|[.!?]\s+|\n+)(\p{Ll})/gu, (_, prefix, letter) => prefix + letter.toUpperCase())
  return value && !/[.!?]$/.test(value) ? value + '.' : value
}

export function editor(initial: Snapshot, publish: (snapshot: Snapshot) => void, slowCleanup = false) {
  let state = initial
  type Draft = Snapshot['draft']
  const past: Draft[] = [],
    future: Draft[] = []
  function change(patch: Partial<Snapshot>) {
    state = { ...state, ...patch, undo: !!past.length, redo: !!future.length, revision: state.revision + 1 }
    // Push commits independently of receipts, including ones that arrive
    // after a disconnected client has already refreshed its snapshot.
    publish(state)
  }
  function revise(draft: Draft, patch: Partial<Snapshot> = {}) {
    past.push(state.draft)
    if (past.length > 100) past.shift()
    future.length = 0
    change({ draft, ...patch })
  }

  const edit = Effect.fn(function* (intent: Intent) {
    switch (intent._tag) {
      case 'Edit':
        if (intent.value !== state.draft.value)
          revise({ raw: intent.value, value: intent.value, tier: 'Raw' })
        return ''
      case 'Undo':
      case 'Redo': {
        const undo = intent._tag === 'Undo'
        const [from, to] = undo ? [past, future] : [future, past]
        const draft = from.pop()
        if (!draft) return 'No more revisions.'
        to.push(state.draft)
        change({ draft })
        return undo ? 'Edit undone.' : 'Edit restored.'
      }
      case 'Clean': {
        const raw = state.draft.raw
        let tier = intent.tier
        if (tier === 'Enhanced') {
          if (!state.installed.includes('cleanup')) tier = 'Polish'
          else
            tier = yield* Effect.sleep(slowCleanup ? 3000 : 180).pipe(
              Effect.as('Enhanced' as Tier),
              Effect.timeoutOrElse({ duration: 1200, orElse: () => Effect.succeed('Polish' as Tier) }),
            )
        }
        const value = clean(raw, tier, state.words)
        if (value.length > 64000) return 'Result too long. Draft preserved.'
        revise({ raw, value, tier })
        return tier === intent.tier
          ? tier + ' draft ready.'
          : 'Enhanced unavailable or timed out. Used Polish.'
      }
      case 'Deliver': {
        if (!state.draft.value.trim()) return 'Draft is empty.'
        if (intent.expected !== state.draft.value) return 'Draft changed. Review it before delivering.'
        change({ delivered: intent.expected })
        return 'Inserted into the sandbox only.'
      }

      default:
        return 'Command unavailable.'
    }
  })
  return { snapshot: () => state, change, revise, edit }
}

export function parseDictionary(json: string) {
  try {
    const words = Schema.decodeUnknownSync(Dictionary)(JSON.parse(json), {
      onExcessProperty: 'error',
    })
    if (
      words.some((w) => !w.word.trim()) ||
      new Set(words.map((w) => w.word.trim().toLowerCase())).size !== words.length
    )
      return 'Use unique, nonempty words.'
    return words.map((w) => ({ ...w, word: w.word.trim() }))
  } catch {
    return 'Invalid dictionary. Use the example format with up to 500 entries.'
  }
}
