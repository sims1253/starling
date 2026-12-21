import { Html } from '@effect/ui/html'
import { Button } from '@effect/ui-kit'
import { blank, Msg, pages, type State, WatchAudio } from './client.ts'
import {
  catalog,
  speech,
  tiers,
  type Intent,
  type Snapshot,
  type Take,
  type Mode,
  type Model,
} from './protocol.ts'
type H = Html.H<Msg>
export const heading = Html.ref('Heading', 'h1'),
  detail = Html.ref('Detail', 'h2'),
  sampleControl = Html.ref('SampleControl', 'button')
const paths = {
  History: 'M3 11a9 9 0 1 1 2 7M3 4v7h6m3-4v5l3 2',
  Scratchpad: 'M12 4H5a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h13a2 2 0 0 0 2-2v-7M9 15l1-4L19 2l3 3-9 9z',
  Modes: 'M3 6h4m4 0h10M3 18h10m4 0h4M7 3v6m10 6v6M3 12h8m4 0h6M13 9v6',
  Dictionary: 'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',
  Models: 'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  Diagnostics: 'M2 12h5l3-9 4 18 3-9h5',
  'Quick setup': 'M12 3a9 9 0 1 0 .1 0M8 12l3 3 5-6',
  Search: 'M10 3a7 7 0 1 0 .01 0M15 15l6 6',
  Copy: 'M9 9h11v12H9zM5 15H3V3h11v2',
  Play: 'M7 4v16l13-8z',
  Pause: 'M7 5h3v14H7zM15 5h3v14h-3z',
  Repeat: 'M21 5v6h-6M3 19v-6h6M4 9a8.5 8.5 0 0 1 16-1l1 3M3 13l1 3a8.5 8.5 0 0 0 16-1',
  Wave: 'M2 11v2m4-6v10m4-14v18m4-14v10m4-8v6m4-4v2',
}
function icon(h: H, name: keyof typeof paths) {
  return h.svg
    .attrs({
      viewBox: '0 0 24 24',
      fill: name === 'Play' || name === 'Pause' ? 'currentColor' : 'none',
      stroke: 'currentColor',
      'stroke-width': '1.7',
      'stroke-linecap': 'round',
      'stroke-linejoin': 'round',
      'aria-hidden': 'true',
    })
    .children(h.path.attr('d', paths[name]))
}
function button(h: H, label: string, onPress: Msg, style = '', disabled = false) {
  return Button(h, { props: { disabled }, onPress }).class(style).children(label)
}
function request(intent: Intent) {
  return Msg.Request({ intent })
}
function copy(h: H, value: string) {
  return Button(h, { onPress: request({ _tag: 'Copy', value }), props: { disabled: !value } })
    .class('copy')
    .children(icon(h, 'Copy'), 'Copy')
}
function choose(
  h: H,
  label: string,
  value: string,
  options: readonly (readonly [string, string])[],
  change: (v: string) => Msg,
) {
  return h.label.children(
    label,
    h.select
      .value(value)
      .on('change', (e) => change(e.value))
      .children(options.map(([v, title]) => h.option.attr('value', v).children(title))),
  )
}
function models(s: Snapshot) {
  return speech.filter((k) => s.installed.includes(k)).map((k) => [k, catalog[k][0]] as const)
}
const clock = (date: string) =>
  new Date(date).toLocaleTimeString('en-US', { hour: 'numeric', minute: '2-digit' })
const length = (n: number) => Math.floor(n / 60) + ':' + String(Math.floor(n % 60)).padStart(2, '0')
function day(date: string) {
  const d = new Date(date),
    now = new Date()
  if (d.toDateString() === now.toDateString()) return 'Today'
  now.setDate(now.getDate() - 1)
  return d.toDateString() === now.toDateString()
    ? 'Yesterday'
    : d.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' })
}

function player(h: H, m: State, t: Take) {
  if (!t.duration) return h.p('No audio for this sample.')
  return h.div.class('player').children(
    h.audio
      .attr('src', t.id + '.wav')
      .attr('preload', 'metadata')
      .onMount(WatchAudio({})),
    Button(h, { onPress: Msg.Control({ seek: null }) })
      .class('play')
      .attr('aria-label', m.playing ? 'Pause' : 'Play')
      .children(icon(h, m.playing ? 'Pause' : 'Play')),
    h.div.class('track').children(
      h.div.class('wave').children(
        h.svg.attrs({ viewBox: '0 0 448 100', preserveAspectRatio: 'none', 'aria-hidden': 'true' }).children(
          t.peaks.map((peak, i) => {
            const height = Math.max(6, peak)
            return h.rect.attrs({
              x: String(i * 4),
              y: String((100 - height) / 2),
              width: '2.7',
              height: String(height),
              rx: '1.35',
              fill: i / t.peaks.length < m.time / t.duration ? '#ad591a' : 'currentColor',
            })
          }),
        ),
        h.input
          .attrs({
            type: 'range',
            min: '0',
            max: String(t.duration),
            step: '0.1',
            'aria-label': 'Seek recording',
            'aria-valuetext': length(m.time) + ' of ' + length(t.duration),
          })
          .value(String(m.time))
          .on('input', (e) => Msg.Control({ seek: Number(e.value) })),
      ),
      h.div.class('times').children(h.span(length(m.time)), h.span(length(t.duration))),
    ),
  )
}
function reader(h: H, m: State, s: Snapshot, t: Take) {
  const index = m.version === -1 ? t.versions.length - 1 : m.version
  const version = t.versions[index]
  const text = version?.text ?? t.raw
  const mode = s.modes.find((x) => x.id === m.mode) ?? s.modes[0]
  const model = speech.find((k) => k === m.model && s.installed.includes(k)) ?? mode.model
  return h.article.class('reader').children(
    h.h2.ref(detail).attr('tabindex', '-1').children(t.title),
    h.div
      .class('meta')
      .children(
        day(t.date) + ' at ' + clock(t.date),
        h.span('·'),
        version?.mode ?? 'Original',
        h.span('·'),
        catalog[version?.model ?? t.versions[0].model][0],
      ),
    player(h, m, t),
    h.div.class('versions').children(
      h.div.class('row').children(
        button(h, 'Raw', Msg.ChooseVersion({ version: -2 }), 'tab').attr(
          'aria-pressed',
          !version ? 'true' : 'false',
        ),
        t.versions.map((v, i) =>
          button(h, v.tier + (i ? ' · v' + (i + 1) : ''), Msg.ChooseVersion({ version: i }), 'tab').attr(
            'aria-pressed',
            index === i ? 'true' : 'false',
          ),
        ),
      ),
      copy(h, text),
    ),
    h.p.class('transcript').children(text),
    h.div.class('process').children(
      h.div.class('fields').children(
        choose(
          h,
          'Mode',
          mode.id,
          s.modes.map((x) => [x.id, x.name]),
          (mode) => Msg.Route({ mode, model: s.modes.find((x) => x.id === mode)!.model }),
        ),
        choose(h, 'Model', model, models(s), (model) => Msg.Route({ mode: mode.id, model })),
        Button(h, {
          props: { disabled: !t.duration },
          onPress: request({ _tag: 'Process', id: t.id, mode: mode.id, model }),
        })
          .class('primary')
          .children(icon(h, 'Repeat'), 'Process again'),
      ),
    ),
  )
}

function history(h: H, m: State, s: Snapshot) {
  const query = m.search.trim().toLowerCase()
  const items = s.takes.filter((t) =>
    [t.title, t.raw, ...t.versions.map((v) => v.text)].some((x) => x.toLowerCase().includes(query)),
  )
  const current = items.find((t) => t.id === m.id) ?? items.find((t) => t.duration) ?? items[0]
  return h.div.class('history').children(
    h.div.class('shelf').children(
      h.h1.ref(heading).attr('tabindex', '-1').children('History'),
      h.div.class('search').children(
        icon(h, 'Search'),
        h.input
          .attrs({ type: 'search', placeholder: 'Search dictations', 'aria-label': 'Search dictations' })
          .value(m.search)
          .on('input', (e) => Msg.Search({ value: e.value })),
      ),
      h.span
        .class('sr')
        .attr('role', 'status')
        .children(items.length + ' dictations'),
      items.map((t, i) =>
        h.div.children(
          !i || day(items[i - 1].date) !== day(t.date) ? h.h2.class('date').children(day(t.date)) : null,
          Button(h, { onPress: Msg.Open({ id: t.id }) })
            .class('entry')
            .attr('aria-current', t === current ? 'true' : undefined)
            .children(
              h.span
                .class('times')
                .children(
                  clock(t.date),
                  h.span
                    .class('duration')
                    .children(icon(h, 'Wave'), t.duration ? length(t.duration) : 'No audio'),
                ),
              h.strong(t.title),
              h.span.class('preview').children(t.versions.at(-1)!.text.slice(0, 100)),
            ),
        ),
      ),
    ),
    current
      ? reader(h, m, s, current)
      : h.p.class('empty').children('No matching dictations. Try a shorter search.'),
  )
}
function stream(h: H, s: Snapshot, target: 'test' | 'scratch') {
  const active = s.recording === target
  return h.div
    .class('stream')
    .children(
      h.div
        .class('row')
        .children(
          button(
            h,
            active ? 'Stop and keep' : 'Start sample',
            request(active ? { _tag: 'Stop' } : { _tag: 'Start', target }),
            'primary',
          ).ref(sampleControl),
          active ? button(h, 'Discard', Msg.Discard()) : null,
        ),
      h.p
        .class('tail')
        .children(h.strong('Live tail '), active ? s.tail || 'Listening…' : 'No sample running'),
    )
}
function scratch(h: H, m: State, s: Snapshot) {
  const draft = m.pending ? m.typing : s.draft.value
  return h.div.children(
    h.p('Edit stable text while the sample streams. Stop to append the live tail to Raw.'),
    stream(h, s, 'scratch'),
    h.div
      .class('row')
      .children(
        tiers.map((tier) =>
          button(h, tier, request({ _tag: 'Clean', tier }), 'tab', !draft).attr(
            'aria-pressed',
            tier === s.draft.tier ? 'true' : 'false',
          ),
        ),
      ),
    h.label.children(
      'Stable draft',
      h.textarea
        .class('draft')
        .attr('maxlength', '64000')
        .value(draft)
        .on('input', (e) => request({ _tag: 'Edit', value: e.value }))
        .on(
          'keydown',
          (e) => {
            if ((e.ctrl || e.meta) && !e.composing && ['z', 'y'].includes(e.key.toLowerCase()))
              return request({ _tag: e.shift || e.key.toLowerCase() === 'y' ? 'Redo' : 'Undo' })
          },
          { preventDefault: true },
        ),
    ),
    h.div
      .class('row')
      .children(
        button(h, 'Undo', request({ _tag: 'Undo' }), '', !s.undo),
        button(h, 'Redo', request({ _tag: 'Redo' }), '', !s.redo),
        copy(h, draft),
        button(h, 'Deliver', request({ _tag: 'Deliver', expected: draft }), 'primary', !draft.trim()),
      ),
    h.p(
      'Polish fixes spacing and punctuation. Enhanced also removes fillers. Editing starts a new Raw revision.',
    ),
    h.label.children(
      'Sandbox destination',
      h.textarea.attrs({ readonly: '', placeholder: 'Deliver inserts here only.' }).value(s.delivered),
    ),
  )
}
function modes(h: H, m: State, s: Snapshot) {
  const form = s.installed.includes(m.form.model) ? m.form : { ...m.form, model: s.modes[0].model }
  const edit = (patch: Partial<Mode>) => Msg.Form({ form: { ...form, ...patch } })
  const field = (key: 'name' | 'hotkey' | 'appId' | 'windowTitle', label: string) =>
    h.label.children(
      label,
      h.input
        .attr('maxlength', '128')
        .value(form[key])
        .on('input', (e) => edit({ [key]: e.value })),
    )
  return h.div.children(
    h.p('Choose a saved mode or create one for a different workflow. Hotkeys are simulated.'),
    h.div
      .class('row')
      .children(
        [...s.modes, blank].map((x) =>
          button(h, x.name || 'New mode', Msg.Form({ form: x }), 'tab').attr(
            'aria-pressed',
            x.id === form.id ? 'true' : 'false',
          ),
        ),
      ),
    h.div.class('grid').children(
      field('name', 'Mode name'),
      field('hotkey', 'Hotkey'),
      choose(h, 'Model', form.model, models(s), (model) => edit({ model: model as Mode['model'] })),
      choose(
        h,
        'Cleanup',
        form.tier,
        tiers.map((x) => [x, x]),
        (tier) => edit({ tier: tier as Mode['tier'] }),
      ),
    ),
    h.h2('App rules'),
    h.p('Optional metadata only. Starling never needs a screenshot.'),
    h.div.class('grid').children(field('appId', 'App ID'), field('windowTitle', 'Window title')),
    button(h, 'Save mode', request({ _tag: 'SaveMode', mode: form }), 'primary'),
  )
}
function dictionary(h: H, m: State, s: Snapshot) {
  return h.div.children(
    h.p(
      'Paste a JSON array to replace the dictionary. Leave replacement empty to preserve the spelling you entered.',
    ),
    h.pre('[{"word":"star ling","replacement":"Starling"},\n {"word":"Mira","replacement":""}]'),
    h.label.children(
      'Vocabulary JSON',
      h.textarea
        .attr('maxlength', '64000')
        .value(m.json)
        .on('input', (e) => Msg.Json({ value: e.value })),
    ),
    button(h, 'Import JSON', request({ _tag: 'Import', json: m.json }), 'primary'),
    h.h2('Current vocabulary'),
    s.words.length
      ? h.ul.children(s.words.map((w) => h.li(w.word + (w.replacement ? ' → ' + w.replacement : ''))))
      : h.p('No entries yet.'),
  )
}
function manager(h: H, s: Snapshot) {
  return h.div.children(
    h.p('Installations are simulated for this session. No model files are downloaded.'),
    (Object.keys(catalog) as Model[]).map((model) => {
      const [name, description] = catalog[model],
        enabled = !s.installed.includes(model)
      return h.div
        .class('line')
        .children(
          h.div(h.strong(name), h.div(description)),
          button(h, enabled ? 'Install' : 'Remove', request({ _tag: 'Install', model, enabled })).attr(
            'aria-label',
            (enabled ? 'Install ' : 'Remove ') + name,
          ),
        )
    }),
    backend(h, s),
  )
}
function backend(h: H, s: Snapshot) {
  return h.div.children(
    h.h2('Rust · cubecl'),
    h.p(s.backend ?? 'No backend connected. CUDA, Metal, Vulkan, ROCm and CPU availability is unknown.'),
  )
}
function mic(h: H, m: State) {
  return h.div.children(
    h.div
      .class('row')
      .children(
        button(h, m.mic ? 'Stop check' : 'Check microphone', Msg.Mic()),
        h.meter.attrs({ min: '0', max: '100', value: String(m.level), 'aria-label': 'Microphone level' }),
      ),
    h.p.attr('role', 'status').children(m.permission),
  )
}
function announce(h: H, m: State) {
  return button(
    h,
    'Test announcement',
    Msg.Announce({
      notice:
        m.notice === 'Starling announcement test.'
          ? 'Starling second announcement test.'
          : 'Starling announcement test.',
    }),
  )
}
function diagnostics(h: H, m: State, s: Snapshot) {
  return h.div.children(
    h.h2('Microphone'),
    mic(h, m),
    h.h2('Desktop integration'),
    [
      ['Compositor', s.compositor],
      ['Portal', s.portal],
      ['Paste backend', s.paste],
    ].map(([key, v]) => h.div.class('line').children(h.strong(key), v)),
    backend(h, s),
    announce(h, m),
  )
}
function setup(h: H, m: State, s: Snapshot) {
  return h.div.children(
    h.p('A one-minute check. Only the signal meter uses your microphone. Speech recognition is simulated.'),
    h.h2('1. Say a few words'),
    mic(h, m),
    h.h2('2. Try live text'),
    stream(h, s, 'test'),
    h.div.class('row').children(h.strong(s.test || 'Stop the sample to keep the text.'), copy(h, s.test)),
    h.h2('3. Paste and listen'),
    h.label.children(
      'Paste the copied text here',
      h.input
        .attr('maxlength', '64000')
        .value(m.paste)
        .on('input', (e) => Msg.Paste({ value: e.value })),
    ),
    h.p
      .attr('role', 'status')
      .children(
        s.test && m.paste === s.test
          ? 'Text matches. In-app insertion verified.'
          : m.paste
            ? 'Text does not match the sample.'
            : 'Use Ctrl+V or Command+V.',
      ),
    announce(h, m),
  )
}
export function view(h: H, m: State) {
  const s = m.data
  const live =
    m.focused &&
    s?.recording &&
    ((m.page === 'Scratchpad' && s.recording === 'scratch') ||
      (m.page === 'Quick setup' && s.recording === 'test'))
  const content = () => {
    if (!s) return h.p('Connecting to Starling…')
    switch (m.page) {
      case 'History':
        return history(h, m, s)
      case 'Scratchpad':
        return scratch(h, m, s)
      case 'Modes':
        return modes(h, m, s)
      case 'Dictionary':
        return dictionary(h, m, s)
      case 'Models':
        return manager(h, s)
      case 'Diagnostics':
        return diagnostics(h, m, s)
      case 'Quick setup':
        return setup(h, m, s)
    }
  }
  return h.div.class('shell').children(
    h.nav.attr('aria-label', 'Main').children(
      h.div.class('brand').children(h.img.attrs({ src: 'bird.webp', alt: '' }), 'Starling'),
      pages.map((page) =>
        Button(h, { onPress: Msg.Page({ page }) })
          .attr('aria-current', m.page === page ? 'page' : undefined)
          .children(icon(h, page), page),
      ),
      h.div.class('status').children(h.span(), s ? 'Mock daemon' : 'Reconnecting'),
    ),
    h.main.children(
      m.page === 'History'
        ? content()
        : h.div.class('sheet').children(h.h1.ref(heading).attr('tabindex', '-1').children(m.page), content()),
    ),
    h.div
      .class('notice')
      .attrs({ role: 'status', 'aria-live': 'polite', 'aria-atomic': 'true' })
      .children(m.notice),
    h.div
      .class('sr live-tail')
      .attrs({ 'aria-live': 'polite', 'aria-atomic': 'true' })
      .children(live && s.tail ? 'Live tail. ' + s.tail : ''),
  )
}
