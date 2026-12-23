import { Component, Subscription } from '@effect/ui'
import { BrowserHost, Html, HtmlCommand, HtmlSubscription } from '@effect/ui/html'
import { Effect, Layer, Stream } from 'effect'
import { blank, connection, Control, microphone, Msg, projections, Send, State } from './client.ts'
import { view, heading, detail, sampleControl } from './views.ts'

const DesktopApp = Html.component({ name: 'DesktopApp', model: State, message: Msg }).make({
  init: () => ({
    data: null,
    page: 'History',
    id: '',
    search: '',
    version: -1,
    mode: 'everyday',
    model: 'nano',
    form: blank,
    json: '',
    notice: '',
    noticeId: 0,
    refresh: 0,
    pending: 0,
    typing: '',
    time: 0,
    playing: false,
    mic: false,
    capturing: false,
    permission: 'Not tested',
    level: 0,
    paste: '',
    focused: document.hasFocus(),
  }),
  subscriptions: ({ model }) => [
    Subscription.make('snapshot', model.refresh, () => projections),
    model.notice !== '' &&
      Subscription.make('clear', model.noticeId, (id) =>
        Stream.fromEffect(Effect.sleep(5000).pipe(Effect.as(Msg.Expired({ id })))),
      ),
    model.mic && Subscription.make('mic', microphone),
    HtmlSubscription.onWindow('focus', Msg.Focus({ focused: true })),
    HtmlSubscription.onWindow('blur', Msg.Focus({ focused: false })),
  ],
  update: {
    Project: ($, { data }) =>
      data && $.model.data && data.revision < $.model.data.revision ? $.model : $.evolve({ data }),
    Page: ($, { page }) => {
      if (page === $.model.page) return $.run(HtmlCommand.focus(heading, () => Component.noop))
      const step = $.evolve({
        page,
        notice: '',
        time: 0,
        playing: false,
        mic: false,
        capturing: false,
        permission: $.model.mic ? 'Check stopped' : $.model.permission,
      }).run(HtmlCommand.focus(heading, () => Component.noop))
      const resident = $.model.data?.resident
      const cancel = Send.make({ intent: { _tag: 'Cancel' } })
      if (!resident)
        return $.model.page === 'Scratchpad' || $.model.page === 'Quick setup' ? step.run(cancel) : step
      // A test recording is only visible on its own page. Never leave it running.
      const left = resident.status?.stagedTarget === 'test' ? step.run(cancel) : step
      if (page === 'Diagnostics' && resident.status) return left.run(Send.make({ intent: { _tag: 'Check' } }))
      if (page === 'Models' && resident.status && !resident.computeDevices)
        return left.run(Send.make({ intent: { _tag: 'ComputeDevices' } }))
      if (page === 'Settings' && resident.status) {
        const withMics = left.run(Send.make({ intent: { _tag: 'Microphones' } }))
        return resident.computeDevices
          ? withMics
          : withMics.run(Send.make({ intent: { _tag: 'ComputeDevices' } }))
      }
      return left
    },
    Focus: ($, { focused }) => $.evolve({ focused }),
    Search: ($, { value }) => $.evolve({ search: value, id: '', version: -1 }),
    Open: ($, { id }) =>
      $.evolve({ id, version: -1, notice: '' }).run(HtmlCommand.focus(detail, () => Component.noop)),
    ChooseVersion: ($, { version }) => $.evolve({ version }),
    Route: ($, { model, mode }) => $.evolve({ model, mode }),
    Form: ($, { form }) => $.evolve({ form, notice: '' }),
    Json: ($, { value }) => $.evolve({ json: value }),
    Discard: ($) =>
      $.run(HtmlCommand.focus(sampleControl, () => Component.noop)).run(
        Send.make({ intent: { _tag: 'Cancel' } }),
      ),
    Capture: ($, { on }) => $.evolve({ capturing: on }),
    Request: ($, { intent }) =>
      $.evolve({
        capturing: false,
        notice: intent._tag === 'Clean' ? 'Preparing draft…' : '',
        noticeId: $.model.noticeId + 1,
        version: intent._tag === 'Process' || intent._tag === 'Reprocess' ? -1 : $.model.version,
        ...(intent._tag === 'Edit' ? { typing: intent.value, pending: $.model.pending + 1 } : {}),
      }).run(Send.make({ intent })),
    Result: ($, { notice, edit, data, created }) =>
      $.evolve({
        // Adopt the assigned ID without replacing edits made while saving.
        form:
          created && !$.model.form.id && $.model.form.name === created.name
            ? { ...$.model.form, id: created.id }
            : $.model.form,
        notice,
        noticeId: $.model.noticeId + 1,
        // A missing receipt leaves the outcome unknown. Restart the read
        // subscription for a fresh snapshot without resending the mutation.
        refresh: data === null ? $.model.refresh + 1 : $.model.refresh,
        data: data && data.revision >= ($.model.data?.revision ?? 0) ? data : $.model.data,
        pending: $.model.pending - Number(edit),
      }),
    Announce: ($, { notice }) => $.evolve({ notice, noticeId: $.model.noticeId + 1 }),
    Expired: ($, { id }) => (id === $.model.noticeId ? $.evolve({ notice: '' }) : $.model),
    Playback: ($, { time, playing }) => $.evolve({ time, playing }),
    Control: ($, { seek }) => $.run(Control.make({ seek })),
    Mic: ($) =>
      $.evolve({
        mic: !$.model.mic,
        permission: $.model.mic ? 'Check stopped' : 'Waiting for permission',
        level: 0,
      }),
    Reading: ($, { level, permission, done }) => $.evolve({ level, permission, mic: !done }),
    Paste: ($, { value }) => $.evolve({ paste: value }),
  },
  view,
})
const app = BrowserHost.mount(DesktopApp, {}, document.getElementById('app')!)
app.pipe(Layer.provide(Send.layer), Layer.provide(connection), Layer.launch, Effect.runFork)
