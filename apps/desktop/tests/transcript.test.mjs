import assert from 'node:assert/strict'
import { once } from 'node:events'
import { copyFileSync, existsSync, mkdtempSync, rmSync } from 'node:fs'
import { createServer } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import { _electron } from 'playwright'
import axe from 'axe-core'

function frame(value) {
  const body = Buffer.from(JSON.stringify({ v: 1, ...value }))
  const header = Buffer.alloc(4)
  header.writeUInt32BE(body.length)
  return Buffer.concat([header, body])
}

// Deterministic capture and inference frames without a microphone or weights.
test(
  'staged speech, history revisions and catalog through the live bridge',
  { timeout: 30000 },
  async (t) => {
    const dir = mkdtempSync(join(tmpdir(), 'st-'))
    const path =
      process.platform === 'win32'
        ? '\\\\.\\pipe\\starling-fixture-' + process.pid
        : join(dir, 'fixture.sock')
    const status = {
      protocolVersion: 1,
      pid: 1,
      phase: 'idle',
      mode: 'Clean',
      activeTake: null,
      elapsedMs: 0,
      livePreview: '',
      stableWords: 0,
      lastDictationAvailable: false,
      pillPlacement: 'headless',
      pillPlacementReason: null,
      shortcutBackend: 'portal',
      hotkey: '',
      hotkeyError: 'No key is assigned yet.',
      inputDevice: null,
      audioExportDir: null,
      language: 'en',
      audioRetentionDays: null,
      startAtLogin: false,
      toggleCommand: '/opt/starling --toggle',
      a11yBackend: 'Orca',
      a11yAvailable: true,
      audioAttached: true,
      allowUnverified: false,
      pillEnabled: true,
      pillTheme: 'dark',
      stagedTarget: null,
      backendPreference: 'auto',
      engineBackend: 'cpu-simd',
      engineDevice: null,
      vadBackend: 'silero-vad',
      cleanupTier: 'polish',
      activeModelId: 'cohere2-nano',
      modelLoaded: false,
    }
    const model = {
      id: 'cohere2-nano',
      label: 'Cohere 2.0-nano 450M',
      family: 'cohere2',
      note: 'Speech',
      install: { state: 'installed' },
      active: true,
      loaded: false,
      downloadAvailable: false,
      sizeBytes: null,
      diskBytes: 1_800_000_000,
      languages: ['de', 'en'],
      recommended: false,
    }
    const catalog = [
      model,
      { ...model, id: 'another-asr', family: 'other', label: 'Other speech model', active: false },
      { ...model, id: 'vad', family: 'silero-vad', label: 'Voice detector', active: false },
    ]
    const version = {
      text: 'First draft.',
      modelId: model.id,
      mode: 'Clean',
      tier: 'polish',
      fallbackReason: null,
    }
    const take = {
      id: 'abc',
      createdUtc: '2026-01-02T03:04:05Z',
      durationMs: 7000,
      status: 'complete',
      audioFormat: 'flac',
      rawText: 'first draft',
      problems: [],
      peaks: Array.from({ length: 48 }, (_, i) => (i % 5) / 50),
      versions: [version],
    }
    const wav = join(dir, 'take.wav')
    let deleted = false
    let subscriber,
      attempts = 0
    const push = (...events) =>
      subscriber.write(Buffer.concat(events.map((event) => frame({ kind: 'event', event }))))
    const update = (patch) => push({ type: 'state_changed', status: Object.assign(status, patch) })
    const server = createServer((socket) => {
      let bytes = Buffer.alloc(0)
      socket.on('data', (chunk) => {
        bytes = Buffer.concat([bytes, chunk])
        if (bytes.length < 4 || bytes.length < bytes.readUInt32BE() + 4) return
        const { id, command, v } = JSON.parse(bytes.subarray(4))
        assert.equal(v, 1)
        const reply = (reply) => socket.end(frame({ kind: 'reply', id, reply }))
        switch (command.type) {
          case 'subscribe': {
            if (++attempts === 1) return socket.end(Buffer.from([0, 4, 0, 1]))
            subscriber = socket
            const ack = frame({ kind: 'reply', id, reply: { type: 'subscribed', protocol: 1, status } })
            socket.write(ack.subarray(0, 2))
            return socket.write(ack.subarray(2))
          }
          case 'get_dictionary':
            return reply({ type: 'dictionary', entries: [] })
          case 'load_model':
            model.loaded = true
            update({ engineBackend: 'cubecl-vulkan', modelLoaded: true })
            return reply({
              type: 'models',
              models: catalog,
              activeBackend: 'cubecl-vulkan',
              activeDevice: null,
              modelLoaded: true,
              activeModelId: model.id,
            })
          case 'list_models':
            return reply({
              type: 'models',
              models: catalog,
              activeBackend: status.engineBackend,
              activeDevice: null,
              modelLoaded: model.loaded,
              activeModelId: model.id,
            })
          case 'list_history':
            // The resident byte budget can end a page before the requested limit.
            assert.ok(command.offset < 3)
            return reply({
              type: 'history',
              total: deleted ? 0 : 3,
              offset: command.offset,
              takes: deleted
                ? []
                : [
                    command.offset === 0
                      ? take
                      : {
                          ...take,
                          id: String(command.offset),
                          rawText: 'Older take ' + command.offset,
                          versions: [],
                        },
                  ],
            })
          case 'configure_hotkey':
            update({ hotkey: 'Meta+D', hotkeyError: null })
            return reply({ type: 'status', status })
          case 'get_take_audio':
            assert.equal(command.captureId, take.id)
            copyFileSync('../../tests/fixtures/2086-149220-0033.wav', wav)
            return reply({ type: 'take_audio', path: wav })
          case 'delete_take':
            deleted = true
            push({ type: 'history_updated', captureId: take.id, action: 'deleted' })
            return reply({ type: 'ack', ok: true, message: 'deleted take' })
          case 'set_language':
            update({ language: command.language })
            return reply({ type: 'status', status })
          case 'set_audio_retention':
            update({ audioRetentionDays: command.days })
            return reply({ type: 'status', status })
          case 'list_input_devices':
            return reply({ type: 'input_devices', devices: [] })
          case 'list_compute_devices':
            return reply({
              type: 'compute_devices',
              devices: [
                {
                  id: 'cubecl-wgpu:discrete:0',
                  label: 'Test GPU (Discrete GPU)',
                  backend: 'cubecl-wgpu',
                  kind: 'discrete_gpu',
                },
                {
                  id: 'cpu-simd',
                  label: 'CPU (Test)',
                  backend: 'cpu-simd',
                  kind: 'cpu',
                },
              ],
            })
          case 'set_backend':
            update({ backendPreference: command.backend })
            return reply({ type: 'status', status })
          case 'reprocess_take':
            assert.deepEqual(command, {
              type: 'reprocess_take',
              captureId: take.id,
              modelId: model.id,
              mode: 'Clean',
              tier: 'polish',
            })
            take.versions.push({ ...version, text: 'Revised draft.' })
            return reply({
              type: 'reprocessed',
              take,
              text: 'Revised draft.',
              tierUsed: 'polish',
              fallbackReason: null,
            })
          case 'start_staged':
            update({ phase: 'listening', activeTake: 1, stagedTarget: command.target })
            push(
              { type: 'audio_level', level: 0.4, elapsedMs: 100 },
              { type: 'live_text', text: 'Ça va', stableWords: 1 },
            )
            return reply({ type: 'status', status })
          case 'stop':
            push(
              {
                type: 'cleanup_result',
                captureId: take.id,
                requestedTier: 'polish',
                usedTier: 'polish',
                fallbackReason: null,
              },
              {
                type: 'final_transcript',
                mode: status.mode,
                backend: status.engineBackend,
                stagedTarget: status.stagedTarget,
                text: 'Ça va ?',
                rawText: 'ça va',
                tierUsed: 'polish',
                fallbackReason: null,
              },
            )
            update({ phase: 'idle', activeTake: null, stagedTarget: null })
            return reply({ type: 'status', status })
          default:
            assert.fail('Unexpected command ' + command.type)
        }
      })
    })
    server.listen(path)
    await once(server, 'listening')
    t.after(() => {
      subscriber?.destroy()
      server.close()
      rmSync(dir, { recursive: true, force: true })
    })
    const app = await _electron.launch({
      args: ['.', '--ozone-platform=x11', '--user-data-dir=' + join(dir, 'electron')],
      env: { ...process.env, STARLING_SOCKET: path, STARLING_MOCK: '0', STARLING_AUTOSTART: '0' },
    })
    const electron = app.process()
    try {
      const page = await app.firstWindow()
      page.setDefaultTimeout(5000)
      const click = (name) => page.getByRole('button', { name, exact: true }).click()
      await click('Older')
      await page.locator('.transcript').filter({ hasText: 'Older take 1' }).waitFor()
      await click('Older')
      await page.locator('.transcript').filter({ hasText: 'Older take 2' }).waitFor()
      await click('Newer')
      await page.locator('.transcript').filter({ hasText: 'Older take 1' }).waitFor()
      await click('Newer')
      await page.locator('.transcript').filter({ hasText: 'First draft.' }).waitFor()
      await click('Process again')
      await page.locator('.transcript').filter({ hasText: 'Revised draft.' }).waitFor()
      await click('Raw')
      assert.equal(await page.locator('.transcript').innerText(), 'first draft')
      await click('Play')
      await page.waitForFunction(() => document.querySelector('audio').currentTime > 0.2)
      assert.ok(!existsSync(wav), 'the temporary recording must not stay behind')
      await click('Pause')
      const slider = page.getByRole('slider')
      await slider.fill('5')
      await page.waitForFunction(() => {
        const audio = document.querySelector('audio')
        return audio.currentTime === 5 && !audio.seeking && audio.readyState >= 2
      })
      assert.equal(await slider.inputValue(), '5')
      await page.evaluate(axe.source)
      assert.deepEqual(
        await page.evaluate(async () => (await window.axe.run(document)).violations.map((v) => v.id)),
        [],
      )
      await click('Models')
      await page.getByText('cpu-simd').waitFor()
      await page.getByRole('button', { name: 'Select Other speech model' }).waitFor()
      assert.equal(await page.getByRole('button', { name: 'Select Voice detector' }).count(), 0)
      await click('Load')
      await page.getByText('cubecl-vulkan').waitFor()
      await page.getByRole('button', { name: 'Unload' }).waitFor()
      // The desktop owns the shortcut on Wayland, so there is no recorder.
      await page.getByText('installed · 1.8 GB on disk · selected').waitFor()
      await click('Settings')
      const answer = (response) =>
        app.evaluate(({ dialog }, response) => {
          dialog.showMessageBox = async () => ({ response })
        }, response)
      const retention = page.getByLabel('Delete audio from History')
      await answer(0)
      await retention.selectOption('30')
      await page.locator('.notice').filter({ hasText: 'Nothing was deleted.' }).waitFor()
      assert.equal(status.audioRetentionDays, null)
      await answer(1)
      await retention.selectOption('90')
      await page.locator('.notice').filter({ hasText: 'Recording cleanup updated.' }).waitFor()
      assert.equal(status.audioRetentionDays, 90)
      const spoken = page.getByLabel('I speak')
      assert.deepEqual(await spoken.locator('option').allInnerTexts(), [
        'Detect automatically',
        'English',
        'German',
      ])
      await spoken.selectOption('de')
      await page.locator('.notice').filter({ hasText: 'Language updated.' }).waitFor()
      assert.equal(status.language, 'de')
      const compute = page.getByLabel('Run inference on')
      assert.deepEqual(await compute.locator('option').allInnerTexts(), [
        'Automatic (prefer GPU)',
        'Test GPU (Discrete GPU)',
        'CPU (Test)',
      ])
      await compute.selectOption('cpu-simd')
      await page.locator('.notice').filter({ hasText: 'Inference device updated.' }).waitFor()
      assert.equal(status.backendPreference, 'cpu-simd')
      push({ type: 'error', code: 'microphone_silent', message: 'No sound at all.' })
      await page.getByRole('alert').filter({ hasText: 'No sound at all.' }).waitFor()
      await page.getByText('Not active. No key is assigned yet.').waitFor()
      await click('Set up shortcut')
      await page.locator('kbd').filter({ hasText: 'Meta + D' }).waitFor()
      await page.getByRole('button', { name: 'Change shortcut', exact: true }).waitFor()
      await click('Scratchpad')
      await page.getByLabel('Stable draft').fill('Before')
      await click('Start recording')
      await page.getByRole('alert').waitFor({ state: 'detached' })
      await page.locator('.live-tail').filter({ hasText: 'Ça va' }).waitFor({ state: 'attached' })
      await click('Stop and keep')
      await page.waitForFunction(() => document.querySelector('.draft').value === 'Before Ça va ?')
      await click('Quick setup')
      await click('Start recording')
      await click('Stop and keep')
      await page.getByText('Ça va ?', { exact: true }).waitFor()
      assert.equal((await page.evaluate(() => window.starling.snapshot())).draft.value, 'Before Ça va ?')
      assert.equal(attempts, 2)
      await click('History')
      await click('Delete recording')
      await page.getByRole('heading', { name: 'No dictations yet' }).waitFor()
      const quit = once(electron, 'exit')
      push({ type: 'quitting' })
      assert.equal((await quit)[0], 0)
    } finally {
      if (electron.exitCode === null) await app.close()
    }
  },
)
