import assert from 'node:assert/strict'
import { once } from 'node:events'
import { mkdtempSync, rmSync } from 'node:fs'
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
      shortcutBackend: 'x11',
      a11yBackend: 'Orca',
      a11yAvailable: true,
      audioAttached: true,
      allowUnverified: false,
      pillEnabled: true,
      pillTheme: 'dark',
      stagedTarget: null,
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
      durationMs: 1000,
      status: 'complete',
      audioFormat: 'flac',
      rawText: 'first draft',
      problems: [],
      versions: [version],
    }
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
              total: 3,
              offset: command.offset,
              takes: [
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
      await click('Scratchpad')
      await page.getByLabel('Stable draft').fill('Before')
      await click('Start recording')
      await page.locator('.live-tail').filter({ hasText: 'Ça va' }).waitFor({ state: 'attached' })
      await click('Stop and keep')
      await page.waitForFunction(() => document.querySelector('.draft').value === 'Before Ça va ?')
      await click('Quick setup')
      await click('Start recording')
      await click('Stop and keep')
      await page.getByText('Ça va ?', { exact: true }).waitFor()
      assert.equal((await page.evaluate(() => window.starling.snapshot())).draft.value, 'Before Ça va ?')
      assert.equal(attempts, 2)
    } finally {
      await app.close()
    }
  },
)
