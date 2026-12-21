import assert from 'node:assert/strict'
import { execFileSync, spawn } from 'node:child_process'
import { once } from 'node:events'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { test } from 'node:test'
import contract from '../../../packages/contracts/resident-ipc/resident-ipc.schema.json' with { type: 'json' }
import axe from 'axe-core'
import { _electron } from 'playwright'

const workspace = '../desktop-gpui'
const target = JSON.parse(
  execFileSync('cargo', ['metadata', '--no-deps', '--format-version', '1'], { cwd: workspace }),
).target_directory
const bin = join(target, 'debug', 'starling')
const daemon = bin + 'd'
const extended = execFileSync(daemon, ['--help'], { encoding: 'utf8' }).includes('--data-dir')

test('starlingd exports the committed Resident IPC schema', () => {
  const exported = execFileSync(daemon, ['--export-schema'], { encoding: 'utf8' })
  assert.deepEqual(JSON.parse(exported), contract)
})

test(
  'Electron subscribes, controls starlingd, resyncs on owner change and exits independently',
  { timeout: 60000 },
  async (t) => {
    const dir = mkdtempSync(join(tmpdir(), 'st-'))
    const socket =
      process.platform === 'win32' ? '\\\\.\\pipe\\starling-test-' + process.pid : join(dir, 'live.sock')
    const env = {
      ...process.env,
      STARLING_MOCK: '0',
      STARLING_AUTOSTART: '0',
      STARLING_SOCKET: socket,
      XDG_DATA_HOME: dir,
    }
    const cli = (...args) =>
      execFileSync(bin, ['--socket', socket, ...args], { env, encoding: 'utf8', timeout: 6000 })
    const status = () => JSON.parse(cli('status', '--json'))
    let child
    async function start(mode) {
      child = spawn(
        daemon,
        [
          '--socket',
          socket,
          '--mode',
          mode,
          '--no-pill',
          '--preview-lifecycle',
          ...(extended ? ['--data-dir', dir, '--no-hotkeys'] : []),
        ],
        { env },
      )
      const exited = once(child, 'exit')
      await Promise.race([
        (async () => {
          for await (const data of child.stderr) if (data.toString().includes('listening on')) return
        })(),
        exited.then(() => assert.fail('starlingd exited during startup')),
      ])
    }
    async function stop() {
      if (child?.exitCode === null) {
        const exited = once(child, 'exit')
        try {
          cli('shutdown')
        } catch {
          child.kill()
        }
        await exited
      }
    }
    t.after(async () => {
      await stop()
      rmSync(dir, { recursive: true, force: true })
    })
    await start('Initial')
    const app = await _electron.launch({
      args: ['.', '--ozone-platform=x11', '--user-data-dir=' + join(dir, 'electron')],
      env,
    })
    // Playwright drops the application dispatcher on close. Keep the OS handle.
    const electron = app.process()
    try {
      const page = await app.firstWindow()
      page.setDefaultTimeout(8000)
      const button = (name) => page.getByRole('button', { name, exact: true })
      const snapshot = () => page.evaluate(() => window.starling.snapshot())
      const wait = (text) => page.getByText(text, { exact: true }).first().waitFor()
      await wait('starlingd · idle')
      assert.equal((await snapshot()).resident.status.pid, child.pid)
      await page.evaluate(axe.source)
      for (const name of [
        'History',
        'Scratchpad',
        'Modes',
        'Dictionary',
        'Models',
        'Diagnostics',
        'Quick setup',
      ]) {
        await button(name).click()
        await page.getByRole('heading', { name, level: 1 }).waitFor()
        if (name === 'Diagnostics') {
          await page.getByText(/System check passed|Review the system check results/).waitFor()
          assert.ok((await snapshot()).resident.report.lines.length > 0)
        }
        assert.deepEqual(
          await page.evaluate(async () =>
            (await window.axe.run(document)).violations.map((v) => [v.id, v.nodes[0].target]),
          ),
          [],
          name,
        )
      }
      if (extended) {
        await button('Dictionary').click()
        await page.getByLabel('Vocabulary JSON').fill('[{"word":"star ling","replacement":"Starling"}]')
        await button('Import JSON').click()
        await wait('star ling → Starling')
        await button('Models').click()
        await wait('Cohere 2.0-nano 450M')
        await wait('Cohere 2.0 2B')
        await button('Diagnostics').click()
        await page.getByLabel('Pill theme').selectOption('high_contrast')
        await page.waitForFunction(() => document.querySelector('select')?.value === 'high_contrast')
        await page.waitForFunction(
          async () => (await window.starling.snapshot()).resident.status.pillTheme === 'high_contrast',
        )
        await button('Show floating pill').click()
        await page.locator('button[aria-pressed=true]').filter({ hasText: 'Show floating pill' }).waitFor()
        assert.equal(status().pillTheme, 'high_contrast')
        assert.equal(status().pillEnabled, true)
        await button('Quick setup').click()
        await button('Start recording').click()
        await button('Stop and keep').waitFor()
        assert.equal(status().stagedTarget, 'test')
        await button('Discard').click()
        await wait('starlingd · idle')
      }
      await button('Modes').click()
      await wait('Current mode · Initial')
      await page.getByLabel('Mode name').fill('Édition')
      await button('Set mode').click()
      await wait('Current mode · Édition')
      assert.equal(status().mode, 'Édition')
      cli('mode', 'External')
      await wait('Current mode · External')
      const result = await page.evaluate(() =>
        window.starling.send({
          _tag: 'SaveMode',
          mode: { id: '', name: ' ', hotkey: '', model: 'nano', tier: 'Raw', appId: '', windowTitle: '' },
        }),
      )
      assert.equal(result.error.code, 'invalid_mode')
      await button('Scratchpad').click()
      await page.getByLabel('Stable draft').fill('keep across reconnect')
      await page.waitForFunction(
        async () => (await window.starling.snapshot()).draft.value === 'keep across reconnect',
      )
      cli('--start')
      await wait('starlingd · listening')
      await button('Modes').click()
      assert.equal(status().phase, 'listening', 'navigation must leave external dictation alone')
      cli('--cancel')
      await wait('starlingd · idle')
      await stop()
      await wait('Reconnecting')
      await start('New owner')
      await wait('Current mode · New owner')
      const fresh = await snapshot()
      assert.equal(fresh.resident.status.pid, child.pid)
      assert.equal(fresh.draft.value, 'keep across reconnect')
      assert.equal(fresh.resident.error, null)
      if (extended) {
        await button('Dictionary').click()
        await wait('star ling → Starling')
      }
      const exited = once(electron, 'exit')
      const closed = once(app, 'close')
      await page.close()
      await closed
      assert.equal((await exited)[0], 0)
      assert.equal(status().pid, child.pid)
      assert.equal(status().mode, 'New owner')
    } finally {
      if (electron.exitCode === null) await app.close()
    }
  },
)
