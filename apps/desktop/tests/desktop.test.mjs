import { test } from 'node:test'
import assert from 'node:assert/strict'
import { once } from 'node:events'
import { _electron } from 'playwright'
import axe from 'axe-core'

test('Starling desktop', { timeout: 90000 }, async (t) => {
  const app = await _electron.launch({
    args: ['.', '--mock', '--ozone-platform=x11', '--slow-cleanup', '--use-fake-device-for-media-stream'],
  })
  // Playwright drops the application dispatcher on close. Keep the OS handle.
  const electron = app.process()
  const errors = []
  try {
    const page = await app.firstWindow()
    page.on('pageerror', (e) => errors.push(e.message))
    const key = (key) => page.keyboard.press(key)
    const button = (name) => page.getByRole('button', { name, exact: true })
    const open = async (name) => {
      await page.locator('nav').getByRole('button', { name, exact: true }).click()
      await page.getByRole('heading', { name, level: 1 }).waitFor()
    }
    const wait = (text) => page.getByText(text, { exact: true }).first().waitFor()
    // Give the cold Electron renderer its normal startup budget.
    await button('Play').waitFor()
    page.setDefaultTimeout(5000)
    await page.evaluate(axe.source)
    await t.test('sandboxed preload and validated requests', async () => {
      assert.equal(await page.evaluate(() => Notification.permission), 'denied')
      assert.deepEqual(
        await page.evaluate(() => [
          typeof window.require,
          typeof window.process,
          ...Object.keys(window.starling).sort(),
        ]),
        ['undefined', 'undefined', 'send', 'snapshot', 'subscribe'],
      )
      await assert.rejects(page.evaluate(() => window.starling.send({ _tag: 'Copy', value: 'x', path: '/' })))
      await assert.rejects(
        page.evaluate(() => window.starling.send({ _tag: 'Install', model: 'other', enabled: true })),
      )
    })
    await t.test('axe on each view', async () => {
      const issues = []
      for (const name of [
        'History',
        'Scratchpad',
        'Modes',
        'Dictionary',
        'Models',
        'Settings',
        'Diagnostics',
        'Quick setup',
      ]) {
        await open(name)
        if (process.env.STARLING_SHOTS) await page.screenshot({ path: '/tmp/star-' + name + '.png' })
        const failures = await page.evaluate(async () =>
          (await window.axe.run(document)).violations.map((v) => [
            v.id,
            v.nodes.slice(0, 3).map((n) => [n.target, n.failureSummary]),
          ]),
        )
        if (failures.length) issues.push([name, failures])
      }
      assert.deepEqual(issues, [])
    })
    await t.test('keyboard only navigation, search, playback, versions and copy', async () => {
      await page.reload()
      await button('Play').waitFor()
      const tabTo = async (locator) => {
        for (let i = 0; i < 32; i++) {
          if (await locator.evaluate((el) => el === document.activeElement)) return
          await key('Tab')
        }
        assert.fail('Not reachable by Tab: ' + locator)
      }
      await tabTo(button('History'))
      await key('Enter')
      await page.waitForFunction(() => document.activeElement?.tagName === 'H1')
      await tabTo(page.getByRole('searchbox'))
      await page.keyboard.type('portrait')
      await tabTo(page.locator('.entry').first())
      await key('Enter')
      await page.waitForFunction(() => document.activeElement?.tagName === 'H2')
      await tabTo(button('Play'))
      await key('Space')
      await button('Pause').waitFor()
      await key('Space')
      await tabTo(page.getByRole('slider'))
      await key('ArrowRight')
      await page.waitForFunction(() => document.querySelector('audio').currentTime > 0)
      await tabTo(button('Raw'))
      await key('Enter')
      const raw = await page.locator('.transcript').innerText()
      await tabTo(button('Copy'))
      await key('Enter')
      await wait('Copied to clipboard.')
      assert.equal(await app.evaluate(({ clipboard }) => clipboard.readText()), raw)
      await tabTo(page.getByRole('combobox', { name: 'Model', exact: true }))
      await key('ArrowDown')
      await tabTo(button('Process again'))
      await key('Enter')
      await button('Polish · v2').waitFor()
      await page.waitForFunction(() => document.querySelector('.meta').innerText.includes('2B'))
      await tabTo(button('Raw'))
      await key('Enter')
      assert.equal(await page.locator('.transcript').innerText(), raw)
      await tabTo(button('Scratchpad'))
      await key('Enter')
      await tabTo(page.getByLabel('Stable draft'))
      await page.keyboard.type('hello')
      await page.waitForFunction(async () => (await window.starling.snapshot()).draft.value === 'hello')
    })
    await t.test('stream, cancel, fallback, undo, redo and explicit delivery', async () => {
      await open('Scratchpad')
      const input = page.getByLabel('Stable draft')
      await input.fill('um hello')
      await button('Start sample').click()
      await page.locator('.live-tail').filter({ hasText: 'Live tail. um' }).waitFor()
      await page.evaluate(() => window.dispatchEvent(new Event('blur')))
      await page.waitForFunction(() => document.querySelector('.live-tail').textContent === '')
      await page.evaluate(() => window.dispatchEvent(new Event('focus')))
      await page.locator('.live-tail').filter({ hasText: 'Live tail. um' }).waitFor()
      await input.fill('um hello world')
      await button('Discard').focus()
      await key('Enter')
      await button('Start sample').waitFor()
      assert.ok(await button('Start sample').evaluate((el) => el === document.activeElement))
      assert.equal(await input.inputValue(), 'um hello world')
      await button('Enhanced').click()
      await wait('Enhanced unavailable or timed out. Used Polish.')
      assert.equal(await input.inputValue(), 'Um hello world.')
      await button('Undo').click()
      await wait('Edit undone.')
      assert.equal(await input.inputValue(), 'um hello world')
      await button('Redo').click()
      await wait('Edit restored.')
      await button('Deliver').click()
      await wait('Inserted into the sandbox only.')
      assert.equal(await page.getByLabel('Sandbox destination').inputValue(), 'Um hello world.')
      await button('Raw').click()
      await wait('Raw draft ready.')
      assert.equal(await input.inputValue(), 'um hello world')
    })
    await t.test('model lifecycle, mode metadata and dictionary validation', async () => {
      await open('Models')
      await button('Install Phonon-2.5').click()
      await button('Remove Phonon-2.5').waitFor()
      await open('Modes')
      await page.getByLabel('Mode name').fill('Writing')
      await page.getByLabel('Hotkey').fill('Alt+W')
      await page.getByRole('combobox', { name: 'Model', exact: true }).selectOption('phonon')
      await page.getByLabel('App ID').fill('app.example')
      await button('Save mode').click()
      await wait('Mode saved for this session.')
      assert.equal(await button('Writing').getAttribute('aria-pressed'), 'true')
      await page.getByLabel('Window title').fill('Notebook')
      await button('Save mode').click()
      await wait('Mode saved for this session.')
      await button('Everyday').click()
      await button('Writing').click()
      assert.equal(await page.getByLabel('Window title').inputValue(), 'Notebook')
      assert.equal(await page.getByLabel('App ID').inputValue(), 'app.example')
      await open('Dictionary')
      await page.getByLabel('Vocabulary JSON').fill('[{"word":"star ling","replacement":"Starling"}]')
      await button('Import JSON').click()
      await wait('star ling → Starling')
      await page.getByLabel('Vocabulary JSON').fill('[]!')
      await button('Import JSON').click()
      await wait('Invalid dictionary. Use the example format with up to 500 entries.')
      await wait('star ling → Starling')
      await open('Scratchpad')
      await page.getByLabel('Stable draft').fill('hello star ling')
      await button('Polish').click()
      await wait('Polish draft ready.')
      assert.equal(await page.getByLabel('Stable draft').inputValue(), 'Hello Starling.')
    })
    await t.test('setup, real signal meter with fake device, live regions and paste', async () => {
      await page.emulateMedia({ forcedColors: 'active', reducedMotion: 'reduce' })
      await open('Quick setup')
      await button('Check microphone').click()
      await wait('Listening for six seconds')
      await page.waitForFunction(() => document.querySelector('meter').value > 0)
      await button('Stop check').click()
      await button('Start sample').click()
      await page
        .locator('.tail')
        .getByText(/first birds/)
        .waitFor()
      await button('Stop and keep').click()
      await button('Copy').click()
      await wait('Copied to clipboard.')
      await page.getByLabel('Paste the copied text here').focus()
      await key('ControlOrMeta+v')
      await wait('Text matches. In-app insertion verified.')
      await button('Test announcement').click()
      await page
        .locator('.notice[aria-live="polite"]')
        .filter({ hasText: 'Starling announcement test.' })
        .waitFor()
    })
    await t.test('reconnect from a snapshot without replaying commands', async () => {
      const before = await page.evaluate(() => window.starling.snapshot())
      await app.evaluate(({ BrowserWindow }) =>
        BrowserWindow.getAllWindows()[0].webContents.send('desktop:projection', null),
      )
      await wait('Reconnecting')
      await wait('Mock daemon')
      assert.deepEqual(await page.evaluate(() => window.starling.snapshot()), before)
    })
    await t.test('recover a committed edit when its receipt is lost', async () => {
      await open('Scratchpad')
      const before = await page.evaluate(() => window.starling.snapshot())
      // Simulate a host that commits the edit, then loses the reply. A retry
      // would increment the revision twice.
      await app.evaluate(({ ipcMain }, snapshot) => {
        ipcMain.removeHandler('desktop:snapshot')
        ipcMain.removeHandler('desktop:send')
        ipcMain.handle('desktop:snapshot', () => snapshot)
        ipcMain.handle('desktop:send', (_, intent) => {
          snapshot.revision++
          snapshot.draft = { value: intent.value, raw: intent.value, tier: 'Raw' }
          return new Promise(() => {})
        })
      }, before)
      const input = page.getByLabel('Stable draft')
      await input.fill('recover me')
      await page.locator('.notice').filter({ hasText: 'No receipt' }).waitFor({ timeout: 10000 })
      await page.waitForFunction(() => document.querySelector('.draft')?.value === 'recover me')
      assert.equal(
        await page.evaluate(async () => (await window.starling.snapshot()).revision),
        before.revision + 1,
      )
    })
    assert.deepEqual(errors, [])
    const exited = once(electron, 'exit')
    const closed = once(app, 'close')
    await page.close()
    await closed
    const [code] = await exited
    assert.equal(code, 0)
  } finally {
    if (electron.exitCode === null) await app.close()
  }
})

test('Enhanced keeps the raw revision and a stale delivery cannot overwrite the destination', async () => {
  const app = await _electron.launch({ args: ['.', '--mock', '--ozone-platform=x11'] })
  try {
    const page = await app.firstWindow()
    await page.getByRole('button', { name: 'Play', exact: true }).waitFor({ timeout: 10000 })
    const send = (intent) => page.evaluate((intent) => window.starling.send(intent), intent)
    await send({ _tag: 'Edit', value: 'um hello hello there' })
    const { data } = await send({ _tag: 'Clean', tier: 'Enhanced' })
    assert.deepEqual(data.draft, { raw: 'um hello hello there', value: 'Hello there.', tier: 'Enhanced' })
    await send({ _tag: 'Edit', value: 'changed' })
    const conflict = await send({ _tag: 'Deliver', expected: data.draft.value })
    assert.equal(conflict.data.delivered, '')
    assert.match(conflict.notice, /changed/)
  } finally {
    await app.close()
  }
})
