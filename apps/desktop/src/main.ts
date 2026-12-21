import { app, BrowserWindow, clipboard, ipcMain, session, type IpcMainInvokeEvent } from 'electron'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import { Cause, Effect, Fiber, Schema, Scope } from 'effect'
import { makeResident } from './resident.ts'
import { Intent, type Snapshot } from './protocol.ts'
import { makeMock } from './mock.ts'

app.on('window-all-closed', () => app.quit())
const page = join(__dirname, 'index.html')
const url = pathToFileURL(page).href
const lifetime = Effect.scoped(
  Effect.gen(function* () {
    yield* Effect.promise(() => app.whenReady())
    const window = new BrowserWindow({
      width: 1250,
      height: 826,
      minWidth: 690,
      minHeight: 540,
      title: 'Starling',
      autoHideMenuBar: true,
      webPreferences: {
        sandbox: true,
        contextIsolation: true,
        nodeIntegration: false,
        preload: join(__dirname, 'preload.cjs'),
      },
    })
    const contents = window.webContents
    contents.setWindowOpenHandler(() => ({ action: 'deny' }))
    contents.on('will-navigate', (event) => event.preventDefault())
    session.defaultSession.setPermissionCheckHandler(
      (source, permission, _origin, details) =>
        source === contents &&
        source.getURL() === url &&
        details.isMainFrame &&
        permission === 'media' &&
        details.mediaType === 'audio',
    )
    session.defaultSession.setPermissionRequestHandler((source, permission, done, details) => {
      done(
        source === contents &&
          source.getURL() === url &&
          details.isMainFrame &&
          permission === 'media' &&
          'mediaTypes' in details &&
          details.mediaTypes?.join() === 'audio',
      )
    })
    const publish = (snapshot: Snapshot) => {
      if (!contents.isDestroyed()) contents.send('desktop:projection', snapshot)
    }
    const daemon =
      process.argv.includes('--mock') || process.env.STARLING_MOCK === '1'
        ? makeMock(yield* Scope.Scope, publish, process.argv.includes('--slow-cleanup'))
        : yield* makeResident(window, publish)
    function verify(e: IpcMainInvokeEvent) {
      if (e.sender !== contents || e.senderFrame !== contents.mainFrame || e.senderFrame.url !== url)
        throw new Error('Untrusted frame')
    }
    ipcMain.handle('desktop:snapshot', (e) => {
      verify(e)
      return daemon.snapshot()
    })
    ipcMain.handle('desktop:send', async (e, data: unknown) => {
      verify(e)
      const intent = Schema.decodeUnknownSync(Intent)(data, { onExcessProperty: 'error' })
      if (intent._tag === 'Copy') {
        clipboard.writeText(intent.value)
        return { notice: 'Copied to clipboard.', data: daemon.snapshot() }
      }
      const command: Effect.Effect<string | { notice: string }> = daemon.send(intent)
      const result = await Effect.runPromise(command)
      return { ...(typeof result === 'string' ? { notice: result } : result), data: daemon.snapshot() }
    })
    yield* Effect.promise(() => window.loadFile(page))
    yield* Effect.never
  }),
)
const running = Effect.runFork(
  lifetime.pipe(
    Effect.catchCause((cause) =>
      Effect.sync(() => {
        console.error(Cause.pretty(cause))
        app.quit()
      }),
    ),
  ),
)
app.once('will-quit', () => Effect.runFork(Fiber.interrupt(running)))
