import { spawn } from 'node:child_process'
import { existsSync, lstatSync } from 'node:fs'
import { Socket } from 'node:net'
import { dirname, join } from 'node:path'
import { Schema } from 'effect'
import { Response, type Command, type Reply, type Event } from './wire.ts'
import contract from '../../../packages/contracts/resident-ipc/resident-ipc.schema.json'

const limit = contract.framing.maxFrameBytes
const decode = Schema.decodeUnknownSync(Response)
const utf8 = new TextDecoder('utf-8', { fatal: true })

export class ResidentError extends Error {
  readonly code: string
  constructor(code: string, message: string) {
    super(message)
    this.code = code
  }
  static from(cause: unknown) {
    if (cause instanceof ResidentError) return cause
    const err = cause as NodeJS.ErrnoException
    return new ResidentError(typeof err.code === 'string' ? err.code : 'connection_failed', err.message)
  }
}

export function endpoint() {
  if (process.env.STARLING_SOCKET) return process.env.STARLING_SOCKET
  if (process.platform === 'win32') {
    // host::platform::endpoint_stem(Path::new("resident:<USERNAME>"))
    let hash = 0xcbf29ce484222325n
    const user = (process.env.USERNAME ?? 'user').replace(/[A-Z]/g, (c) => c.toLowerCase())
    for (const byte of Buffer.from('resident:' + user))
      hash = BigInt.asUintN(64, (hash ^ BigInt(byte)) * 0x100000001b3n)
    return '\\\\.\\pipe\\starling-runtime-' + hash.toString(16).padStart(16, '0')
  }
  const dir = process.env.XDG_RUNTIME_DIR
    ? join(process.env.XDG_RUNTIME_DIR, 'starling')
    : join(process.env.TMPDIR || '/tmp', 'starling-runtime-' + process.geteuid!())
  return join(dir, 'starling-resident.sock')
}

function verify(path: string) {
  // starlingd authenticates peer credentials on accept (pipe DACL on Windows).
  if (process.platform === 'win32') {
    if (!path.startsWith('\\\\.\\pipe\\'))
      throw new ResidentError('unsafe_endpoint', 'Expected a local pipe.')
    return
  }
  const dir = lstatSync(dirname(path))
  if (!dir.isDirectory() || dir.uid !== process.geteuid!() || dir.mode & 0o077)
    throw new ResidentError('unsafe_endpoint', 'Expected a private Starling runtime directory.')
  const socket = lstatSync(path)
  if (!socket.isSocket() || socket.uid !== dir.uid)
    throw new ResidentError('unsafe_endpoint', 'Expected a socket owned by this user.')
}

export function launch(path: string) {
  const name = process.platform === 'win32' ? 'starlingd.exe' : 'starlingd'
  const bundled = join(process.resourcesPath, name)
  const binary = process.env.STARLINGD_BIN || (existsSync(bundled) ? bundled : name)
  return new Promise<void>((resolve, reject) => {
    const child = spawn(binary, ['--socket', path], { detached: true, stdio: 'ignore', windowsHide: true })
    child.once('error', reject)
    child.once('spawn', () => {
      child.unref()
      resolve()
    })
  })
}

// Incremental, bounded decoder. A read can end anywhere, even in the header.
export function frames(receive: (value: typeof Response.Type) => void) {
  const header = Buffer.alloc(4)
  let buffer = header,
    used = 0
  return (chunk: Buffer) => {
    let pos = 0
    while (pos < chunk.length) {
      const n = chunk.copy(buffer, used, pos)
      used += n
      pos += n
      if (used !== buffer.length) continue
      used = 0
      if (buffer === header) {
        const size = header.readUInt32BE()
        if (!size || size > limit) throw new ResidentError('invalid_length', 'Invalid resident frame length.')
        buffer = Buffer.allocUnsafe(size)
      } else {
        let value
        try {
          value = decode(JSON.parse(utf8.decode(buffer)))
        } catch {
          throw new ResidentError('invalid_frame', 'Malformed or incompatible Resident IPC v1 frame.')
        }
        buffer = header
        receive(value)
      }
    }
  }
}

type Subscriber = {
  ready: (reply: Extract<Reply, { type: 'subscribed' }>) => void
  event: (event: Event) => void
}

// Subscribe switches the server to push-only mode. Short-lived command
// sockets avoid cross-connection ordering assumptions and mutation retries.
export function exchange(path: string, signal: AbortSignal, command: Command, sub?: Subscriber) {
  return new Promise<Reply>((resolve, reject) => {
    signal.throwIfAborted()
    verify(path)
    const id = crypto.randomUUID()
    const body = Buffer.from(JSON.stringify({ v: 1, id, command }))
    if (body.length > limit) throw new ResidentError('too_large', 'Command exceeds 256 KiB.')
    const header = Buffer.alloc(4)
    header.writeUInt32BE(body.length)
    const socket = new Socket({ signal })
    let subscribed = false
    const slow = [
      'reprocess_take',
      'install_model',
      'load_model',
      'select_model',
      'get_take_audio',
      'list_compute_devices',
      'system_check',
    ].includes(command.type)
    const timer = setTimeout(
      () => fail(new ResidentError('timeout', 'No receipt from starlingd.')),
      slow ? 120000 : 4500,
    )
    function fail(error: unknown) {
      clearTimeout(timer)
      socket.destroy()
      reject(error)
    }
    const read = frames((frame) => {
      if (frame.kind === 'event') {
        if (subscribed && sub) return sub.event(frame.event)
        if (frame.event.type === 'error') throw new ResidentError(frame.event.code, frame.event.message)
        throw new ResidentError('unexpected_event', 'Event before subscription.')
      }
      if (subscribed || frame.id !== id) throw new ResidentError('wrong_id', 'Unexpected resident receipt.')
      clearTimeout(timer)
      const reply = frame.reply
      if (reply.type === 'error') throw new ResidentError(reply.code, reply.message)
      if (reply.type === 'ack' && !reply.ok) throw new ResidentError('rejected', reply.message ?? 'Rejected.')
      if (sub) {
        if (reply.type !== 'subscribed') throw new ResidentError('unexpected_reply', 'Subscription rejected.')
        subscribed = true
        sub.ready(reply)
      } else {
        socket.destroy()
        resolve(reply)
      }
    })
    socket.once('error', fail)
    socket.once('close', () => fail(new ResidentError('disconnected', 'Lost connection to starlingd.')))
    socket.on('data', (chunk) => {
      try {
        read(chunk)
      } catch (error) {
        fail(error)
      }
    })
    try {
      socket.connect(path, () => socket.write(Buffer.concat([header, body])))
    } catch (error) {
      fail(error)
    }
  })
}
