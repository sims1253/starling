import { protocol } from 'electron'

const scheme = 'starling-take'

/** Must run before Electron is ready. */
export function registerPlayback() {
  protocol.registerSchemesAsPrivileged([
    { scheme, privileges: { standard: true, secure: true, stream: true } },
  ])
}

/**
 * Serves recordings to `<audio>` as `starling-take://history/<capture id>`.
 * Only the recording last asked for is kept, in memory. Ranges are what makes
 * it seekable.
 */
export function servePlayback(load: (captureId: string) => Promise<Buffer>) {
  let last: { id: string; audio: Promise<Buffer> } | undefined
  protocol.handle(scheme, async (request) => {
    const id = decodeURIComponent(new URL(request.url).pathname.slice(1))
    if (last?.id !== id) last = { id, audio: load(id) }
    const current = last
    let audio
    try {
      audio = await current.audio
    } catch {
      if (last === current) last = undefined
      return new Response(null, { status: 404 })
    }
    const size = audio.length
    const headers = {
      'Content-Type': 'audio/wav',
      'Content-Length': String(size),
      'Accept-Ranges': 'bytes',
      'Cache-Control': 'no-store',
    }
    const range = /^bytes=(\d+)-(\d*)$/.exec(request.headers.get('Range') ?? '')
    if (!range) return new Response(new Uint8Array(audio), { headers })
    const start = Number(range[1])
    const end = Math.min(range[2] ? Number(range[2]) : size - 1, size - 1)
    if (start > end)
      return new Response(null, { status: 416, headers: { 'Content-Range': 'bytes */' + size } })
    return new Response(new Uint8Array(audio.subarray(start, end + 1)), {
      status: 206,
      headers: {
        ...headers,
        'Content-Length': String(end - start + 1),
        'Content-Range': `bytes ${start}-${end}/${size}`,
      },
    })
  })
}
