import { build } from 'esbuild'
import { cpSync, mkdirSync, readFileSync, existsSync, rmSync } from 'node:fs'
import { spawnSync } from 'node:child_process'
import samples from './samples.json' with { type: 'json' }

mkdirSync('dist', { recursive: true })
cpSync('../desktop-gpui/crates/app/assets/fonts', 'dist/fonts', { recursive: true })
cpSync('../../assets/branding/starling-logo.webp', 'dist/bird.webp')
for (const file of ['index.html', 'style.css']) cpSync('src/' + file, 'dist/' + file)

// Produce matching speech locally when available. Never check in audio.
const clips = {}
for (const [index, [, text]] of samples.entries()) {
  const file = 'dist/' + index + '.wav'
  rmSync(file, { force: true })
  if (index === 3) cpSync('../../tests/fixtures/2086-149220-0033.wav', file)
  else if (spawnSync('espeak', ['-s', '156', '-w', file, text]).status !== 0) continue
  if (!existsSync(file)) continue
  const wav = readFileSync(file)
  const start = wav.indexOf('data') + 8
  const frames = Math.floor((wav.length - start) / 2)
  const peaks = Array.from({ length: 112 }, (_, i) => {
    let energy = 0
    for (let j = Math.floor((i * frames) / 112); j < Math.floor(((i + 1) * frames) / 112); j++)
      energy += (wav.readInt16LE(start + 2 * j) / 32768) ** 2
    return Math.min(100, Math.round(720 * Math.sqrt((energy * 112) / frames)))
  })
  clips[index] = { duration: frames / wav.readUInt32LE(24), peaks }
}
await Promise.all(
  ['main', 'preload', 'renderer'].map((name) => {
    const browser = name === 'renderer'
    return build({
      entryPoints: ['src/' + name + '.ts'],
      bundle: true,
      platform: browser ? 'browser' : 'node',
      target: 'es2023',
      conditions: ['production'],
      external: ['electron'],
      define: { __CLIPS__: JSON.stringify(clips) },
      outfile: 'dist/' + name + (browser ? '.js' : '.cjs'),
    })
  }),
)
