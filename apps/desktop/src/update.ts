import { readFileSync } from 'node:fs'
import { join } from 'node:path'

const repository = 'sims1253/starling'
// scripts/nightly/release.py names nightlies after the workflow run that built them.
const nightly = /^nightly-\d{4}-\d{2}-\d{2}-(\d+)-\d+$/

/** The latest nightly built after workflow run `current`, by tag. */
export function newerNightly(releases: readonly { tag_name: string; draft: boolean }[], current: number) {
  let latest: string | null = null
  let run = current
  for (const { tag_name, draft } of releases) {
    const built = Number(nightly.exec(tag_name)?.[1] ?? 0)
    if (draft || built <= run) continue
    run = built
    latest = tag_name
  }
  return latest
}

/** Asks GitHub for a newer nightly. Only packaged nightlies carry a run number; other builds never ask. */
export async function findUpdate(appPath: string, signal: AbortSignal) {
  if (process.env.STARLING_UPDATE_CHECK === '0') return null
  const { nightly: run } = JSON.parse(readFileSync(join(appPath, 'package.json'), 'utf8'))
  if (typeof run !== 'number') return null
  const reply = await fetch(`https://api.github.com/repos/${repository}/releases?per_page=30`, {
    signal: AbortSignal.any([signal, AbortSignal.timeout(15000)]),
  })
  return reply.ok ? newerNightly(await reply.json(), run) : null
}

export const releasePage = (tag: string) => `https://github.com/${repository}/releases/tag/${tag}`
