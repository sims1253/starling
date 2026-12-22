import assert from 'node:assert/strict'
import { test } from 'node:test'
import { newerNightly } from '../src/update.ts'

const release = (tag_name, draft = false) => ({ tag_name, draft })

test('only a published nightly from a later workflow run is an update', () => {
  const releases = [
    release('v9.0.0'),
    release('nightly-2026-12-20-200-1'),
    release('nightly-2026-12-21-300-2'),
    release('nightly-2026-12-22-400-1', true),
    release('nightly-2026-12-19-100-1'),
    release('nightly-2026-12-23-500-1/../../evil'),
  ]
  assert.equal(newerNightly(releases, 100), 'nightly-2026-12-21-300-2')
  assert.equal(newerNightly(releases, 300), null)
  assert.equal(newerNightly([], 1), null)
})
