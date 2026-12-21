import assert from 'node:assert/strict'
import { test } from 'node:test'
import contract from '../../../packages/contracts/resident-ipc/resident-ipc.schema.json' with { type: 'json' }
import { Command, Event, Reply, Status } from '../src/wire.ts'

// Foundation v1 lacks these additions from the expanded resident. Once the
// checked-in schema advertises them, every variant is checked against Rust.
const extensions = {
  ResidentCommand: [
    'start_staged',
    'set_cleanup_tier',
    'set_pill',
    'get_dictionary',
    'set_dictionary',
    'list_models',
    'select_model',
    'install_model',
    'delete_model',
    'load_model',
    'unload_model',
    'list_history',
    'reprocess_take',
  ],
  ResidentEvent: [
    'final_transcript',
    'dictionary_changed',
    'model_status',
    'history_updated',
    'vad_state',
    'cleanup_result',
  ],
  ResidentReply: ['dictionary', 'models', 'history', 'reprocessed'],
  DaemonStatus: [
    'pillEnabled',
    'pillTheme',
    'stagedTarget',
    'cleanupTier',
    'activeModelId',
    'modelLoaded',
    'engineBackend',
    'engineDevice',
    'vadBackend',
  ],
}
const defs = contract.$defs
const expanded = 'engineBackend' in defs.DaemonStatus.properties

function checkFields(name, fields, rust) {
  for (const key of rust.required) assert.ok(Object.hasOwn(fields, key), name + ' missing ' + key)
  for (const key of Object.keys(fields))
    assert.ok(Object.hasOwn(rust.properties, key), name + ' unknown ' + key)
}

test('Resident IPC v1 tags and fields agree with the committed contract', () => {
  assert.equal(contract.protocolVersion, 1)
  const status = { ...Status.fields }
  if (!expanded) {
    for (const key of extensions.DaemonStatus) {
      assert.ok(Object.hasOwn(status, key), 'missing status extension ' + key)
      delete status[key]
    }
  }
  checkFields('DaemonStatus', status, defs.DaemonStatus)
  // Only the daemon and CLI use the omitted variants.
  for (const [name, schema, omitted] of [
    [
      'ResidentCommand',
      Command,
      ['toggle', 'start', 'status', 'export_schema', 'shutdown', 'delete_take', 'get_take'],
    ],
    ['ResidentReply', Reply, ['schema', 'take']],
    ['ResidentEvent', Event, []],
  ]) {
    const variants = new Map()
    for (const { fields } of schema.members) {
      for (const tag of fields.type.literals ?? [fields.type.literal]) variants.set(tag, fields)
    }
    const rust = defs[name].oneOf.filter((v) => !omitted.includes(v.properties.type.const))
    const expected = rust.map((v) => v.properties.type.const)
    if (!expanded) expected.push(...extensions[name])
    assert.deepEqual([...variants.keys()].sort(), expected.sort(), name)
    for (const variant of rust) {
      const tag = variant.properties.type.const
      checkFields(name + '.' + tag, variants.get(tag), variant)
    }
  }
})
