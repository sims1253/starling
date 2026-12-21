import assert from 'node:assert/strict'
import { test } from 'node:test'
import contract from '../../../packages/contracts/resident-ipc/resident-ipc.schema.json' with { type: 'json' }
import { Command, Event, Reply, Status } from '../src/wire.ts'

const defs = contract.$defs

function checkFields(name, fields, rust) {
  for (const key of rust.required) assert.ok(Object.hasOwn(fields, key), name + ' missing ' + key)
  for (const key of Object.keys(fields))
    assert.ok(Object.hasOwn(rust.properties, key), name + ' unknown ' + key)
}

test('Resident IPC v1 tags and fields agree with the committed contract', () => {
  assert.equal(contract.protocolVersion, 1)
  checkFields('DaemonStatus', Status.fields, defs.DaemonStatus)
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
    assert.deepEqual([...variants.keys()].sort(), expected.sort(), name)
    for (const variant of rust) {
      const tag = variant.properties.type.const
      checkFields(name + '.' + tag, variants.get(tag), variant)
    }
  }
})
