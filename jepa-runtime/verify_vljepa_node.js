#!/usr/bin/env node
/* End-to-end: JepaClient -> Worker -> inference.py -> candidate scores.
   No Minecraft bot is required; this exercises the same worker and candidate
   path that JepaClient.chat uses for crafting. */
const assert = require('node:assert')
const {JepaClient} = require('../src/llm/jepa_client')
const multitask = require('./multitask')
const {commandFor} = require('./scripts/jepa_language/adapter')

const PYTHON = process.env.STEVEX_JEPA_PYTHON || 'python'

async function main() {
  const agent = {bot: {version: '1.21.11'}}
  const client = new JepaClient(agent, {backend: 'vljepa', python: PYTHON}, {emit() {}})
  assert.equal(client.branch(), 'vljepa')
  assert.match(client.version(), /^[0-9a-f]{64}$/)
  const controller = new AbortController()
  try {
    const worker = await client.worker('vljepa', controller.signal)
    const observed = {
      branch: 'language', id: 'vljepa-node', version: 'v1',
      visible: {
        instruction: '制作一个工作台',
        inventory: [{name: 'oak_planks', count: 4}],
        workbench: true, queries: [], history: [],
      },
    }
    const space = {
      items: ['oak_planks', 'stick', 'crafting_table'],
      recipes: [
        {item: 'crafting_table', recipeId: 0, version: 'v', max: 1, stations: ['table']},
        {item: 'stick', recipeId: 0, version: 'v', max: 2, stations: ['hand']},
      ],
    }
    const goal = {targets: {crafting_table: 1}, preserve: {}}
    const result = await multitask.proposeCraft(worker, observed, space, goal,
      client.version(), controller.signal, 16)
    assert.ok(result.candidates.length > 0, 'no candidates')
    for (const candidate of result.candidates) {
      assert.ok(candidate.action && typeof candidate.action.skill === 'string')
      assert.ok(Number.isFinite(candidate.score), 'missing score')
    }
    assert.ok(result.candidates.some(({action}) => action.skill === 'craft'), 'no craft candidate')
    const commands = result.candidates.map(({action}) => commandFor(action, space))
    for (const command of commands) assert.match(command, /^(inventory|recipes|craft|say)\b/)
    console.log('NODE->PYTHON VLJEPA PASS', result.candidates.length, 'candidates', JSON.stringify(commands))
  } finally {
    client.close()
    controller.abort()
  }
}

main().catch(error => { console.error(error); process.exit(1) })
