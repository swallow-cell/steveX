const {createHash, randomUUID} = require('node:crypto')
const {readFileSync, appendFileSync, readdirSync} = require('node:fs')
const path = require('node:path')

const quotas = Object.freeze({policy:8, goal:4, information:2, recovery:2})
const maxBudget = 64
const isTerminal = action => ['DONE', 'BLOCKED'].includes(action?.skill)
const canonical = value => {
  if (Array.isArray(value)) return value.map(canonical)
  if (value && typeof value === 'object') {
    return Object.fromEntries(Object.keys(value).sort().map(key => [key, canonical(value[key])]))
  }
  return value
}
const hash = value => createHash('sha256').update(value).digest('hex')
const fingerprint = value => hash(JSON.stringify(canonical(value)))
const candidateId = (branch, action) => fingerprint([branch, action])

function settings(argv = process.argv) {
  const read = (key, fallback) => argv.includes(key) ? argv[argv.indexOf(key)+1] : fallback
  const mode = read('--decision-mode', 'legacy')
  const budget = Number(read('--candidate-budget', 16))
  if (!['legacy', 'shadow', 'pool'].includes(mode)) throw Error('Invalid decision mode')
  if (!Number.isInteger(budget) || budget < 1 || budget > maxBudget) throw Error('Invalid candidate budget')
  return {mode, budget, quotas}
}

function observation(branch, visible, unknown, versionState = visible) {
  return {schemaVersion:1, id:randomUUID(), time:new Date().toISOString(), branch,
    version:fingerprint(versionState), visible, unknown}
}

function buildPool(observed, sources, validate, budget = 16) {
  const unique = new Map()
  const queues = new Map()
  const rejected = []
  for (const source of Object.keys(quotas)) {
    const queue = new Set()
    queues.set(source, queue)
    for (const proposal of sources[source] ?? []) {
      try {
        const {action, policyScore = null, dependencies = []} = proposal
        if (!action || typeof action.skill !== 'string' || !Array.isArray(dependencies)
          || (policyScore !== null && !Number.isFinite(policyScore))) throw Error('Invalid candidate')
        const execution = validate(action)
        const id = candidateId(observed.branch, action)
        const candidate = unique.get(id) ?? {id, action, sources:[], dependencies:[], policyScore:null, execution}
        if (!queue.has(id)) candidate.sources.push(source)
        if (policyScore !== null) candidate.policyScore ??= policyScore
        candidate.dependencies = [...new Set([...candidate.dependencies, ...dependencies])]
        unique.set(id, candidate)
        queue.add(id)
      } catch (error) {
        rejected.push({source, action:proposal?.action ?? null, reason:error.message})
      }
    }
  }
  const selected = new Set()
  const reserved = Object.entries(quotas)
  if (budget < 16) {
    const scaled = reserved.map(([source, places], index) => ({source, index, places:places*budget/16}))
    const spare = budget-scaled.reduce((sum, {places}) => sum+Math.floor(places), 0)
    scaled.sort((a,b) => (b.places%1)-(a.places%1) || a.index-b.index)
      .slice(0,spare).forEach(entry => { entry.places++ })
    for (const {index, places} of scaled) reserved[index][1] = Math.floor(places)
  }
  const allocations = new Map(reserved)
  for (const [source, queue] of queues) {
    let remaining = allocations.get(source)
    for (const id of queue) {
      if (selected.size >= budget || remaining <= 0) break
      if (selected.has(id)) continue
      selected.add(id)
      remaining--
    }
  }
  for (const id of unique.keys()) {
    if (selected.size >= budget) break
    selected.add(id)
  }
  return {candidates:[...selected].map(id => unique.get(id)), rejected}
}

function alignPredictions(candidates, results, modelVersion) {
  const expected = new Set(candidates.map(({id}) => id))
  const indexed = new Map()
  for (const result of results) {
    if (!expected.has(result.id) || indexed.has(result.id) || typeof result.supported !== 'boolean'
      || (result.supported ? !result.result : !result.reason)) throw Error('Invalid forecast response')
    indexed.set(result.id, {...result, modelVersion})
  }
  if (indexed.size !== expected.size) throw Error('Incomplete forecast response')
  return candidates.map(({id}) => indexed.get(id))
}

function recordDecision(runDir, decision) {
  appendFileSync(path.join(runDir, 'decisions.jsonl'), JSON.stringify(decision)+'\n')
}

function provenance(config) {
  const files = Object.fromEntries(readdirSync(__dirname).filter(file => /\.(?:js|json)$/.test(file))
    .map(file => [file, hash(readFileSync(path.join(__dirname, file)))]))
  return {...config, schemaVersion:1, files}
}

module.exports = {settings, observation, buildPool, alignPredictions, recordDecision, provenance, candidateId, fingerprint, isTerminal}
