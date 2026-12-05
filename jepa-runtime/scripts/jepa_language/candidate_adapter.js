const {commandFor} = require('./adapter')
const {observation, buildPool, alignPredictions, fingerprint, candidateId, isTerminal} = require('../jepa_shared/decision')

function languageObservation(input) {
  return observation('language', input,
    ['inventory', 'initialInventory', 'workbench'].filter(key => input[key] == null),
    {inventory:input.inventory, workbench:input.workbench,
      recipes:input.queries.map(({item, version, source}) => [item, version, source])})
}

function languagePool({observed, space, choices, reference, goalProgress, failures, budget, visits}) {
  const input = observed.visible
  const goal = goalProgress?.propose(input, space, reference) ?? {goals:null, generated:[], active:false}
  const {generated, goals, active, incomplete} = goal
  const known = new Set(input.queries.filter(query => query.source === 'recipes').map(query => query.item))
  const last = input.history.at(-1)
  const failed = last && !last.ok
  const requirements = action => action.skill === 'craft' ?
    ['known-inventory', 'current-recipe-version', 'sufficient-materials', `station:${action.station}`] : []
  const proposal = action => ({action, dependencies:requirements(action)})
  const recovery = failed ? [
    ...(last.skill === 'craft' && last.item ? [{skill:'recipes', item:last.item}] : []),
    {skill:'inventory'}
  ] : []
  const information = [
    {skill:'inventory'},
    ...generated.filter(action => action.skill === 'recipes'),
    ...choices.map(({action}) => action).filter(action => action.skill === 'recipes' && !known.has(action.item))
  ]
  const alternatives = generated.flatMap(action => action.skill !== 'craft' ? [] :
    (space.recipes.find(r => r.item === action.item && r.recipeId === action.recipeId && r.version === action.version)?.stations ?? [])
      .filter(station => station !== action.station).map(station => ({...action, station})))
  const goalActions = [...generated, ...alternatives]
  const goalOrder = new Map(goalActions.map((action, index) => [candidateId(observed.branch, action), index]))
  const modelOrder = new Map(choices.map(choice => [fingerprint(choice.action), choice]))
  const compatiblePolicy = [...new Set([...reference.map(({action}) => modelOrder.get(fingerprint(action))).filter(Boolean), ...choices])]
  const recoveryOrder = new Map(recovery.map((action, index) => [candidateId(observed.branch, action), index]))
  const pool = buildPool(observed, {
    policy:compatiblePolicy.filter(({action}) => !active || !isTerminal(action) || (!incomplete && action.skill === 'DONE'))
      .map(({action, score}) => ({...proposal(action), policyScore:score})),
    goal:goalActions.map(proposal),
    information:information.map(proposal),
    recovery:recovery.map(proposal)
  }, action => {
    const command = commandFor(action, space)
    if (failures.get(fingerprint(action))?.version === observed.version) throw Error('Failed at this observation version')
    return {command}
  }, budget)
  const reason = candidate => candidate.sources.includes('goal') ? 'goal'
    : candidate.sources.includes('recovery') && visits(candidate.execution.command) === 0 ? 'recovery'
    : candidate.sources.includes('policy') ? 'policy' : 'information'
  const priorities = ['goal', 'recovery', 'policy', 'information']
  const order = {goal:goalOrder, recovery:recoveryOrder}
  const ranked = [...pool.candidates].sort((a,b) => {
    const source = reason(a)
    return priorities.indexOf(source)-priorities.indexOf(reason(b))
      || (order[source]?.get(a.id) ?? 0)-(order[source]?.get(b.id) ?? 0)
  })
  const selected = ranked.find(candidate => visits(candidate.execution.command) < 3)
  return {...pool, selected, reason:selected ? reason(selected) : 'no-current-candidate', goal:{quantities:goals?.targets ?? {}, preserve:goals?.preserve ?? {},
    recognitionComplete:active ? null : false, recognitionStatus:active ? 'recognized-by-existing-head' : 'unresolved'}}
}

async function forecastLanguage(policy, observed, candidates, version, signal, goal, catalog) {
  const {inventory, queries} = observed.visible
  const requested = new Set([
    ...(inventory ?? []).map(slot => slot.name),
    ...Object.keys(goal?.quantities ?? {}), ...Object.keys(goal?.preserve ?? {}),
    ...candidates.flatMap(({action}) => action.item ? [action.item] : []),
    ...queries.flatMap(query => [query.item, ...query.recipes.flatMap(recipe =>
      [...recipe.ingredients, ...recipe.returns ?? []].map(part => part.item))])
  ])
  const {predictions, inventoryItems} = await policy.request({operation:'forecast', observationId:observed.id,
    inventoryItems:[...requested].filter(item => !catalog || catalog.has(item)).sort(),
    candidates:candidates.map(({id, action}) => ({id, action}))}, signal)
  return {predictions:alignPredictions(candidates, predictions, version), inventoryItems}
}

module.exports = {languageObservation, languagePool, forecastLanguage}
