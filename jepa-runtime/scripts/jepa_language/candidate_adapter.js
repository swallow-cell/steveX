const {commandFor} = require('./adapter')
const {counts} = require('./adapter')
const {selectPredicted} = require('../jepa_shared/selection')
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
  return {...pool, candidates:pool.candidates.filter(c=>visits(c.execution.command)<3), policyOrder:ranked.filter(c=>visits(c.execution.command)<3).map(c=>c.id), selected, reason:selected ? reason(selected) : 'no-current-candidate', goal:{quantities:goals?.targets ?? {}, preserve:goals?.preserve ?? {},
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

function selectLanguage(pool,forecast,observed,mode='policy',calibration) {
  const before=counts(observed.visible.inventory??[])
  const targets=pool.goal.quantities
  const required={...targets}
  // Visible recipe dependencies give intermediate materials a bounded progress value.
  const expand=(item,amount,seen=new Set())=>{
    if(seen.has(item)) return
    const next=new Set([...seen,item])
    const recipe=observed.visible.queries.find(q=>q.item===item)?.recipes?.[0]
    if(!recipe) return
    for(const part of recipe.ingredients) {
      const count=Math.ceil(amount/(recipe.outputCount||1))*part.count
      required[part.item]=Math.max(required[part.item]??0,count)
      expand(part.item,count,next)
    }
  }
  for(const [item,count] of Object.entries(targets)) expand(item,count)
  const potential=inventory=>Object.entries(required).reduce((sum,[item,count])=>sum+
    (targets[item]?1:.25)*Math.min(count,inventory[item]??0)/Math.max(1,count),0)
  const readout=(result,candidate)=>{
    if(candidate.action.skill==='DONE') {
      if(!Object.keys(targets).length||Object.entries({...pool.goal.preserve,...targets}).some(([k,v])=>(before[k]??0)!==v)) throw Error('unconfirmed-DONE')
      return {progress:1,information:0,constraint:0,time:0,risk:0}
    }
    if(!result.inventoryLog1pF32LE || !Array.isArray(forecast.inventoryItems)) throw Error('interpretable-inventory-unavailable')
    const bytes=Buffer.from(result.inventoryLog1pF32LE,'base64')
    if(bytes.length!==forecast.inventoryItems.length*4) throw Error('invalid-inventory-length')
    const after=Object.fromEntries(forecast.inventoryItems.map((item,i)=>[item,Math.max(0,Math.expm1(bytes.readFloatLE(i*4)))]))
    if(!Object.values(after).every(Number.isFinite)) throw Error('invalid-inventory-values')
    if(!Object.keys(targets).length) throw Error('unresolved-goal')
    if(Object.keys(required).some(item=>!(item in after))) throw Error('missing-inventory-column')
    const known=result.inventoryKnownProbability
    if(!Number.isFinite(known)||known<0||known>1) throw Error('invalid-known-probability')
    const action=candidate.action
    const information=action.skill==='inventory' ? known*Number(observed.visible.inventory==null) :
      action.skill==='recipes' ? .1*known*Number(Boolean(required[action.item])&& !observed.visible.queries.some(q=>q.item===action.item)) : 0
    const changesInventory=action.skill==='craft'
    return {progress:changesInventory?potential(after)-potential(before):0,information,
      constraint:changesInventory?4*Object.entries(pool.goal.preserve).reduce((sum,[item,count])=>sum+Math.max(0,count-(after[item]??0)),0):0,
      time:.01,risk:0}
  }
  const terminal=pool.selected?.action.skill==='DONE'
  const result=selectPredicted({candidates:pool.candidates,predictions:forecast.predictions,policyOrder:pool.policyOrder,
    mode:terminal?'policy':mode,readout,calibration})
  return {...pool,...result,requestedMode:mode,reason:terminal?'observed-completion':result.fallbackReason??mode,
    utilityVersion:'craft-visible-dependencies-v1',utilityLimitations:['fixed-step-time-cost','failure-risk-head-unavailable','query-value-known-probability-proxy']}
}
module.exports = {languageObservation, languagePool, forecastLanguage, selectLanguage}
