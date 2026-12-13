const {safeForecast,selectPredicted}=require('./selection')
const {candidateId, observation, buildPool, alignPredictions, recordDecision} = require('./decision')
const {Vec3} = require('vec3')

const coordinates = ({x, y, z}) => ({x, y, z})
function resourceAction(action) {
  const target = coordinates(action.target)
  if (action.kind === 'pickup') target.entityId = action.target.entityId
  return {skill:action.kind, target, stand:coordinates(action.stand)}
}

async function resourceRequest(model, replies, payload) {
  model.stdin.write(JSON.stringify(payload)+'\n')
  let timeout
  try {
    const line = await Promise.race([replies.next(), new Promise((_, reject) => {
      timeout = setTimeout(() => reject(Error('Inference timeout')), 10000)
    })])
    if (line.done) throw Error('Inference process exited')
    const reply = JSON.parse(line.value)
    if (reply.error) throw Error(reply.error)
    return reply
  } finally { clearTimeout(timeout) }
}

function currentResource(bot, action) {
  if (action.kind === 'pickup') return Boolean(bot.entities[action.target.entityId])
  const stand = new Vec3(action.stand.x, action.stand.y, action.stand.z)
  const target = new Vec3(action.target.x, action.target.y, action.target.z)
  const block = bot.blockAt(target)
  const ground = bot.blockAt(stand.offset(0,-1,0))
  const feet = bot.blockAt(stand)
  const head = bot.blockAt(stand.offset(0,1,0))
  return !(ground && ground.boundingBox !== 'block' || feet?.boundingBox === 'block' || head?.boundingBox === 'block'
    || action.kind === 'harvest' && block && block.name !== 'oak_log')
}

async function resourcePool({observed, actions, goal, history, expert, mode, budget, request, modelVersion, validate, calibration}) {
  const failures = history.filter(entry => !entry.ok)
  const failed = failures.at(-1)
  const actionsById = new Map(actions.map(action => [candidateId('resource', resourceAction(action)), action]))
  const entries = [...actionsById].map(([id, action]) => ({id, skill:action.kind, feature:action.feature}))
  const {proposals} = request ? await request({operation:'propose', vector:observed.visible.vector,
    candidates:entries, limit:Math.max(8,budget)}) : {proposals:[]}
  const policy = new Map()
  for (const {id, policyScore} of proposals) {
    if (!actionsById.has(id) || policy.has(id) || !Number.isFinite(policyScore)) throw Error('Invalid resource proposal ID or score')
    policy.set(id, policyScore)
  }
  const byCost = [...actions].sort((a,b) => a.ruleCost-b.ruleCost)
  const proposal = action => ({action:resourceAction(action),
    dependencies:action.kind === 'pickup' ? ['live-drop'] : ['approach-position', 'locally-visible-target']})
  const pool = buildPool(observed, {
    policy:[...policy].map(([id, policyScore]) => ({...proposal(actionsById.get(id)), policyScore})),
    goal:byCost.filter(action => action.kind !== 'explore').map(proposal),
    information:byCost.filter(action => action.kind === 'explore').map(proposal),
    recovery:failed ? byCost.filter(action => action.id !== failed.id).map(proposal) : []
  }, action => {
    const id = candidateId('resource',action)
    const original = actionsById.get(id)
    if (!original || !validate(original)) throw Error('Resource candidate no longer available')
    if (failures.some(entry => entry.candidateId === id && entry.version === observed.version)) {
      throw Error('Failed at this observation version')
    }
    return action
  }, budget)
  const {predictions} = await safeForecast(pool.candidates,modelVersion,async()=> request ? await request({operation:'forecast', vector:observed.visible.vector,
    candidates:pool.candidates.map(({id,action}) => ({id,skill:action.skill,feature:actionsById.get(id).feature}))})
    : {predictions:pool.candidates.map(({id}) => ({id,supported:false,reason:'no-checkpoint'}))})
  const aligned = alignPredictions(pool.candidates,predictions,modelVersion)
  const outcomes = new Map(aligned.filter(result => result.supported).map(({id,result}) => [id,result]))
  const permitted = pool.candidates.filter(candidate => validate(actionsById.get(candidate.id)))
  const preferred = !proposals.length ? actions[expert] : actionsById.get(proposals[0].id)
  const exploration = permitted.filter(candidate => candidate.action.skill === 'explore')
  const acquisition = permitted.filter(candidate => candidate.action.skill !== 'explore')
  const explore = exploration.length && (preferred?.kind === 'explore' || !acquisition.length)
  const ranked = explore ? exploration : acquisition
  const legacyBest = ranked.reduce((winner, candidate) => {
    const score = ({id}) => {
      const result = outcomes.get(id)
      const utility = result ? 3*result.probability-2*result.durationSeconds/20 : 0
      if (explore) return policy.get(id) ?? -actionsById.get(id).ruleCost
      if (mode === 'prediction') return utility
      if (mode === 'jepa' || mode === 'direct') return (policy.get(id) ?? -Infinity)+utility
      return policy.get(id) ?? -actionsById.get(id).ruleCost
    }
    return !winner || score(candidate) > score(winner) ? candidate : winner
  }, null)
  let selection={}
  let best=legacyBest
  if(['policy','prediction','hybrid'].includes(mode)) {
    const policyRank=[...permitted].sort((a,b)=>
      Number((b.action.skill==='explore')===Boolean(explore))-Number((a.action.skill==='explore')===Boolean(explore)) ||
      (policy.get(b.id)??-actionsById.get(b.id).ruleCost)-(policy.get(a.id)??-actionsById.get(a.id).ruleCost))
    selection=selectPredicted({candidates:permitted,predictions:aligned.filter(p=>permitted.some(c=>c.id===p.id)),
      policyOrder:policyRank.map(c=>c.id),mode,calibration,readout:result=>{
        if(!Number.isFinite(result.probability)||result.probability<0||result.probability>1||
          !Number.isFinite(result.durationSeconds)||result.durationSeconds<0) throw Error('invalid-resource-outcome')
        return {progress:3*result.probability,time:2*result.durationSeconds/20,constraint:0,risk:0,information:0}
      }})
    best=selection.selected
  }

  return {...pool, ...selection, predictions:aligned, selected:best && actionsById.get(best.id),
    poolSelectionId:best?.id ?? null, reason:selection.selectionMode ? selection.fallbackReason??selection.selectionMode : best ? explore ? 'exploration-gate' : 'resource-branch-ranking' : 'no-live-candidate',
    goal:{quantities:{[goal.item]:goal.count}, preserve:{}, recognitionComplete:true}}
}

function resourceObservation(o, history) {
  const visible = {vector:o.vector, position:o.p, inventory:o.inventory, logs:o.logs,
    drops:o.drops.map(({id,position}) => ({id,...coordinates(position)})),
    knownTerrain:[...o.cells].sort(), lastFailure:history.findLast(entry => !entry.ok)?.error ?? null}
  const {position, inventory, drops, knownTerrain} = visible
  return observation('resource', visible, ['terrain-outside-observation'],
    {position, inventory, drops, knownTerrain, logs:o.logs.map(coordinates)})
}

function resourceRecord(runDir, row, step, observed, experiment, action, result, reason, elapsedMs, extra = {}) {
  const {selected, ...pool} = experiment
  const executed = action.kind ? resourceAction(action) : action
  recordDecision(runDir, {...pool, ...extra, observation:observed, episode:row.episodeId, step,
    selectedId:candidateId('resource',executed), reason, execution:executed, feedback:result, elapsedMs})
}

module.exports = {resourceAction, resourceRequest, currentResource, resourcePool, resourceObservation, resourceRecord}
