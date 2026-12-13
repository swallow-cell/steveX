const {Vec3}=require('vec3')
const {observe,teacher,success,overlapsPlayer}=require('./scripts/jepa/task')
const {sensor,candidates,ruleIndex}=require('./scripts/jepa/observation')
const {candidateId,alignPredictions}=require('./scripts/jepa_shared/decision')
const {resourcePool,resourceObservation,currentResource}=require('./scripts/jepa_shared/resource_adapter')
const {safeForecast}=require('./scripts/jepa_shared/selection')

const point = ({x,y,z}) => new Vec3(x,y,z)
const coords = ({x,y,z}) => `${x} ${y} ${z}`
const goto = p => 'goto '+coords(p)
const free = (bot,p) => bot.blockAt(p.offset(0,-1,0))?.boundingBox==='block'
  && bot.blockAt(p)?.name==='air' && bot.blockAt(p.offset(0,1,0))?.name==='air'

function craftSteps(bot, skill, view, rejected) {
  const p=bot.entity.position
  const basic={make_planks:'craft oak_planks 1 hand',make_sticks:'craft stick 1 hand',
    make_table:'craft crafting_table 1 hand'}
  if (basic[skill]) return [{command:basic[skill]}]
  if (skill==='place_table') {
    const feet=p.floored()
    const support=[[2,0],[-2,0],[0,2],[0,-2],[1,0],[-1,0],[0,1],[0,-1]]
      .map(([x,z])=>feet.offset(x,-1,z))
      .filter(v=>!rejected.has(coords(v)) && free(bot,v.offset(0,1,0)) && !overlapsPlayer(p,v.offset(0,1,0)))
      .sort((a,b)=>a.offset(.5,1,.5).distanceTo(p)-b.offset(.5,1,.5).distanceTo(p))[0]
    if(!support) return []
    const placementKey=coords(support)
    return [{command:'equip crafting_table',placementKey}, {command:'look at '+coords(support.offset(.5,.99,.5)),placementKey},
      {command:'right click',placementKey,guard:()=>bot.heldItem?.name==='crafting_table'
        && bot.blockAtCursor(4.5)?.position.equals(support) && free(bot,support.offset(0,1,0))}]
  }
  if (skill==='make_pickaxe') {
    const table=point(view.tables[0])
    const center=table.offset(.5,.5,.5)
    const inReach=()=>center.distanceTo(bot.entity.position.offset(0,bot.entity.eyeHeight||1.62,0))<=4.5
      && bot.blockAt(table)?.name==='crafting_table' && bot.canSeeBlock(bot.blockAt(table))
    const craft={command:'craft wooden_pickaxe 1 table',guard:inReach}
    if(inReach()) return [craft]
    const stand=[[1,0],[-1,0],[0,1],[0,-1]].map(([x,z])=>table.offset(x,0,z))
      .filter(v=>free(bot,v)).sort((a,b)=>a.distanceTo(p)-b.distanceTo(p))[0]
    return stand ? [{command:goto(stand),guard:()=>free(bot,stand)},craft] : []
  }
  return []
}

function resourceState(bot) {
  return {memory:{cells:new Map(),logs:new Map(),tick:0,origin:bot.entity.position.floored()},history:[],macro:null,placementFailures:new Set()}
}

function acquisitionSteps(bot, action, compact) {
  const valid=()=>currentResource(bot,action)
  if (action.kind==='pickup') return [{command:'collect '+action.target.entityId,guard:valid}]
  const steps=[]
  if(!bot.entity.position.floored().equals(point(action.stand))) steps.push({command:goto(action.stand),guard:valid})
  if(action.kind==='harvest') {
    steps.push({command:'dig '+coords(action.target),guard:valid})
    const missing=state=>observe(bot).inventory.oak_log<=state.before
    const drop=()=>Object.values(bot.entities).find(e=>e.name==='item'&&
      e.getDroppedItem?.()?.name==='oak_log'&&e.position.distanceTo(point(action.target).offset(.5,.5,.5))<2)
    steps.push({command:'wait 20',...(compact ? {when:state=>missing(state)&&!drop()} : {})},
      compact ? {resolve:()=>{const item=drop();return item && {command:'collect '+item.id,
        guard:()=>bot.entities[item.id]===item && item.getDroppedItem?.()?.name==='oak_log'}},when:state=>missing(state)&&!!drop()} :
        {command:'collect',when:missing})
  }
  return steps
}

function clearHarvestRay(bot, action) {
  if(action.kind!=='harvest') return true
  const stand=point(action.stand)
  const origin=stand.equals(bot.entity.position.floored()) ? bot.entity.position : stand.offset(.5,0,.5)
  const eye=origin.offset(0,bot.entity.eyeHeight||1.62,0)
  const target=point(action.target)
  return [.25,.5,.75].some(y=>{
    const ray=target.offset(.5,y,.5).minus(eye)
    const distance=ray.norm()
    if(distance<=0||distance>4.5) return false
    return bot.world.raycast(eye,ray.scaled(1/distance),distance)?.position.equals(target)===true
  })
}

function settle(bot,state,result) {
  const macro=state.macro
  const gain=observe(bot).inventory.oak_log-macro.before
  if(macro.candidate && (!result?.ok || macro.steps.length===0)) {
    const {candidate,id,version,started}=macro
    state.history.push({id:candidate.id,candidateId:id,version,gain,durationMs:Date.now()-started,
      ok:candidate.kind==='explore'?Boolean(result?.ok):gain>0,error:result?.errorCode ?? result?.error ??
        (candidate.kind!=='explore'&&gain<=0 ? 'NO_RESOURCE_GAIN':null)})
  }
  if(!result?.ok || !macro.steps.length) state.macro=null
}

async function planResource(bot,state,goal,config) {
  const old=observe(bot)
  while(state.macro?.steps[0]?.when && !state.macro.steps[0].when(state.macro)) {
    state.macro.steps.shift()
    settle(bot,state,{ok:true})
  }
  if(state.macro) {
    const next=state.macro.steps[0]
    const resolved=next.resolve ? next.resolve() : next
    return resolved && {...resolved,decision:state.macro.decision}
  }
  if(success(old,goal)) return {command:'say DONE',complete:()=>success(observe(bot),goal)}
  const skill=teacher(old,goal)
  const o=sensor(bot,state.history,config.remaining,state.memory)
  const observed=resourceObservation(o,state.history)
  if(skill!=='harvest_log') {
    const steps=craftSteps(bot,skill,old,state.placementFailures)
    if(!steps.length) return {command:'say BLOCKED'}
    const action={skill}
    const id=candidateId('resource',action)
    const candidates=[{id,action,sources:['goal'],dependencies:['resource-craft-preconditions'],policyScore:null,
      execution:{commands:steps.map(({command})=>command)}}]
    const reply=await safeForecast(candidates,config.modelVersion,()=>config.request({operation:'forecast',vector:o.vector,candidates:[{id,skill}]}))
    const predictions=alignPredictions(candidates,reply.predictions,config.modelVersion)
    const decision={observation:observed,goal:{quantities:{[goal.item]:goal.count},preserve:{},recognitionComplete:true},
      candidates,predictions,selectedId:id,reason:'single-goal-craft',selectionMode:config.mode,effectiveMode:'policy',
      fallbackReason:'single-candidate-without-task-outcome',policySelectedId:id,predictionSelectedId:null,predictionChangedSelection:false}
    state.macro={steps,before:old.inventory.oak_log,decision}
    return {...steps[0],decision}
  }
  const actions=candidates(o,state.history).filter(action=>!config.compact||clearHarvestRay(bot,action))
  if(!actions.length) return {command:'say BLOCKED'}
  const decision=await resourcePool({observed,actions,goal,history:state.history,expert:ruleIndex(actions),
    mode:config.mode ?? 'jepa',budget:config.budget,request:config.request,modelVersion:config.modelVersion,
    validate:action=>currentResource(bot,action),calibration:config.calibration})
  const {selected}=decision
  if(!selected) return {command:'say BLOCKED',decision}
  const steps=acquisitionSteps(bot,selected,config.compact)
  if(!steps.length) return {command:'say BLOCKED',decision}
  state.macro={steps,before:old.inventory.oak_log,candidate:selected,id:decision.poolSelectionId,
    version:observed.version,started:Date.now(),decision:{...decision,selected:undefined,observation:observed}}
  return {...steps[0],decision:{...decision,observation:observed}}
}

function resourceFeedback(bot,state,result) {
  if(!state.macro) return
  const step=state.macro.steps.shift()
  if(step.placementKey && !result?.ok) state.placementFailures.add(step.placementKey)
  if(step.placementKey && result?.ok && step.command==='right click') state.placementFailures.clear()
  settle(bot,state,result)
}

module.exports={resourceState,planResource,resourceFeedback}
