const {candidateId, alignPredictions}=require('./scripts/jepa_shared/decision')

function craftState(input) {
  const state={inventory_known:Number(input.inventory!=null),workbench:Number(Boolean(input.workbench))}
  for(const {name,count} of input.inventory ?? []) {
    const key='item:'+name
    state[key]=(state[key] ?? 0)+count
  }
  for(const {item} of input.queries) state['queried:'+item]=1
  return state
}

function craftActions(input,space,goal) {
  const items=new Set(space.items)
  const queried=new Set(input.queries.map(({item})=>item))
  const possible=new Set([...Object.keys(goal?.targets ?? {}),...Object.keys(goal?.preserve ?? {}),
    ...input.queries.flatMap(({recipes})=>recipes.flatMap(({ingredients})=>ingredients.map(({item})=>item))),
    ...(input.inventory ?? []).map(({name})=>name)])
  const recipes=[...possible].filter(item=>items.has(item) && !queried.has(item))
    .map(item=>({skill:'recipes',item}))
  const crafts=space.recipes.flatMap(({item,recipeId,version,max,stations})=>
    stations.flatMap(station=>[...new Set([1,max])].map(repetitions=>
      ({skill:'craft',item,recipeId,version,repetitions,station}))))
  return [{skill:'inventory'},...recipes.slice(0,24),...crafts].slice(0,64)
}

async function forecast(worker,observed,domain,state,instruction,candidates,version,signal) {
  const {predictions}=await worker.request({domain,state,instruction,
    candidates:candidates.map(({id,action})=>({id,action}))},signal)
  return {predictions:alignPredictions(candidates,predictions,version),
    order:predictions.map(({id})=>id)}
}

async function proposeCraft(worker,observed,space,goal,version,signal,budget) {
  const input=observed.visible
  const candidates=craftActions(input,space,goal).map(action=>({id:candidateId(observed.branch,action),action}))
  const result=await forecast(worker,observed,'craft',craftState(input),input.instruction,candidates,version,signal)
  const byId=new Map(candidates.map(({id,action},index)=>[id,{action,score:result.predictions[index].result.score}]))
  const choices=result.order.slice(0,Math.max(8,budget)).map(id=>byId.get(id))
  return {candidates:choices,reference:choices.slice(0,4)}
}

function resourceRules({operation,candidates}) {
  if(operation==='propose') return {proposals:[]}
  return {predictions:candidates.map(({id})=>({id,supported:false,reason:'resource-domain-not-trained'}))}
}

module.exports={craftState,forecast,proposeCraft,resourceRules}
