const {buildPool,candidateId,fingerprint,alignPredictions}=require('./scripts/jepa_shared/decision')
const {forecast}=require('./multitask')
const {selectPredicted,safeForecast}=require('./scripts/jepa_shared/selection')
const {taskOutcome}=require('./scripts/jepa_shared/outcome_readout')

// Executable actions retain their exact parameters. The model sees its trained skill vocabulary.
async function skillPool({observed,goal,choices,budget,worker,features,instruction,version,signal,mode='pool',selectionMode,calibration}) {
  const byId=new Map()
  const sources={policy:[],goal:[],information:[],recovery:[]}
  for(const option of choices) {
    const id=candidateId(observed.branch,option.action)
    if(!byId.has(id)) byId.set(id,option)
    for(const source of option.sources ?? ['goal'])
      sources[source].push({action:option.action,dependencies:option.dependencies ?? []})
  }
  const pool=buildPool(observed,sources,action=>{
    const option=byId.get(candidateId(observed.branch,action))
    if(option.rejected) throw Error(option.rejected)
    if(!option.command||!option.guard()) throw Error('skill-precondition-changed')
    return {command:option.command}
  },budget)
  const semantic=new Map(), binding=new Map()
  const unsupported=candidate=>{
    const option=byId.get(candidate.id)
    return {id:candidate.id,supported:false,reason:!worker?'checkpoint-does-not-support-domain':
      option.unsupported ?? 'skill-not-in-model-vocabulary'}
  }
  if(worker&&mode!=='legacy') for(const candidate of pool.candidates) {
    const action=byId.get(candidate.id).modelAction
    if(!action) continue
    const id=fingerprint(action)
    semantic.set(id,{id,action})
    binding.set(candidate.id,id)
  }
  const projections=new Map()
  if(semantic.size) {
    const response=await safeForecast([...semantic.values()],version,()=>
      forecast(worker,observed,observed.branch,features,instruction,[...semantic.values()],version,signal),signal)
    for(const {id,...prediction} of response.predictions) {
      if(prediction.supported&& !prediction.result.taskOutcome &&
        (!Number.isFinite(prediction.result.score)||!Array.isArray(prediction.result.latent)))
        Object.assign(prediction,{supported:false,reason:'invalid-shared-skill-forecast'})
      projections.set(id,prediction)
    }
  }
  const predictions=alignPredictions(pool.candidates,pool.candidates.map(candidate=>{
    const modelId=binding.get(candidate.id)
    return modelId ? {id:candidate.id,...projections.get(modelId)} :
      mode==='legacy' ? {id:candidate.id,supported:false,reason:'legacy-selection'} : unsupported(candidate)
  }),version)
  const ranking=new Map(predictions.filter(p=>p.supported).map(p=>[p.id,p.result.score]))
  const orderByLegacy=new Map([...byId.keys()].map((id,index)=>[id,index]))
  const valid=pool.candidates.filter(({id})=>{
    try {return byId.get(id).guard()} catch {return false}
  })
    .sort((a,b)=>orderByLegacy.get(a.id)-orderByLegacy.get(b.id))
  const priority=id=>byId.get(id).priority ?? 0
  const ranked=[...valid].sort((a,b)=>priority(a.id)-priority(b.id)||
    Number(ranking.has(b.id))-Number(ranking.has(a.id))||
    (ranking.get(b.id) ?? 0)-(ranking.get(a.id) ?? 0))
  let winner=mode==='pool'?ranked[0]:valid[0]
  let selection={}
  if(selectionMode) {
    const prior=mode==='pool'?ranked:valid
    selection=selectPredicted({candidates:valid,predictions:predictions.filter(p=>valid.some(c=>c.id===p.id)),
      policyOrder:prior.map(c=>c.id),mode:selectionMode,calibration,readout:taskOutcome})
    winner=selection.selected
  }
  const compared=winner&&ranking.has(winner.id)&&valid.some(candidate=>
    candidate.id!==winner.id&&ranking.has(candidate.id)&&priority(candidate.id)===priority(winner.id))
  const {option,reason}=winner?{option:byId.get(winner.id),reason:mode==='pool'&&compared?
    'coverage-model-ranking':byId.get(winner.id).reason ?? 'verified-skill-precondition'}:
    {option:{command:'say BLOCKED'},reason:'no-current-executable-candidate'}
  return {...option,decision:{observation:observed,goal,...pool,...selection,selected:undefined,predictions,selectedId:winner?.id ?? null,
    ...(mode==='shadow'?{shadowSelectedId:ranked[0]?.id ?? null}:{}),reason}}
}

module.exports={skillPool}
