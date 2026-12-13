const {alignPredictions}=require('./decision')

function selectionMode(mode='policy') {
  if(!['policy','prediction','hybrid'].includes(mode)) throw Error('Invalid selectionMode')
  return mode
}

async function safeForecast(candidates,version,forecast,signal) {
  try {
    const reply=await forecast()
    return {...reply,predictions:alignPredictions(candidates,reply.predictions,version)}
  }
  catch(error) {
    signal?.throwIfAborted()
    return {predictions:candidates.map(({id})=>({id,supported:false,modelVersion:version,
      reason:'forecast-error: '+error.message}))}
  }
}

function selectPredicted({candidates,predictions,policyOrder,mode='policy',readout,calibration}) {
  selectionMode(mode)
  const aligned=alignPredictions(candidates,predictions,'selection')
  const order=new Map(policyOrder.map((id,i)=>[id,i]))
  const policy=[...candidates].sort((a,b)=>(order.get(a.id)??Infinity)-(order.get(b.id)??Infinity))[0]
  const scores=candidates.map(candidate=>{
    const prediction=aligned.find(p=>p.id===candidate.id)
    let utility=null,unsupportedReason=prediction.reason
    if(prediction.supported) try {
      utility=readout(prediction.result,candidate)
      if(!utility || !Object.values(utility).every(Number.isFinite)) throw Error('non-finite utility')
    } catch(error) { unsupportedReason='outcome-readout: '+error.message; utility=null }
    const predictionScore=utility ? utility.progress+utility.information-utility.constraint-utility.time-utility.risk : null
    const policyScore=candidate.policyScore
    const hybridPolicyScore=-(order.get(candidate.id)??candidates.length)
    const calibrated=calibration && [calibration.policyScale,calibration.utilityScale,calibration.policyWeight,
      calibration.utilityWeight].every(Number.isFinite) && calibration.policyScale>0 && calibration.utilityScale>0
    const hybridScore=calibrated && predictionScore!==null ?
      calibration.policyWeight*hybridPolicyScore/calibration.policyScale+calibration.utilityWeight*predictionScore/calibration.utilityScale : null
    return {id:candidate.id,policyScore,hybridPolicyScore,policyRank:order.get(candidate.id)??null,utility,predictionScore,hybridScore,
      unsupportedReason:utility?null:unsupportedReason,finalScore:null}
  })
  const best=key=>scores.filter(s=>s[key]!==null).sort((a,b)=>b[key]-a[key] ||
    (order.get(a.id)??Infinity)-(order.get(b.id)??Infinity))[0]
  const predicted=best('predictionScore')
  let fallbackReason=null,selected=policy
  if(mode!=='policy') {
    const key=mode==='prediction'?'predictionScore':'hybridScore'
    // Partial support cannot silently remove information or recovery actions from competition.
    if(scores.some(s=>s.predictionScore===null)) fallbackReason='incomplete-outcome-support'
    else if(mode==='hybrid' && scores.some(s=>s.hybridScore===null)) fallbackReason='missing-hybrid-calibration-or-policy-score'
    else selected=candidates.find(c=>c.id===best(key)?.id)
  }
  for(const score of scores) score.finalScore=mode==='policy'||fallbackReason ?
    -(score.policyRank??scores.length) : mode==='prediction'?score.predictionScore:score.hybridScore
  return {selected,selectionMode:mode,effectiveMode:fallbackReason?'policy':mode,policySelectedId:policy?.id??null,
    predictionSelectedId:predicted?.id??null,selectedId:selected?.id??null,scores,fallbackReason,overrideReason:null,
    predictionChangedSelection:mode!=='policy'&&!fallbackReason&&selected?.id!==policy?.id}
}
module.exports={selectionMode,safeForecast,selectPredicted}
