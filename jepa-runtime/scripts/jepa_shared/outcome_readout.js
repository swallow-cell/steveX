// A shared latent vector or a learned ranking score is not a task outcome.
// Future readout heads must supply this versioned, named contract explicitly.
function taskOutcome(result) {
  const out=result?.taskOutcome
  if(out?.schemaVersion!==1) throw Error('named-task-outcome-head-unavailable')
  const {progressDelta,informationGain,constraintCost,durationSeconds,failureProbability}=out
  if(![progressDelta,informationGain,constraintCost,durationSeconds,failureProbability].every(Number.isFinite)||
    informationGain<0||constraintCost<0||durationSeconds<0||failureProbability<0||failureProbability>1)
    throw Error('invalid-task-outcome')
  return {progress:progressDelta,information:informationGain,constraint:constraintCost,
    time:durationSeconds/20,risk:failureProbability}
}
module.exports={taskOutcome}
