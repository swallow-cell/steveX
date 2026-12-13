const {roles, opponentRoles, candidates} = require('./dash_and_dine_candidates')
const {candidateId} = require('./scripts/jepa_shared/decision')
const {forecast} = require('./multitask')

function dashAndDineGoal(goal, username) {
  if (!goal.includes("Craft food items and give them to your team's server to earn points.") ||
      !goal.includes('Following are all the points of interest and farms:')) return null
  if (/^Your team name is red_team\s*$/m.test(goal)) return roles[username] ?? null
  if (/^Your team name is blue_team\s*$/m.test(goal)) return opponentRoles[username] ?? null
  return null
}

async function planDashAndDine(bot, state, role, options) {
  const {inventory, worker, versions, budget, signal} = options
  const run = state.dining ??= {started: Date.now(), failures: new Map()}
  const pool = slots => {
    const time = Date.now()
    return candidates(bot, {queries: {'inventory slots': {result: {slots}}}}, role, run.failures,
      {time, remaining: 120_000 - (time - run.started), limit: budget})
  }
  const plan = pool(inventory())
  if (!plan.candidates.length) return {command: 'wait 10'}

  const {x, y, z} = bot.entity.position
  const observed = {x, y, z, health: bot.health, food: bot.food}
  for (const {name, count} of inventory()) observed['item:' + name] = (observed['item:' + name] ?? 0) + count
  const choices = plan.candidates.map(({command}) => {
    const action = {skill: 'command', command}
    return {id: candidateId('pillager', action), action}
  })
  const branch = plan.phase === 'harvest' ? 'multitask' : 'coverage'
  const version = versions[branch]
  const {predictions, order} = await forecast(await worker(branch), null, 'pillager',
    observed, state.goal, choices, version, signal)
  const selectedId = order[0]
  const selected = choices.find(choice => choice.id === selectedId).action.command
  return {
    command: selected,
    guard: () => pool(inventory()).candidates.some(candidate => candidate.command === selected),
    settle: result => {
      if (!result.ok) run.failures.set(selected, Date.now() + 2000)
    },
    decision: {domain: 'dash-and-dine', phase: plan.phase, branch, modelVersion: version, observed,
      candidates: choices, predictions: predictions.map(({id, result}) => ({id, score: result.score})), selectedId}
  }
}

module.exports = {dashAndDineGoal, planDashAndDine}
