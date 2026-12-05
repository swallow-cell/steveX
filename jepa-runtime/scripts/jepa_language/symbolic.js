const {MAX_REPETITIONS} = require('./adapter')
const BUDGET = 12000
const count = (inventory, item) => inventory[item] ?? 0
function change(inventory, recipe, times) {
  const next = {...inventory}
  for (const {item, count: amount} of recipe.ingredients) next[item] = count(next, item) - amount * times
  next[recipe.item] = count(next, recipe.item) + recipe.outputCount * times
  for (const {item, count: amount} of recipe.returns ?? []) next[item] = count(next, item) + amount * times
  return next
}

function dependencies(targets, env, workbench) {
  const result = new Map()
  function visit(item) {
    if (result.has(item)) return
    const recipes = (env.recipes.get(item) ?? []).filter(r => r.supportedByCraft && (workbench || !r.requiresWorkbench))
      .map(r => ({...r, item}))
    const unique = new Map()
    for (const recipe of recipes) {
      const key = JSON.stringify([recipe.outputCount, recipe.requiresWorkbench, recipe.ingredients.map(x => JSON.stringify(x)).sort(),
        recipe.returns?.map(x => JSON.stringify(x)).sort()])
      if (!unique.has(key)) unique.set(key, recipe)
    }
    result.set(item, [...unique.values()])
    for (const recipe of unique.values()) for (const ingredient of recipe.ingredients) visit(ingredient.item)
  }
  Object.keys(targets).forEach(visit)
  return result
}

function symbolicPlan(inventory, targets, preserve, env, workbench, preferred = {}, {fallback = true} = {}) {
  const wanted = {...preserve, ...targets}
  const reached = state => Object.entries(wanted).every(([item, n]) => count(state, item) === n)
  if (reached(inventory)) return {status: 'solved', plan: []}
  const recipes = dependencies(wanted, env, workbench)
  let visited = 0
  const spend = () => { if (++visited > BUDGET) throw Error('teacher-search-budget') }

  function* ensure(state, reserve, item, amount, active) {
    const missing = amount + count(reserve, item) - count(state.inventory, item)
    if (missing <= 0) { yield state; return }
    if (active.has(item) || state.plan.length >= 36) return
    const stack = new Set([...active, item])
    const choices = [...(recipes.get(item) ?? [])].sort((a, b) => {
      const rank = r => (preferred[item]?.includes(r.index) ? -1000 : 0) +
        r.ingredients.reduce((sum, x) => sum + Math.max(0, x.count - count(state.inventory, x.item) + count(reserve, x.item)), 0)
      return rank(a) - rank(b)
    })
    for (const recipe of choices) {
      spend()
      const times = Math.min(MAX_REPETITIONS, Math.ceil(missing / recipe.outputCount))
      if (Object.hasOwn(wanted, item) && count(state.inventory, item) + times * recipe.outputCount > wanted[item]) continue
      const ingredients = [...recipe.ingredients].sort((a, b) =>
        Number(count(state.inventory, b.item) - count(reserve, b.item) >= b.count * times) -
        Number(count(state.inventory, a.item) - count(reserve, a.item) >= a.count * times))
      function* prepare(index, current, held) {
        if (index === ingredients.length) {
          const next = {inventory: change(current.inventory, recipe, times), plan: [...current.plan, {recipe, times}]}
          if (count(next.inventory,item) > count(state.inventory,item)) yield* ensure(next,reserve,item,amount,active)
          return
        }
        const ingredient = ingredients[index]
        const required = ingredient.count * times
        for (const ready of ensure(current, held, ingredient.item, required, stack)) {
          yield* prepare(index + 1, ready, {...held, [ingredient.item]: count(held, ingredient.item) + required})
        }
      }
      yield* prepare(0, state, reserve)
    }
  }

  const goals = Object.entries(targets)
  function* finish(index, state, reserve) {
    if (index === goals.length) {
      if (reached(state.inventory)) yield state.plan
      return
    }
    const [item, amount] = goals[index]
    for (const ready of ensure(state, reserve, item, amount, new Set())) {
      yield* finish(index + 1, ready, {...reserve, [item]: amount})
    }
  }
  try {
    const plan = finish(0, {inventory, plan: []}, {...preserve}).next()
    if (!plan.done) return {status: 'solved', plan: plan.value}
    if (!fallback) return {status: 'unknown'}

    // Exhaustion of the backward-reachable inventory graph proves impossibility
    // within this crafting catalog. A capped search returns unknown.
    const relevant = [...recipes.keys()]
    const key = state => relevant.map(item => count(state, item)).join(',')
    const queue = [{inventory, plan: []}]
    const seen = new Set([key(inventory)])
    const all = [...recipes.values()].flat()
    for (let i = 0; i < queue.length; i++) {
      spend()
      const current = queue[i]
      for (const recipe of all) {
        if (recipe.ingredients.some(x => count(current.inventory, x.item) < x.count)) continue
        const next = change(current.inventory, recipe, 1)
        const id = key(next)
        if (seen.has(id)) continue
        const plan = [...current.plan, {recipe, times: 1}]
        if (reached(next)) return {status: 'solved', plan}
        seen.add(id)
        queue.push({inventory: next, plan})
      }
    }
    return {status: 'blocked', plan: []}
  } catch (error) {
    if (error.message !== 'teacher-search-budget') throw error
    return {status: 'unknown', plan: []}
  }
}

module.exports={symbolicPlan}
