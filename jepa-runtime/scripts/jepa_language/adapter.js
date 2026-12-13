const { createHash } = require('node:crypto')
const {isTerminal} = require('../jepa_shared/decision')
const { version: dataVersion } = require('minecraft-data/package.json')

const GAME_VERSION = '1.21.11'
const MAX_REPETITIONS = 64
const SKILLS = ['inventory', 'recipes', 'craft', 'DONE', 'BLOCKED']
const sha256 = value => createHash('sha256').update(value).digest('hex')
const itemName = /^[a-z0-9_]+$/

function catalogFor(registry) {
  return {
    gameVersion: GAME_VERSION,
    dataVersion,
    items: Object.values(registry.items).map(({name, displayName, stackSize}) =>
      ({name, displayName, stackSize})).sort((a, b) => a.name.localeCompare(b.name))
  }
}

function counts(slots) {
  const result = {}
  for (const {name, count} of slots) {
    if (itemName.test(name ?? '') && Number.isInteger(count) && count > 0) result[name] = (result[name] ?? 0) + count
  }
  return result
}

function materials(entries) {
  return entries.map(({item, count, metadata}) => ({item, count, ...(metadata == null ? {} : {metadata})}))
}

function recipeView({index, outputCount, requiresWorkbench, ingredients, returns, supportedByCraft}) {
  return {index, outputCount, requiresWorkbench, ingredients: materials(ingredients),
    returns: returns ? materials(returns) : null, supportedByCraft}
}

function queryResult(item, recipes, source) {
  const data = {item, source, recipes: recipes.map(recipeView)}
  return {...data, version: sha256(JSON.stringify(data))}
}

function observeResult(state, action, result) {
  const queries = {...state.queries}
  if (action.skill === 'recipes' && result.ok) {
    queries[action.item] = queryResult(action.item, result.recipes, 'recipes')
  }
  if (result.errorCode === 'RECIPE_SELECTION_REQUIRED' && result.availableRecipes?.length) {
    const item = result.target.item
    queries[item] ??= queryResult(item, result.availableRecipes, 'availableRecipes')
  }
  const feedback = {skill: action.skill, item: action.item ?? null, ok: !!result.ok,
    errorCode: result.errorCode ?? null, completedExecutions: result.completedExecutions ?? null,
    producedCount: result.producedCount ?? null}
  return {queries, history: [...state.history, feedback]}
}

function policyInput(instruction, state) {
  const inventory = slots => slots?.map(({name, count, metadata, flags}) =>
    ({name, count, ...(metadata == null ? {} : {metadata}), ...(flags?.length ? {special:true} : {})})) ?? null
  return {instruction, inventory: inventory(state.inventory), initialInventory: inventory(state.initialInventory),
    workbench: state.workbench ?? null,
    queries: Object.values(state.queries).map(({item, recipes, source, version}) =>
      ({item, recipes: recipes.map(recipeView), source, version})),
    history: state.history.map(({skill, item, ok, errorCode, completedExecutions, producedCount}) =>
      ({skill, item, ok, errorCode, completedExecutions, producedCount}))}
}

function maxExecutions(input, recipe, stackSizes) {
  if (!input.inventory || !recipe.supportedByCraft || (recipe.requiresWorkbench && input.workbench !== true)) return 0
  const available = counts(input.inventory)
  const demands = {}
  let max = MAX_REPETITIONS
  for (const {item, count, metadata} of recipe.ingredients) {
    demands[item] = (demands[item] ?? 0) + count
    if (metadata != null) {
      const matching = input.inventory.filter(slot => slot.name === item && (slot.metadata ?? 0) === metadata)
      max = Math.min(max, Math.floor((counts(matching)[item] ?? 0) / count))
    }
  }
  for (const [item, amount] of Object.entries(demands)) max = Math.min(max, Math.floor((available[item] ?? 0) / amount))
  if (!max) return 0
  const slots = input.inventory.map(slot=>({...slot,metadata:slot.metadata ?? 0}))
  const products = [{item:recipe.item,count:recipe.outputCount}, ...recipe.returns ?? []]
  for (let n = 1; n <= max; n++) {
    for (const ingredient of recipe.ingredients) {
      let remaining = ingredient.count
      for (const slot of slots) {
        if (slot.name !== ingredient.item || (ingredient.metadata != null && ingredient.metadata !== slot.metadata)) continue
        const consumed = Math.min(remaining,slot.count)
        slot.count -= consumed
        remaining -= consumed
        if (!remaining) break
      }
      if (remaining) return n-1
    }
    for (const product of products) {
      let remaining = product.count
      const size = stackSizes.get(product.item) || 64
      for (const slot of slots) {
        if (!slot.count || slot.name !== product.item || slot.special || (product.metadata ?? 0) !== slot.metadata) continue
        const added = Math.min(remaining,Math.max(0,size-slot.count))
        slot.count += added
        remaining -= added
        if (!remaining) break
      }
      while (remaining) {
        const slot = slots.find(slot=>!slot.count)
        if (!slot && slots.length >= 36) return n-1
        const added = Math.min(size,remaining)
        const next = {name:product.item,count:added,metadata:product.metadata ?? 0,special:false}
        if (slot) Object.assign(slot,next)
        else slots.push(next)
        remaining -= added
      }
    }
  }
  return max
}

function actionSpace(input, catalog) {
  const stackSizes = new Map(catalog.items.map(({name, stackSize}) => [name, stackSize]))
  return {
    items: catalog.items.map(({name}) => name),
    recipes: input.queries.flatMap(query => query.recipes.flatMap(recipe => {
      const max = maxExecutions(input, {...recipe, item: query.item}, stackSizes)
      const stations = recipe.requiresWorkbench ? ['table'] : input.workbench ? ['hand','table'] : ['hand']
      return max ? [{item: query.item, recipeId: recipe.index, version: query.version, max, stations}] : []
    }))
  }
}

function commandFor(action, space) {
  if (!action || typeof action !== 'object' || Array.isArray(action)) throw Error('Invalid action')
  const exactKeys = (...keys) => Object.keys(action).length === keys.length && keys.every(key => Object.hasOwn(action, key))
  if (exactKeys('skill')) {
    if (action.skill === 'inventory') return 'inventory slots'
    if (isTerminal(action)) return `say ${action.skill}`
  }
  if (action.skill === 'recipes' && exactKeys('skill', 'item') && space.items.includes(action.item)) return `recipes ${action.item}`
  if (action.skill === 'craft' && exactKeys('skill', 'item', 'recipeId', 'version', 'repetitions', 'station')) {
    const recipe = space.recipes.find(r => r.item === action.item && r.recipeId === action.recipeId && r.version === action.version)
    if (recipe && recipe.stations.includes(action.station) && Number.isInteger(action.repetitions) &&
        action.repetitions >= 1 && action.repetitions <= recipe.max) {
      return `craft ${action.item} ${action.repetitions} ${action.station} ${action.recipeId}`
    }
  }
  throw Error('Action outside current command contract')
}

module.exports = {GAME_VERSION, MAX_REPETITIONS, SKILLS, sha256, catalogFor, counts, policyInput, observeResult, actionSpace, commandFor}
