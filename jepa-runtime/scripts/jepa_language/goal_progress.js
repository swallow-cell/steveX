// Learn which quantified mentions describe goals or protected inventory.
const fs = require('node:fs')
const path = require('node:path')
const {counts, sha256} = require('./adapter')
const {isTerminal} = require('../jepa_shared/decision')
const {symbolicPlan} = require('./symbolic')

const NUMBER = '[0-9]+|[零一二两三四五六七八九十百千]+'
const UNIT = '(?:个|件|把|根|块|张|组|枚|份|支|套|颗|面|辆)'
const BEFORE = new RegExp(`(${NUMBER})\\s*${UNIT}\\s*$`)
const AFTER = new RegExp(`^\\s*(?:[:：]\\s*)?(${NUMBER})(?:\\s*${UNIT})?`)
const ROLES = ['other', 'target', 'additional', 'preserve']
const escape = value => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

function quantity(value) {
  if (/^\d+$/.test(value)) return Number(value)
  const digits = '零一二三四五六七八九'
  let total = 0
  let digit = 0
  for (const char of value) {
    const unit = {十: 10, 百: 100, 千: 1000}[char]
    if (unit) {
      total += (digit || 1)*unit
      digit = 0
    } else digit = char === '两' ? 2 : digits.indexOf(char)
  }
  return total+digit
}

function mentionScanner(aliases) {
  const pattern = new RegExp(Object.keys(aliases).sort((a, b) => b.length-a.length || a.localeCompare(b))
    .map(alias => /^[a-z0-9_]+$/.test(alias) ? `(?<![a-z0-9_])${escape(alias)}(?![a-z0-9_])` : escape(alias))
    .join('|'), 'giu')
  return text => {
    const all = [...text.matchAll(pattern)].flatMap(match => {
      const items = aliases[match[0].toLowerCase()]
      return items.length === 1 ? [{item: items[0], start: match.index, end: match.index+match[0].length}] : []
    })
    const mentions = []
    for (const match of all) {
      const prior = mentions.at(-1)
      if (prior?.item === match.item && /^[\s（(]*$/.test(text.slice(prior.end, match.start))) {
        prior.end = match.end
      } else mentions.push(match)
    }
    return mentions.flatMap(({item,start,end}) => {
      const left = (text.slice(0,start).split(/[。；;！？!?,，、]/).at(-1) ?? '').slice(-45)
      const right = (text.slice(end).split(/[。；;！？!?,，、]/)[0] ?? '').slice(0,30)
      const following = AFTER.exec(right.replace(/^\)\s*/, '').replace(/^）\s*/, ''))
      const preceding = BEFORE.exec(left)
      const number = following ?? preceding
      if (!number) return []
      const count = quantity(number[1])
      if (!Number.isSafeInteger(count) || count < 1 || count > 4096) return []
      const suffix = following ? right.slice(following[0].length) : right
      const prefix = preceding && !following ? left.slice(0,-preceding[0].length) : left
      const relative = /(?:再做|再制作|额外|新增|追加|再合成|另外做)[\s\u4e00-\u9fff]{0,7}$/.test(prefix)
      const preserve = /(?:保留|保护|别消耗|不要消耗|不许消耗|不得消耗|不能消耗)[\s\u4e00-\u9fff]{0,8}$/.test(prefix)
        || /^(?:\s)*(?:留着|保留|不要消耗|别消耗|不动)/.test(suffix)
      const target = /(?:制作|做出|合成|拥有|持有|达到|备齐|交付|需要|做)[\s\u4e00-\u9fff]{0,12}$/.test(prefix)
      const features = [1, Number(relative), Number(preserve), Number(target), Number(!!following),
        Number(/(?:现有|已有|背包里的|背包中原有)\s*$/.test(prefix)),
        Number(/(?:最终|最后|恰好|正好|只要)/.test(prefix)), Number(/^(?:\s)*(?:个|件|把|根|块)/.test(right))]
      return [{item,count,features,decimal:/^\d+$/.test(number[1])}]
    })
  }
}

function fitHead(examples) {
  const weights = ROLES.map(() => Array(examples[0].features.length).fill(0))
  for (let epoch = 0; epoch < 32; epoch++) {
    for (const {features, role} of examples) {
      const probs = predict(weights, features)
      for (let i = 0; i < weights.length; i++) {
        const delta = (probs[i] - Number(i === role))*0.04
        for (let j = 0; j < features.length; j++) weights[i][j] -= delta*features[j]
      }
    }
  }
  return weights
}

function predict(weights, features) {
  const logits = weights.map(row => row.reduce((sum, weight, i) => sum+weight*features[i], 0))
  const peak = Math.max(...logits)
  const exp = logits.map(logit => Math.exp(logit-peak))
  const total = exp.reduce((sum, value) => sum+value, 0)
  return exp.map(value => value/total)
}

function infer(head, input, scan) {
  const initial = counts(input.initialInventory ?? [])
  const result = {targets:{}, preserve:{}}
  const mentions = scan(input.instruction)
  const decimals = input.instruction.match(/\d+/g) ?? []
  if (decimals.length > mentions.filter(mention => mention.decimal).length) return null
  for (const {item,count,features} of mentions) {
    const probs = predict(head.weights, features)
    const role = probs.indexOf(Math.max(...probs))
    if (!role || probs[role] < 0.62) continue
    const key = ROLES[role] === 'preserve' ? 'preserve' : 'targets'
    const amount = ROLES[role] === 'additional' ? (initial[item] ?? 0)+count : count
    if (result[key][item] !== undefined && result[key][item] !== amount) return null
    result[key][item] = amount
  }
  if (Object.entries(result.preserve).some(([item,count]) =>
    result.targets[item] !== undefined && result.targets[item] !== count)) return null
  return result
}

function frontier(input, recipes, targets, preserve, inventory, modelChoices) {
  const candidates = new Map()
  const lexicalRoots = name => new Set(name.split('_').filter(word => word.length >= 3))
  const woodFamily = /^(.*)_(?:planks|log|wood|stem|hyphae)$/
  const inStockWood = new Set(Object.keys(inventory).flatMap(name => woodFamily.exec(name)?.[1] ?? []))
  const inventoryRoots = new Set(Object.keys(inventory).flatMap(item => [...lexicalRoots(item)]))
  const goalRoots = new Set(Object.keys(targets).flatMap(item => [...lexicalRoots(item)]))
  const modelQueries = modelChoices.filter(({action}) => action.skill === 'recipes').map(({action}) => action.item)
  const visited = new Map()
  function visit(item, amount, depth) {
    if (depth > 6 || (visited.get(item) ?? Infinity) <= depth) return
    visited.set(item, depth)
    if (!recipes.has(item)) {
      const roots = [...lexicalRoots(item)]
      const wood = woodFamily.exec(item)?.[1]
      const namedResource = wood ? inStockWood.has(wood) : roots.some(word => inventoryRoots.has(word))
      const nameOfGoal = roots.some(word => goalRoots.has(word))
      const idx = modelQueries.indexOf(item)
      const score = 3*Number(namedResource) + Number(nameOfGoal) + (idx === -1 ? 0 : (4-idx)/4)
        - depth*.18 - (wood && !namedResource ? 2 : 0)
      candidates.set(item, score)
      return
    }
    const missing = Math.max(0, amount-(inventory[item] ?? 0))
    for (const recipe of recipes.get(item)) {
      if (!recipe.supportedByCraft || (recipe.requiresWorkbench && !input.workbench)) continue
      const repetitions = Math.max(1, Math.ceil(missing/recipe.outputCount))
      for (const part of recipe.ingredients) {
        const required = part.count*repetitions+(preserve[part.item] ?? 0)
        if ((inventory[part.item] ?? 0) < required) visit(part.item, required, depth+1)
      }
    }
  }
  for (const [item, amount] of Object.entries(targets)) {
    if ((inventory[item] ?? 0) !== amount) visit(item, amount, 0)
  }
  return [...candidates].sort((a, b) => b[1]-a[1]).map(([item]) => ({skill:'recipes', item}))
}

function unknownDependencies(input, targets) {
  const byItem = new Map(input.queries.filter(query => query.source === 'recipes').map(query => [query.item, query.recipes]))
  const seen = new Set()
  const unknown = []
  function visit(item) {
    if (seen.has(item)) return
    seen.add(item)
    if (!byItem.has(item)) {
      unknown.push(item)
      return
    }
    for (const recipe of byItem.get(item)) {
      if (recipe.supportedByCraft && (input.workbench || !recipe.requiresWorkbench)) {
        for (const ingredient of recipe.ingredients) visit(ingredient.item)
      }
    }
  }
  Object.keys(targets).forEach(visit)
  return unknown
}

function visibleCandidates(input, space, modelChoices, goals) {
  if (!goals || !Object.keys(goals.targets).length) return []
  if (!input.inventory) return [{skill:'inventory'}]
  const {targets, preserve} = goals
  const recipes = new Map(input.queries.map(query => [query.item, query.recipes]))
  const pending = Object.keys(targets).filter(item => !recipes.has(item))
  if (pending.length) return pending.map(item => ({skill:'recipes', item}))
  const inventory = counts(input.inventory)
  const plan = symbolicPlan(inventory, targets, preserve, {recipes}, input.workbench, {}, {fallback:false})
  if (plan.status === 'solved') {
    if (!plan.plan.length) return [{skill:'DONE'}]
    const {recipe, times} = plan.plan[0]
    const visible = input.queries.find(query => query.item === recipe.item)
    const legal = space.recipes.find(candidate => candidate.item === recipe.item && candidate.recipeId === recipe.index)
    const previous = modelChoices[0]?.action
    if (Object.keys(targets).length === 1 && !Object.keys(preserve).length
      && previous?.skill === 'craft' && previous.item === recipe.item && targets[previous.item]) {
      const baseRecipe = visible?.recipes.find(candidate => candidate.index === previous.recipeId)
      if (baseRecipe && (inventory[previous.item] ?? 0)+baseRecipe.outputCount*previous.repetitions === targets[previous.item]) {
        return [previous]
      }
    }
    if (visible && legal) return [{skill:'craft', item:recipe.item, recipeId:recipe.index,
      version:visible.version, repetitions:Math.min(times,legal.max),
      station:recipe.requiresWorkbench ? 'table' : 'hand'}]
  }
  const next = frontier(input, recipes, targets, preserve, inventory, modelChoices)
  if (next.length || !/\bBLOCKED\b/i.test(input.instruction)) return next
  const missing = unknownDependencies(input, {...targets, ...preserve})
  if (missing.length) return missing.map(item => ({skill:'recipes',item}))
  if (symbolicPlan(inventory, targets, preserve, {recipes}, input.workbench).status === 'blocked') {
    return [{skill:'BLOCKED'}]
  }
  return []
}

function goalProgress(head, {single = false} = {}) {
  if (head.schema !== 1 || head.weights.length !== ROLES.length) throw Error('Incompatible goal progress head')
  const scan = mentionScanner(head.aliases)
  const propose = (input, space, original) => {
    const goals = infer(head, input, scan)
    if (!goals || Object.keys(goals.targets).length < (single ? 1 : 2)) return {goals, generated:[], active:false}
    const generated = visibleCandidates(input, space, original, goals)
    const inventory = counts(input.inventory ?? [])
    const incomplete = !input.inventory || Object.entries({...goals.preserve, ...goals.targets})
      .some(([item, amount]) => (inventory[item] ?? 0) !== amount)
    return {goals, generated, active:true, incomplete}
  }
  const legacy = (input, space, original) => {
    const {generated, active, incomplete} = propose(input, space, original)
    if (!active) return original
    const proposed = generated.slice(0,1).map(action => ({action, score:1}))
    const candidates = [...proposed, ...original.filter(({action}) =>
      (!isTerminal(action) || (!incomplete && action.skill === 'DONE')))]
    return [...new Map(candidates.map(choice => [JSON.stringify(choice.action), choice])).values()].slice(0,4)
  }
  return Object.assign(legacy, {propose})
}

function loadGoalProgress(file, options) {
  return goalProgress(JSON.parse(fs.readFileSync(file)), options)
}

function loadGoalRequirements(file) {
  const head = JSON.parse(fs.readFileSync(file))
  if (head.schema !== 1 || head.weights.length !== ROLES.length) throw Error('Incompatible goal progress head')
  const scan = mentionScanner(head.aliases)
  return input => infer(head, input, scan)
}

module.exports = {loadGoalProgress, loadGoalRequirements}
