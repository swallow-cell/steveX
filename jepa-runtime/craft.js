// Craft goal for the team coordinator: "合成 <count> 个 <item>".
//
// MineCollab's crafting tasks (type techtree) give every agent a share of the ingredients and ask for
// a finished item. The coordinator had no way to express that: its typed goals were smelt/escape/give/
// handoff/workflow/build. A craft goal is plain text on purpose, so it lands in JepaClient's crafting
// planner (the language tower), which is the path trained for recipes.
const PREFIX = '\u5408\u6210' // 合成
const pattern = new RegExp('^' + PREFIX + '\\s+(\\d{1,3})\\s*\u4e2a?\\s*([a-z0-9_]+)\\s*$', 'i')

function craftGoal(text, bot) {
  const match = pattern.exec(String(text || '').trim())
  if (!match) return null
  const count = Number(match[1])
  const item = match[2].toLowerCase()
  if (!Number.isInteger(count) || count < 1 || count > 64) return null
  const known = bot?.registry?.itemsByName?.[item]
  if (!known) return null
  return { item, count }
}

function craftText({ item, count } = {}) {
  return `${PREFIX} ${Number(count) || 1} \u4e2a ${String(item || '').toLowerCase()}`
}

module.exports = { craftGoal, craftText }
