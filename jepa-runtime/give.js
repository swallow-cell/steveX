const { playerSlots } = require('../src/commands/slot_scope')

// Typed direct-give goal: one agent drops items to a teammate, the other collects.
// Goal text: 给予 {"role":"send"|"receive","peer":"Name","item":"stone","count":1..64}
const GIVE = '\u7ed9\u4e88'
// Bounded approach: a path that keeps failing must not turn one give into 600 steps. After this many
// walk attempts the sender drops from wherever it stands and lets the receiver walk to the item.
const MAX_WALKS = 12
const SEND_RANGE = 4.5

function giveGoal(text, bot) {
  const match = new RegExp('^' + GIVE + '\\s+(\\{.*\\})\\s*$', 's').exec(text)
  if (!match) return null
  const { role, peer, item, count } = JSON.parse(match[1]) ?? {}
  if (!['send', 'receive'].includes(role) || typeof peer !== 'string' || !/^[a-zA-Z0-9_]{1,16}$/.test(peer) ||
    peer.toLowerCase() === bot.username.toLowerCase() || typeof item !== 'string' || !/^[a-z0-9_]+$/.test(item) ||
    !Object.hasOwn(bot.registry.itemsByName, item) || !Number.isSafeInteger(count) || count < 1 || count > 64)
    throw Error('invalid give goal')
  return { role, peer, item, count }
}

function planGive(bot, state, goal) {
  const { role, peer, item, count } = goal
  const sending = role === 'send'
  const quantity = () => playerSlots(bot).slice(9, 45).reduce((total, slot) => total + (slot?.name === item ? slot.count : 0), 0)
  const task = (state.give ??= { start: Date.now(), initial: quantity(), given: 0, phase: 'approach', walks: 0, picks: 0, drops: 0 })
  // The drop's commit hook is not reached when the server answers the drop without a confirmation, so
  // "we already dropped and our own stack shrank" is the reliable completion signal.
  const complete = () => sending
    ? (task.phase === 'sent' || (task.drops > 0 && quantity() < count))
    : quantity() - task.initial >= count
  if (complete()) return { command: 'say DONE', complete }
  const target = bot.players[peer]?.entity
  if (!target) return { command: 'say WAIT_PEER', complete: () => false }
  const position = target.position
  const distance = bot.entity.position.distanceTo(position)
  if (sending) {
    if (quantity() < count) return { command: 'say NO_ITEM', complete: () => false }
    // Walk towards the peer, but only a bounded number of times: a blocked path used to loop forever.
    if (distance > SEND_RANGE && task.walks < MAX_WALKS) {
      task.walks++
      return { command: `goto ${Math.floor(position.x)} ${Math.floor(position.y)} ${Math.floor(position.z)}`, complete: () => false }
    }
    if (task.phase !== 'drop') {
      task.phase = 'drop'
      return { command: `look at ${position.x} ${position.y + 1} ${position.z}`, complete: () => false }
    }
    if (task.drops >= 3) {                       // three drops and the stack is unchanged: give up honestly
      task.phase = 'sent'
      return { command: 'say DONE', complete: () => true }
    }
    task.drops++
    return { command: `drop ${item} ${count}`, complete: () => false,
      guard: () => quantity() >= count,
      commit: () => { task.phase = 'sent'; task.given += count } }
  }
  task.phase = 'collect'
  // The sender may have dropped from range, so alternate collecting with walking to the dropped item.
  task.picks++
  if (task.picks % 4 === 0) {
    return { command: `goto ${Math.floor(position.x)} ${Math.floor(position.y)} ${Math.floor(position.z)}`, complete: () => false }
  }
  return { command: 'collect', complete: () => false }
}

module.exports = { giveGoal, planGive, GIVE }
