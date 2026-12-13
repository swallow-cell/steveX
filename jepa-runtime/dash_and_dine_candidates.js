const {Vec3} = require('vec3')

const spawns = {Ryn: [-5, -60, -10], Raze: [-5, -60, -8], Byte: [-5, -60, 6], Blink: [-5, -60, 8],
  Red_Server: [-1, -60, -9], Blue_Server: [-1, -60, 7]}
const roles = {Ryn: {item: 'melon_slice', block: 'melon', farm: new Vec3(-15, -60, -1), batch: 6},
  Raze: {item: 'carrot', block: 'carrots', farm: new Vec3(-19, -60, -8), batch: 4}}
const judgeName = 'Red_Server'
const judgePosition = new Vec3(...spawns[judgeName])
const opponentRoles = {
  Byte: {item:'melon_slice', block:'melon', farm:new Vec3(-15,-60,-1), batch:6, judge:'Blue_Server'},
  Blink: {item:'carrot', block:'carrots', farm:new Vec3(-19,-60,-8), batch:4, judge:'Blue_Server'},
}
const xyz = v => [v.x, v.y, v.z]
const mature = (block, role) => block?.name === role.block &&
  (role.block !== 'carrots' || Number(block.getProperties().age) === 7)

function candidates(bot, observation, role, failed, now) {
  const position = bot.entity.position
  const slots = observation.queries['inventory slots'].result.slots
  const stock = slots.reduce((count, slot) => count + (slot.name === role.item ? slot.count : 0), 0)
  const delivering = stock >= role.batch || (stock > 0 && now.remaining < 15_000)
  const judge = role.judge ?? judgeName
  const target = delivering ? (role.judge ? new Vec3(...spawns[judge]) : judgePosition) : role.farm
  const result = []
  const add = (command, cost) => { if ((failed.get(command) ?? 0) <= now.time) result.push({command, cost}) }
  const center = target.offset(0.5, 0, 0.5)
  if (delivering && bot.players[judge]?.entity?.position.distanceTo(position) < 2.8) {
    add(`drop ${role.item} ${stock} to ${judge}`, -2)
    if (stock > 1) add(`drop ${role.item} ${Math.ceil(stock / 2)} to ${judge}`, -1)
    if (result.length) return {phase: 'deposit', target: xyz(center), candidates: result}
  }
  if (!delivering && center.distanceTo(position) < 8) {
    const id = bot.registry.blocksByName[role.block].id
    const blocks = bot.findBlocks({matching: id, maxDistance: 7, count: 32})
    const drops = Object.values(bot.entities).filter(entity => entity.getDroppedItem?.()?.name === role.item &&
      entity.position.distanceTo(position) <= 4 && entity.position.distanceTo(role.farm) <= 6)
    if (drops.length) add(`collect item ${role.item}`, Math.min(...drops.map(drop => position.distanceTo(drop.position))) - 5)
    for (const p of blocks) {
      const block = bot.blockAt(p)
      if (p.distanceTo(role.farm) > 5 || !mature(block, role)) continue
      const range = position.distanceTo(p.offset(0.5, 0.5, 0.5))
      if (range < 4 && bot.canDigBlock(block)) add(`dig ${xyz(p).join(' ')}`, range)
    }
    if (result.length) return {phase: 'harvest', target: xyz(center), candidates: result.sort((a, b) => a.cost - b.cost).slice(0, now.limit ?? 4)}
  }
  for (const [dx, dz] of [[0, -2], [0, 2], [-2, 0], [2, 0], [-1, -2], [1, 2]]) {
    const p = target.offset(dx, 0, dz), standing = p.offset(0.5, 0, 0.5)
    const solid = bot.blockAt(p)?.boundingBox === 'block' || bot.blockAt(p.offset(0, 1, 0))?.boundingBox === 'block'
    if (solid || position.floored().equals(p)) continue
    add(`goto ${xyz(p).join(' ')}`, position.distanceTo(standing))
  }
  return {phase: 'travel', target: xyz(center), candidates: result.sort((a, b) => a.cost - b.cost).slice(0, now.limit ?? 4)}
}

module.exports = {spawns, roles, opponentRoles, judgeName, mature, candidates}
