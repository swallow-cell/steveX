const { Vec3 } = require('vec3')
const ACTIONS = ['harvest_log', 'make_planks', 'make_sticks', 'make_table', 'place_table', 'make_pickaxe', 'wait']
const ITEMS = ['oak_log', 'oak_planks', 'stick', 'crafting_table', 'wooden_pickaxe']
const FEATURES = [...ITEMS, 'health', 'food', 'onGround', 'logsVisible', 'tableVisible', 'logDx', 'logDy', 'logDz', 'tableDx', 'tableDy', 'tableDz', 'heldTable', 'windowOpen']
function observedLogDrops(bot) {
  return Object.values(bot.entities).filter(e=>e.name==='item'&&e.getDroppedItem?.()?.name==='oak_log')
}
function observe(bot) {
  const inventory = Object.fromEntries(ITEMS.map(name => [name, bot.inventory.items().filter(i => i.name === name).reduce((n, i) => n + i.count, 0)]))
  const p = bot.entity.position
  const blocks = name => bot.findBlocks({ matching: bot.registry.blocksByName[name].id, maxDistance: 16, count: 32 }).map(v => ({ x: v.x, y: v.y, z: v.z }))
  const logs = blocks('oak_log').sort((a,b) => a.y-b.y || new Vec3(a.x,a.y,a.z).distanceTo(p)-new Vec3(b.x,b.y,b.z).distanceTo(p))
  const tables = blocks('crafting_table').sort((a,b) => new Vec3(a.x,a.y,a.z).distanceTo(p)-new Vec3(b.x,b.y,b.z).distanceTo(p))
  const delta = target => target ? [(target.x-p.x)/16,(target.y-p.y)/16,(target.z-p.z)/16] : [0,0,0]
  const vector = [...ITEMS.map(n => inventory[n]/16), bot.health/20, bot.food/20, Number(bot.entity.onGround), Math.min(logs.length,16)/16, Number(tables.length>0), ...delta(logs[0]), ...delta(tables[0]), Number(bot.heldItem?.name==='crafting_table'), Number(!!bot.currentWindow)]
  if (!vector.every(Number.isFinite)) throw Error('Observation unavailable')
  return { observedAt: Date.now(), position: {x:p.x,y:p.y,z:p.z}, inventory, health: bot.health, logs, tables, logDropVisible: observedLogDrops(bot).length>0, vector, sources: ['mineflayer-client-state'], partial: true }
}
const GOALS = [[1,2],[4,8],[4,8],[1,2],[1,2]]
  .flatMap((counts,i)=>counts.map(count=>({item:ITEMS[i],count})))
function success(observation, goal={item:'wooden_pickaxe',count:1}) {
  return observation.inventory[goal.item] >= goal.count
}
function overlapsPlayer(p, block) {
  return p.x+.3>block.x && p.x-.3<block.x+1 && p.z+.3>block.z && p.z-.3<block.z+1 && p.y+1.8>block.y && p.y<block.y+1
}
function teacher(o, goal) {
  const i=o.inventory
  if (goal) {
    if (success(o,goal)) return 'wait'
    const planks = required => i.oak_planks>=required
    const wood = () => i.oak_log ? 'make_planks' : 'harvest_log'
    if (goal.item==='oak_log') return 'harvest_log'
    if (goal.item==='oak_planks') return wood()
    if (goal.item==='stick') return planks(2)?'make_sticks':wood()
    if (goal.item==='crafting_table') return planks(4)?'make_table':wood()
    if (!o.tables.length) {
      if (i.crafting_table) return 'place_table'
      return planks(4)?'make_table':wood()
    }
    if (i.stick<2) return planks(2)?'make_sticks':wood()
    return planks(3)?'make_pickaxe':wood()
  }
  if (success(o)) return 'wait'
  if (o.tables.length && i.oak_planks>=3 && i.stick>=2) return 'make_pickaxe'
  if (i.crafting_table) return 'place_table'
  if (i.stick>=2 && i.oak_planks>=7) return 'make_table'
  if (i.oak_planks>=9 && i.stick<2) return 'make_sticks'
  if (i.oak_log) return 'make_planks'
  return 'harvest_log'
}

module.exports={observe,teacher,success,GOALS,overlapsPlayer}
