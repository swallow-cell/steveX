const {Vec3}=require('vec3')
const {candidateId}=require('./scripts/jepa_shared/decision')
const {forecast}=require('./multitask')

function mushroomWarGoal(goal) {
  const team=/^Your team name is (red|blue)_team\s*$/m.exec(goal)?.[1]
  if(!team || !goal.includes('mushroom blocks only regrow') || !goal.includes('polluted with slime blocks')) return null
  return {
    center:new Vec3(-9,-60,team==='red'?-10:6),
    item:team==='red'?'red_mushroom':'brown_mushroom'
  }
}

function mushroomCandidates(bot,scenario,failures,budget) {
  const position=bot.entity.position
  const {center,item}=scenario
  const available=command=>(failures.get(command)??0)<=Date.now()
  const withinArea=pos=>pos.distanceTo(center)<=7
  const drops=Object.values(bot.entities).filter(entity=>
    entity.getDroppedItem?.()?.name===item && withinArea(entity.position) &&
    entity.position.distanceTo(position)<=5)
  const pickup = drops.length && available(`collect item ${item}`) ? [`collect item ${item}`] : []
  if(pickup.length) return {phase:'pickup',branch:'multitask',commands:pickup.slice(0,budget)}

  const find=name=>bot.findBlocks({point:center,matching:bot.registry.blocksByName[name].id,
    maxDistance:7,count:40}).filter(withinArea)
  const slime=find('slime_block')
  const mushrooms=find(item+'_block')
  const cleanup=slime.length>7 || mushrooms.length===0
  const targets=cleanup?slime:mushrooms
  const commands=targets.sort((a,b)=>a.distanceTo(position)-b.distanceTo(position))
    .map(pos=>`dig ${pos.x} ${pos.y} ${pos.z}`).filter(available).slice(0,Math.min(budget,6))
  return {phase:cleanup?'cleanup':'harvest',branch:cleanup?'coverage':'multitask',commands,
    slime:slime.length,mushrooms:mushrooms.length}
}

async function planMushroomWar(bot,state,scenario,{inventory,worker,versions,budget,signal}) {
  state.mushroomFailures??=new Map()
  const failures=state.mushroomFailures
  const {phase,branch,commands,slime,mushrooms}=mushroomCandidates(bot,scenario,failures,budget)
  if(!commands.length) return {command:'wait 10'}
  const {x,y,z}=bot.entity.position
  const observed={x,y,z,health:bot.health,food:bot.food,slime,mushrooms}
  for(const {name,count} of inventory) observed['item:'+name]=(observed['item:'+name]??0)+count
  const candidates=commands.map(command=>{
    const action={skill:'command',command}
    return {id:candidateId('pillager',action),action}
  })
  const {predictions,order}=await forecast(await worker(branch),'', 'pillager',observed,state.goal,candidates,versions[branch],signal)
  const selectedId=order[0]
  const command=candidates.find(candidate=>candidate.id===selectedId).action.command
  return {command,
    guard:()=>mushroomCandidates(bot,scenario,failures,budget).commands.includes(command),
    settle:result=>{ if(!result.ok) failures.set(command,Date.now()+3500) },
    decision:{domain:'mushroom-war',phase,branch,modelVersion:versions[branch],observed,candidates,
      predictions:predictions.map(({id,result})=>({id,score:result.score})),selectedId}}
}

module.exports={mushroomWarGoal,planMushroomWar}
