const {Vec3} = require('vec3')
const {observe} = require('./task')
const R=8, ITEMS=['oak_log','oak_planks','stick','crafting_table','wooden_pickaxe']
const key=p=>`${p.x},${p.z}`
function bfs(cells,start){
  const distances=new Map([[key(start),0]]),q=[start]
  for(let i=0;i<q.length;i++)for(const [dx,dz]of [[1,0],[-1,0],[0,1],[0,-1]]){
    const p={x:q[i].x+dx,z:q[i].z+dz},k=key(p)
    if(cells.get(k)===1&&!distances.has(k)){distances.set(k,distances.get(key(q[i]))+1);q.push(p)}
  }
  return distances
}
function sensor(bot,history=[],remaining=180,memory={cells:new Map(),logs:new Map(),tick:0}){
  const old=observe(bot), origin=memory.origin, p=bot.entity.position.floored(),cells=new Map(),grid=[]
  for(let dz=-R;dz<=R;dz++)for(let dx=-R;dx<=R;dx++){
    const v=new Vec3(p.x+dx,p.y,p.z+dz)
    const ground=bot.blockAt(v.offset(0,-1,0)),feet=bot.blockAt(v),head=bot.blockAt(v.offset(0,1,0))
    const known=!!(ground&&feet&&head),walk=known&&ground.boundingBox==='block'&&feet.boundingBox==='empty'&&head.boundingBox==='empty'
    cells.set(key(v),known?(walk?1:0):-1)
    if(known)memory.cells.set(key(v),walk?1:0)
    grid.push(Number(known),Number(walk),Number(feet?.name==='oak_log'))
  }
  const distances=bfs(memory.cells,p)
  // A bounded local sensor, not an x-ray query over all loaded chunks.
  const visibleLogs=old.logs.filter(t=>Math.abs(t.x-p.x)<=R&&Math.abs(t.z-p.z)<=R)
  memory.tick++
  for(const [k,t]of memory.logs)if(Math.abs(t.x-p.x)<=R&&Math.abs(t.z-p.z)<=R)memory.logs.delete(k)
  for(const t of visibleLogs)memory.logs.set(`${t.x},${t.y},${t.z}`,{...t,lastSeen:memory.tick})
  const logs=[...memory.logs.values()]
  const drops=Object.values(bot.entities).filter(e=>e.name==='item'&&e.getDroppedItem?.()?.name==='oak_log'&&e.position.distanceTo(bot.entity.position)<=R)
  const last=history.at(-1)
  const coverage=[]
  for(let z=-18;z<=18;z+=6)for(let x=-18;x<=18;x+=6)coverage.push(Number(memory.cells.has(`${x+origin.x},${z+origin.z}`)))
  const vector=[...ITEMS.map(n=>old.inventory[n]/16),old.health/20,remaining/180,
    Number(last?.ok??true),(last?.durationMs||0)/20000,(last?.gain||0)/3,...grid,...coverage,(p.x-origin.x)/20,(p.z-origin.z)/20]
  return {vector,inventory:old.inventory,p:{x:p.x,y:p.y,z:p.z},cells:memory.cells,distances,logs,drops,tick:memory.tick,
    origin, tables:old.tables.filter(t=>Math.abs(t.x-p.x)<=R&&Math.abs(t.z-p.z)<=R),remaining}
}
function candidates(o,history=[]){
  const result=[]
  const add=(kind,target,stand)=>{
    const id=`${kind}:${target.x},${target.y},${target.z}:${stand.x},${stand.z}`
    const previous=history.filter(h=>h.id===id),failed=previous.filter(h=>!h.ok).length
    if(failed>=2)return
    const dx=stand.x-o.p.x,dz=stand.z-o.p.z,dist=Math.hypot(dx,dz)
    const route=o.distances.get(key(stand)),known=route!==undefined
    let unseen=0
    if(kind==='explore')for(let z=stand.z-R;z<=stand.z+R;z++)for(let x=stand.x-R;x<=stand.x+R;x++){
      if(Math.abs(x-o.origin.x)<=20&&Math.abs(z-o.origin.z)<=20&&!o.cells.has(`${x},${z}`))unseen++
    }
    const novelty=unseen/289
    const feature=[Number(kind==='harvest'),Number(kind==='pickup'),Number(kind==='explore'),dx/20,dz/20,
      (target.y-o.p.y)/4,dist/30,Number(known),(route??dist+8)/50,failed/2,previous.length/4,o.remaining/180,
      novelty,Math.min(1,((o.tick||0)-(target.lastSeen??o.tick??0))/40)]
    result.push({id,kind,target,stand,feature,ruleCost:(route??dist+20)+failed*30+(kind==='explore'?40-30*novelty+previous.length*30:0)})
  }
  // Up to two approach points for each observed column; no best-tree preselection.
  const columns=new Map()
  for(const t of o.logs){const k=key(t);if(!columns.has(k)||columns.get(k).y>t.y)columns.set(k,t)}
  for(const t of columns.values()){
    const stands=[[2,0],[-2,0],[0,2],[0,-2]].map(([dx,dz])=>({x:t.x+dx,y:o.p.y,z:t.z+dz}))
      .filter(s=>o.cells.get(key(s))===1)
      .sort((a,b)=>(o.distances.get(key(a))??100)-(o.distances.get(key(b))??100)||Math.hypot(a.x-o.p.x,a.z-o.p.z)-Math.hypot(b.x-o.p.x,b.z-o.p.z))
    for(const stand of stands.slice(0,2))add('harvest',t,stand)
  }
  for(const e of o.drops.slice(0,4)){const t={x:Math.floor(e.position.x),y:Math.floor(e.position.y),z:Math.floor(e.position.z),entityId:e.id};add('pickup',t,t)}
  for(const [dx,dz]of [[6,0],[-6,0],[0,6],[0,-6],[6,6],[6,-6],[-6,6],[-6,-6]]){
    const t={x:o.p.x+dx,y:o.p.y,z:o.p.z+dz}
    if(o.distances.has(key(t))&&Math.abs(t.x-o.origin.x)<=18&&Math.abs(t.z-o.origin.z)<=18)add('explore',t,t)
  }
  return result
}
function ruleIndex(actions){return actions.reduce((best,a,i)=>a.ruleCost<actions[best].ruleCost?i:best,0)}

module.exports={sensor,candidates,ruleIndex}
