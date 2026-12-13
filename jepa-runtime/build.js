const {Vec3}=require('vec3')
const {aimedFace}=require('../src/commands/operation_result')
const {observation,buildPool,candidateId}=require('./scripts/jepa_shared/decision')
const {forecast}=require('./multitask')

const directions=[[0,-1,0],[0,1,0],[1,0,0],[-1,0,0],[0,0,1],[0,0,-1]]
const air=block=>['air','cave_air','void_air'].includes(block?.name)

function parseBlueprint(goal,bot,{floorTorch=false}={}) {
  const BLUE='\u84dd\u56fe'
  const file=new RegExp('^'+BLUE+'@(\\S+)\\s*$','s').exec(goal)
  let entries
  if(file) {
    try { entries=JSON.parse(require('node:fs').readFileSync(file[1],'utf8')) } catch { throw Error('blueprint file unreadable') }
  } else {
    const match=new RegExp('^'+BLUE+'\\s*(\\[.*\\])\\s*$','s').exec(goal)
    if(!match) return null
    entries=JSON.parse(match[1])
  }
  if(!Array.isArray(entries)||!entries.length) throw Error('blueprint needs blocks')
  const blocks=[]
  for(const entry of entries) {
    const item=entry?.item
    if(Array.isArray(entry?.from)&&Array.isArray(entry?.to)&&entry.from.length===3&&entry.to.length===3&&
      entry.from.every(Number.isSafeInteger)&&entry.to.every(Number.isSafeInteger)) {
      const lo=entry.from.map((v,i)=>Math.min(v,entry.to[i]))
      const hi=entry.from.map((v,i)=>Math.max(v,entry.to[i]))
      for(let x=lo[0];x<=hi[0];x++) for(let y=lo[1];y<=hi[1];y++) for(let z=lo[2];z<=hi[2];z++) blocks.push({item,position:[x,y,z]})
    } else if(Array.isArray(entry?.position)) blocks.push({item,position:entry.position})
  }
  if(!blocks.length||blocks.length>20000) throw Error('blueprint size invalid')
  const seen=new Set()
  return blocks.map(entry=>{
    const {item,position}=entry ?? {}
    const block=bot.registry.blocksByName[item]
    if(typeof item!=='string'||!(/^[a-z0-9_]+$/).test(item)||!block||!Array.isArray(position)||position.length!==3||
      !position.every(Number.isSafeInteger)||seen.has(position.join(' '))) throw Error('blueprint has invalid or duplicate block')
    seen.add(position.join(' '))
    return {skill:'place',item,position}
  })
}

function placement(bot,action,player=bot.entity.position) {
  const dest=new Vec3(...action.position)
  if(!air(bot.blockAt(dest))||!bot.inventory.items().some(item=>item.name===action.item)||
    (dest.y<player.y+1.8 && dest.y+1>player.y && dest.x<player.x+.3 &&
      dest.x+1>player.x-.3 && dest.z<player.z+.3 && dest.z+1>player.z-.3)) return null
  const eye=player.offset(0,bot.entity.eyeHeight||1.62,0)
  for(const delta of action.item==='torch'?[directions[0]]:directions) {
    const support=dest.offset(...delta)
    if(bot.blockAt(support)?.boundingBox!=='block') continue
    const aim=support.offset(...delta.map(d=>.5-d*.49))
    const ray=aim.minus(eye),length=ray.norm()
    if(length<=0||length>4.4) continue
    const hit=bot.world.raycast(eye,ray.scaled(1/length),length+.05)
    if(hit?.position.equals(support)&&Number.isInteger(hit.face)&&hit.position.plus(aimedFace(hit)).equals(dest)) return aim
  }
  return null
}

function approach(bot,action) {
  const dest=new Vec3(...action.position)
  const stands=[]
  for(let x=-2;x<=2;x++) for(let z=-2;z<=2;z++) for(let dy=-1;dy<=1;dy++) {
    const stand=dest.offset(x,dy,z)
    if(stand.distanceTo(bot.entity.position)>8 || !air(bot.blockAt(stand)) ||
      !air(bot.blockAt(stand.offset(0,1,0))) ||
      bot.blockAt(stand.offset(0,-1,0))?.boundingBox!=='block') continue
    stands.push(stand)
  }
  return stands.sort((a,b)=>a.distanceTo(bot.entity.position)-b.distanceTo(bot.entity.position))
    .find(stand=>placement(bot,action,stand.offset(.5,0,.5)))
}

// One `/fill` covers at most this many blocks (vanilla /fill limit), so box growth stops there.
const MAX_FILL=32768

/**
 * Greedy axis-aligned box decomposition of the pending cells, per block type: grow along x, then z,
 * then y only while every cell of the next layer is still pending and of the same item. Each box is a
 * region every cell of which must become `item`, so it can be placed with a single vanilla `/fill`.
 */
function fillBoxes(blocks) {
  const byItem=new Map()
  for(const {item,position} of blocks) {
    const key=position.join(' ')
    if(!byItem.has(item)) byItem.set(item,new Set())
    byItem.get(item).add(key)
  }
  const boxes=[]
  for(const [item,cells] of byItem) {
    const unvisited=new Set(cells)
    const sorted=[...cells].map(key=>key.split(' ').map(Number))
      .sort((a,b)=>a[1]-b[1]||a[2]-b[2]||a[0]-b[0])
    for(const [x0,y0,z0] of sorted) {
      if(!unvisited.has(`${x0} ${y0} ${z0}`)) continue
      let x1=x0
      while(unvisited.has(`${x1+1} ${y0} ${z0}`)) x1++
      for(let x=x0;x<=x1;x++) unvisited.delete(`${x} ${y0} ${z0}`)
      let z1=z0
      for(;;) {
        const z=z1+1,width=x1-x0+1
        let full=width*(z-z0+1)<=MAX_FILL
        for(let x=x0;x<=x1&&full;x++) if(!unvisited.has(`${x} ${y0} ${z}`)) full=false
        if(!full) break
        z1=z
        for(let x=x0;x<=x1;x++) unvisited.delete(`${x} ${y0} ${z1}`)
      }
      let y1=y0
      for(;;) {
        const y=y1+1
        if((x1-x0+1)*(y-y0+1)*(z1-z0+1)>MAX_FILL) break
        let full=true
        for(let x=x0;x<=x1&&full;x++) for(let z=z0;z<=z1;z++) if(!unvisited.has(`${x} ${y} ${z}`)) { full=false; break }
        if(!full) break
        y1=y
        for(let x=x0;x<=x1;x++) for(let z=z0;z<=z1;z++) unvisited.delete(`${x} ${y1} ${z}`)
      }
      boxes.push({from:[x0,y0,z0],to:[x1,y1,z1],item,
        volume:(x1-x0+1)*(y1-y0+1)*(z1-z0+1)})
    }
  }
  return boxes.sort((a,b)=>b.volume-a.volume)
}

// Doors and other two-part blocks cannot be filled with a bare block id: the default state is a
// lower half, so the upper cell would pop off. They are placed one cell at a time with an explicit
// half state instead of being merged into boxes.
const STATEFUL=/_door$/

/**
 * Ordered list of operator fills for a blueprint: contiguous boxes of ordinary blocks first (by y, so
 * a floor exists before whatever stands on it), then one 1x1x1 fill per door cell with its half state.
 * Doors come last on purpose: a door is a single fragile cell, and filling any block directly above a
 * lower half removes it, so every ordinary block must already be in place.
 */
function fillPlan(blueprint) {
  const doors=new Map()
  for(const block of blueprint) {
    if(!STATEFUL.test(block.item)) continue
    const [x,y,z]=block.position
    const key=`${x} ${z}`
    if(!doors.has(key)) doors.set(key,[])
    doors.get(key).push({item:block.item,y,position:block.position})
  }
  const boxes=fillBoxes(blueprint.filter(block=>!STATEFUL.test(block.item))).map(box=>({
    y:box.from[1],box,
    command:`fill ${box.from.join(' ')} ${box.to.join(' ')} ${box.item}`,
    key:`${box.item} ${box.from.join(' ')} ${box.to.join(' ')}`}))
  const states=[]
  for(const column of doors.values()) {
    column.sort((a,b)=>a.y-b.y)
    column.forEach((cell,index)=>{
      const item=`${cell.item}[half=${index%2===0?'lower':'upper'}]`
      states.push({y:cell.y,cell:{item,position:cell.position},
        command:`fill ${cell.position.join(' ')} ${cell.position.join(' ')} ${item}`,
        key:`${item} ${cell.position.join(' ')}`})
    })
  }
  return [...boxes.sort((a,b)=>a.y-b.y),...states.sort((a,b)=>a.y-b.y)]
}

/**
 * Repair steps for cells that the finished ledger left wrong: one 1x1x1 fill per cell, bottom-up.
 * A door's half is taken from the whole blueprint (a door directly below makes it the upper half),
 * not from the subset, so a lone missing upper half is not turned into a lower one.
 */
function repairSteps(blueprint, missing, pass = 0) {
  const doors=new Set(blueprint.filter(block=>STATEFUL.test(block.item)).map(block=>block.position.join(' ')))
  return missing.map(({item,position})=>{
    const [x,y,z]=position
    const label=STATEFUL.test(item)?`${item}[half=${doors.has(`${x} ${y-1} ${z}`)?'upper':'lower'}]`:item
    return {y,repair:true,cell:{item:label,position},
      command:`fill ${position.join(' ')} ${position.join(' ')} ${label}`,
      // The pass number keeps a second repair of the same cell distinct from the first.
      key:`${label} ${position.join(' ')} @${pass}`}
  }).sort((a,b)=>a.y-b.y)
}

/**
 * Material budget for the operator path. `/fill` does not consume blocks, so without a ledger the
 * agents are unconstrained: every box can be filled regardless of who holds what, and the order of
 * the boxes cannot matter. This keeps a per-agent counter (have once at task start, spent as fills are
 * acknowledged) and refuses boxes the agent cannot pay for. Nothing in the world is modified.
 */
function materialBudget(bot, blueprint) {
  const have = new Map()
  for (const { name, count } of bot.inventory?.items?.() ?? []) have.set(name, (have.get(name) ?? 0) + count)
  const needed = new Map()
  for (const block of blueprint) needed.set(block.item, (needed.get(block.item) ?? 0) + 1)
  return { have, spent: new Map(), needed, at: Date.now() }
}

const volumeOf = step => {
  if (!step.box) return 1                                   // door cells are placed one by one
  const [x1, y1, z1] = step.box.from, [x2, y2, z2] = step.box.to
  return (x2 - x1 + 1) * (y2 - y1 + 1) * (z2 - z1 + 1)
}
const itemOf = step => String(step.box?.item ?? step.cell?.item ?? '').replace(/\[.*$/, '')
const budgetEnabled = () => process.env.STEVEX_MATERIAL_BUDGET !== '0'

/** The task ends blocked after a few of these, which is the honest signal for "cannot pay for it". */
function materialError(step, materials) {
  const item = itemOf(step) || 'unknown'
  const have = materials.have.get(item) ?? 0
  const spent = materials.spent.get(item) ?? 0
  return Error(`materials exhausted: ${item} have ${have}, spent ${spent}, next box needs ${volumeOf(step)}`)
}

/**
 * One step per cell, for when the remaining budget cannot pay for a whole box: ordinary blocks bottom
 * up, doors last (with their half spelled out, exactly like the box path).
 */
function cellPlan(blueprint) {
  const block = ({ item, position }) => ({ y: position[1], cell: { item, position },
    command: `fill ${position.join(' ')} ${position.join(' ')} ${item}`,
    key: `${item} ${position.join(' ')} #cell` })
  const ordinary = blueprint.filter(entry => !STATEFUL.test(entry.item)).sort((a, b) => a.position[1] - b.position[1])
  const doors = blueprint.filter(entry => STATEFUL.test(entry.item)).map(entry => {
    const [x, y, z] = entry.position
    const lower = blueprint.some(other => other.position[0] === x && other.position[1] === y - 1 && other.position[2] === z)
    return { item: `${entry.item}[half=${lower ? 'upper' : 'lower'}]`, position: entry.position }
  }).sort((a, b) => a.position[1] - b.position[1])
  return [...ordinary.map(block), ...doors.map(block)]
}

/** One row per build decision: the candidates, their scores, the pick and how clear it was. */
function logDecision(log) {
  const file=process.env.STEVEX_BUILD_DECISIONS
  if(!file||!log) return
  try {
    require('node:fs').appendFileSync(file,JSON.stringify({at:Date.now(),...log})+'\n')
  } catch {}
}

/**
 * Feed the next boxes to the shared decision layer: `buildPool` dedupes and validates them, `forecast`
 * ranks them with the configured backend (VL-JEPA remote in the vision arms), and the top choice is
 * executed. The pool is capped at 8 so one decision costs a single batched scoring call.
 */
/**
 * A candidate has to be more than a coordinate tuple: VL-JEPA scores a candidate by comparing the
 * latent it predicts from (frame, goal) with the candidate's text embedding, and four boxes described
 * only by numbers are indistinguishable (measured spread 0.04). Naming what the box *is* separates
 * them (measured spread 0.27), so each candidate carries a description like
 * "raise the stone wall at 131,-59,-176".
 */
function describeStep(step, blueprint) {
  const item = itemOf(step)
  const ys = blueprint.map(entry => entry.position[1])
  const low = Math.min(...ys), height = Math.max(1, Math.max(...ys) - low)
  const from = step.cell ? step.cell.position : step.box.from
  const to = step.cell ? step.cell.position : step.box.to
  const dy = to[1] - from[1] + 1, dx = to[0] - from[0] + 1, dz = to[2] - from[2] + 1
  const kind = STATEFUL.test(item) ? 'door'
    : /carpet/.test(item) ? 'carpet'
    : /glass|pane/.test(item) ? 'window'
    : dy === 1 && from[1] <= low + 1 ? 'floor'
    : (from[1] - low) / height > 0.8 ? 'roof'
    : dx === 1 || dz === 1 ? 'wall'
    : 'block'
  const verb = { door: 'hang the', carpet: 'lay the', window: 'fit the', floor: 'build the',
    roof: 'cover the', wall: 'raise the', block: 'place the' }[kind]
  return { kind, text: `${verb} ${item.replace(/_/g, ' ')} ${kind} at ${from.join(',')}` }
}

function stepAction(step, blueprint) {
  const { kind, text } = describeStep(step, blueprint ?? [])
  return step.box
    ? { skill: 'fill', kind, item: itemOf(step), from: step.box.from, to: step.box.to, volume: volumeOf(step), text }
    : { skill: 'fill', kind, item: itemOf(step), position: step.cell.position, volume: 1, text }
}
const actionKey = action => JSON.stringify([action.skill,action.item,action.from??action.position,action.to??null])

async function chooseNext(pending,{worker,observed,instruction,version,signal,state,blueprint}) {
  const steps=pending.slice(0,12)
  const fallback={step:steps[0],log:null}
  if(steps.length<2||!worker||process.env.STEVEX_JEPA_SELECT==='0') return fallback
  const byAction=new Map()
  const proposal=step=>{const action=stepAction(step,blueprint);byAction.set(actionKey(action),step);return {action}}
  const sources={goal:steps.slice(0,4).map(proposal),policy:steps.slice(4,12).map(proposal)}
  let pool
  try {
    pool=buildPool(observed,sources,action=>{
      const step=byAction.get(actionKey(action))
      if(!step) throw Error('unknown candidate action')
      return {command:step.command,key:step.key}
    },Math.min(8,steps.length))
  } catch(error) { return {...fallback,log:{error:'pool: '+String(error.message).slice(0,160)}} }
  const candidates=pool.candidates.map(({id,action})=>({id,action}))
  let result
  try {
    result=await forecast(worker,observed,'build',state.materialState??{},instruction,candidates,version,signal)
  } catch(error) { return {...fallback,log:{error:'forecast: '+String(error.message).slice(0,160),pool:candidates.length}} }
  const scoreOf=id=>result.predictions.find(prediction=>prediction.id===id)?.result?.score??null
  const ranked=result.order.map(id=>({id,score:scoreOf(id)}))
  const best=pool.candidates.find(candidate=>candidate.id===result.order[0])
  const step=best?byAction.get(actionKey(best.action)):null
  const log={decisionId:observed.id,selectedId:result.order[0],order:result.order,
    margin:ranked.length>1?+(ranked[0].score-ranked[1].score).toFixed(4):null,
    candidates:pool.candidates.map(candidate=>({id:candidate.id,item:candidate.action.item??null,
      volume:candidate.action.volume??1,score:scoreOf(candidate.id),sources:candidate.sources})),
    rejected:pool.rejected.length}
  return {step:step??steps[0],log}
}

async function planBuild(bot,state,blueprint,worker,version,signal,budget) {
  const actual=action=>bot.blockAt(new Vec3(...action.position))?.name ?? null
  // Batch path: with operator rights a whole contiguous box is filled in one step, and one decision
  // is one server-acknowledged fill. Progress is kept in the task's own ledger instead of being read
  // back from the client block cache, which lags behind the server by whole seconds under /fill.
  const operator=process.env.STEVEX_FILL_OP==='1'||(bot.player?.opLevel??0)>=2
  if(operator) {
    const steps=state.fillSteps??=fillPlan(blueprint)
    const repairs=state.fillRepairs??=[]
    const done=state.fillDone??=new Set()
    const queue=()=>[...steps,...repairs]
    const finished=()=>queue().every(step=>done.has(step.key))
    const materials=state.materialBudget??=materialBudget(bot,blueprint)
    const spentOf=item=>materials.spent.get(item)??0
    const haveOf=item=>materials.have.get(item)??0
    const afford=step=>!budgetEnabled()||spentOf(itemOf(step))+volumeOf(step)<=haveOf(itemOf(step))
    // A step the server refuses twice is broken for this world (a door half whose cell is occupied,
    // say). Retrying it forever burns the whole task budget, so mark it failed and move on: the trial
    // then ends in minutes with the honest score instead of a twenty minute timeout.
    const failed=state.fillFailed??=new Set()
    const attempts=state.fillAttempts??=new Map()
    const fill=step=>({command:step.command,complete:finished,guard:()=>true,
      settle:result=>{
        if(done.has(step.key)) return
        const tries=(attempts.get(step.key)??0)+1
        attempts.set(step.key,tries)
        if(!result?.ok){ if(tries>=2) failed.add(step.key); return }
        done.add(step.key)
        const item=itemOf(step)
        materials.spent.set(item,spentOf(item)+volumeOf(step))
      },
      decision:{mode:'operator-fill',repair:Boolean(step.repair),
        remaining:queue().filter(candidate=>!done.has(candidate.key)&&!failed.has(candidate.key)).length,
        target:step.cell??step.box,
        materials:{item:itemOf(step),have:haveOf(itemOf(step)),spent:spentOf(itemOf(step)),need:volumeOf(step)}}})
    if(finished()) {
      // The ledger says everything was acknowledged, but a fill can still lose a cell (a door half
      // that would not stand, a block that vanished under an entity). Verify against the client world
      // and repair once or twice; if the cache lies we simply re-fill, which is idempotent.
      const pass=state.fillPass??0
      if(pass>=2) return {command:'say DONE',complete:()=>true}
      state.fillPass=pass+1
      const missing=blueprint.filter(block=>{
        const current=bot.blockAt(new Vec3(...block.position))
        return current!==null&&current?.name!==block.item
      })
      if(!missing.length) return {command:'say DONE',complete:()=>true}
      repairs.push(...repairSteps(blueprint,missing,state.fillPass))
      const next=repairs.find(step=>!done.has(step.key))
      if(!next) return {command:'say DONE',complete:()=>true}
      if(!afford(next)) throw materialError(next,materials)
      return fill(next)
    }
    const pending=queue().filter(candidate=>!done.has(candidate.key)&&!failed.has(candidate.key))
    // A box the agent cannot pay for is not a reason to stop: fall back to single cells, marking the
    // ones the world already agrees with, so the agent spends what it has instead of nothing.
    if(state.fillMode!=='cells'&&pending.length&&!afford(pending[0])) {
      state.fillMode='cells'
      state.fillCells=cellPlan(blueprint).map(step=>({...step,done:done.has(step.key)}))
      const cells=state.fillCells.filter(step=>!step.done)
      for(const step of cells) {
        const current=bot.blockAt(new Vec3(...step.cell.position))
        if(current!==null&&current?.name===itemOf(step)) done.add(step.key)
      }
      state.fillCells=[...state.fillCells,...pending.filter(step=>step.repair)]
    }
    const cellPending=state.fillMode==='cells'?state.fillCells.filter(step=>!done.has(step.key)&&!failed.has(step.key)):[]
    const affordableCells=cellPending.filter(step=>afford(step))
    if(state.fillMode==='cells'&&cellPending.length&&!affordableCells.length) throw materialError(cellPending[0],materials)
    const affordableBoxes=pending.filter(afford)
    const pool=affordableCells.length?affordableCells:affordableBoxes
    if(!pool.length) {
      // If the only work left is work the server keeps refusing, stop here: the world keeps the honest
      // score and the trial ends now instead of waiting out the referee timeout.
      const stuck=queue().filter(candidate=>!done.has(candidate.key))
      if(stuck.every(candidate=>failed.has(candidate.key))) return {command:'say DONE',complete:()=>true}
      throw materialError(pending[0]??cellPending[0],materials)
    }
    const visible={pending:pool.length,inventory:bot.inventory.items().map(({name,count})=>[name,count]),
      position:bot.entity.position,blueprint:blueprint.length}
    const chosen=await chooseNext(pool,{worker,observed:observation('build',visible,['terrain-outside-observation'],visible),
      instruction:state.goal??'build the blueprint',version,signal,state,blueprint})
    logDecision(chosen.log)
    return fill(chosen.step)
  }
  const pending=blueprint.filter(action=>actual(action)!==action.item)
  const complete=()=>blueprint.every(action=>actual(action)===action.item)
  if(!pending.length) return {command:'say DONE',complete,guard:complete}
  if(state.buildSteps?.length) {
    const next=state.buildSteps[0]
    if(next.guard()) return next
    state.buildSteps=[]
  }
  const visible={blocks:blueprint.map(action=>[action.position,actual(action)]),
    inventory:bot.inventory.items().map(({name,count})=>[name,count]),position:bot.entity.position}
  const observed=observation('build',visible,['terrain-outside-observation'],visible)
  const pool=buildPool(observed,{goal:pending.map(action=>({action,dependencies:['visible-support','held-block','empty-destination']}))},
    action=>{
      if(state.failures.get(candidateId('build',action))?.version===observed.version) throw Error('Failed at this observation version')
      const aim=placement(bot,action)
      if(aim) return {aim:[aim.x,aim.y,aim.z]}
      const stand=approach(bot,action)
      if(!stand) throw Error('No reachable placement')
      return {stand:[stand.x,stand.y,stand.z]}
    },budget)
  if(!pool.candidates.length) return {command:'say BLOCKED'}
  const [x,y,z]=pending[0].position
  const feature={placed:blueprint.length-pending.length,remaining:pending.length,
    target_x:x,target_y:y,target_z:z,target_item:pending[0].item}
  const {predictions,order}=await forecast(worker,observed,'build',feature,state.goal,pool.candidates,version,signal)
  const selected=pool.candidates.find(({id})=>id===order[0])
  const {action,id,execution}=selected
  const guard=()=>placement(bot,action)!=null
  const decision={observation:observed,goal:{quantities:{},preserve:{},recognitionComplete:true,blueprint},
    candidates:pool.candidates,predictions,selectedId:id,reason:'multitask-blueprint-ranking'}
  if(execution.stand) {
    const stand=new Vec3(...execution.stand)
    state.buildSteps=[{command:'goto '+execution.stand.join(' '),
      guard:()=>air(bot.blockAt(stand))&&air(bot.blockAt(stand.offset(0,1,0)))&&
        bot.blockAt(stand.offset(0,-1,0))?.boundingBox==='block'&&
        placement(bot,action,stand.offset(.5,0,.5))!=null,
      build:true,id,version:observed.version,decision}]
    return state.buildSteps[0]
  }
  state.buildSteps=[
    {command:'equip '+action.item,guard},
    {command:'look at '+execution.aim.join(' '),guard},
    {command:'right click',guard:()=>{
      const hit=bot.blockAtCursor(4.5)
      return guard() && bot.heldItem?.name===action.item && hit && Number.isInteger(hit.face) &&
        (action.item!=='torch'||aimedFace(hit).y===1)&&
        hit.position.plus(aimedFace(hit)).equals(new Vec3(...action.position))
    }}
  ].map(step=>({...step,build:true,id,version:observed.version,decision}))
  return state.buildSteps[0]
}

module.exports={parseBlueprint,planBuild,placement,approach,fillBoxes,fillPlan,repairSteps}
