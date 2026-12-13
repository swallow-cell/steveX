const {Vec3}=require('vec3')
const {playerSlots,playerRefs}=require('../src/commands/slot_scope')
const {aimedFace}=require('../src/commands/operation_result')
const {observation,candidateId}=require('./scripts/jepa_shared/decision')
const {placement,approach}=require('./build')

const outputs={beef:'cooked_beef',potato:'baked_potato',chicken:'cooked_chicken',
  porkchop:'cooked_porkchop',raw_iron:'iron_ingot',raw_gold:'gold_ingot',cobblestone:'stone',oak_log:'charcoal'}
const fuelItems=new Set(['coal','charcoal'])

function smeltGoal(text) {
  const literal=/^熔炼\s+(\{.*\})\s*$/s.exec(text)
  const fixture=/^在坐标 \((-?\d+), (-?\d+), (-?\d+)\) 放一个 furnace（地面在 y=-?\d+）。然后在熔炉里放入 1 个 beef 和 1 个 coal，等到烧出 1 个 cooked_beef 并取出，完成后报告。$/.exec(text)
  if(!literal&&!fixture) return null
  const goal=literal ? JSON.parse(literal[1]) : {position:fixture.slice(1).map(Number),input:'beef',fuel:'coal',count:1}
  const {position,input,fuel,count}=goal ?? {}
  if(!Array.isArray(position)||position.length!==3||!position.every(Number.isSafeInteger)||
    !Object.hasOwn(outputs,input)||!fuelItems.has(fuel)||!Number.isSafeInteger(count)||count<1||count>16)
    throw Error('无效的熔炼目标')
  return {position,input,fuel,count,output:outputs[input]}
}

const storage=bot=>playerSlots(bot).slice(9,45)
const quantity=(bot,item)=>storage(bot).reduce((n,slot)=>n+(slot?.name===item ? slot.count : 0),0)
const furnaceWindow=w=>w?.type?.replace(/^minecraft:/,'')==='furnace'

function planSmelt(bot,state,goal,pooled=false) {
  const dest=new Vec3(...goal.position)
  const block=()=>bot.blockAt(dest)
  const task=state.smelt ??= {initialOutput:quantity(bot,goal.output),inserted:0,fueled:0,failed:new Map()}
  const complete=()=>block()?.name==='furnace'&&quantity(bot,goal.output)-task.initialOutput>=goal.count
  const current=bot.currentWindow
  const furnace=block()?.name==='furnace'
  const seen=observation('smelt',{furnace,position:goal.position,playerPosition:bot.entity.position,
    ...(pooled?{yaw:bot.entity.yaw,pitch:bot.entity.pitch,verifiedWindow:current!=null&&current===task.observed}:{}),
    block:block()?.name ?? null,held:bot.heldItem?.name ?? null,window:furnaceWindow(current),
    inventory:storage(bot).map(slot=>slot ? [slot.name,slot.count] : null),
    slots:furnaceWindow(current) ? current.slots.slice(0,3).map(slot=>slot ? [slot.name,slot.count] : null) : null},
  ['burn-progress'])
  const goalRecord={quantities:{[goal.output]:goal.count},preserve:{},recognitionComplete:true,
    input:goal.input,fuel:goal.fuel,position:goal.position}
  const step=(skill,command,guard=()=>true,settle,selectionReason='furnace-workflow',extra={})=>{
    const action={skill,command,position:goal.position,...extra.params}
    const id=candidateId('smelt',action)
    const reason='smelt-domain-not-trained'
    const decision={observation:seen,goal:goalRecord,
      candidates:[{id,action,sources:['goal'],dependencies:['furnace-state'],execution:{command},policyScore:null}],
      predictions:[{id,modelVersion:'smelt-rules',supported:false,reason}],selectedId:id,reason:selectionReason}
    const failed=task.failed.get(id)===seen.version
    if(failed&&!pooled) return {command:'say BLOCKED'}
    const transform={input:{skill:'load',item:goal.input},fuel:{skill:'fuel',item:goal.fuel},
      'get-input':{skill:'get-input',item:goal.input},'get-fuel':{skill:'get-fuel',item:goal.fuel},
      wait:{skill:'heat'},take:{skill:'take-output',item:goal.output}}
    const option={command,action,modelAction:transform[skill],sources:extra.sources ??
      (['window','aim'].includes(skill)?['information']:transform[skill]?['goal','policy']:['goal']),
      ...(failed?{rejected:'failed-at-observation-version'}:{}),
      dependencies:['furnace-state'],reason:selectionReason,guard,complete,decision,settle:result=>{
      if(result.ok) settle?.()
      else task.failed.set(id,seen.version)
    }}
    if(!pooled) return {...option,action:undefined}
    return {...option,observed:seen,goal:goalRecord,extraChoices:[],features:{
      goal_count:goal.count,input_item:goal.input,fuel_item:goal.fuel,output_item:goal.output,
      furnace_ready:Number(furnaceWindow(current)&&current===task.observed),
      material_available:Number(task.inserted>0||quantity(bot,goal.input)>=goal.count),
      fuel_available:Number(task.fueled>0||quantity(bot,goal.fuel)>=Math.ceil(goal.count/8)),
      loaded:Number(task.inserted>=goal.count),fueled:Number(task.fueled>=Math.ceil(goal.count/8)),
      produced:Number(furnaceWindow(current)&&current.slots[2]?.name===goal.output),
      output:Number(complete())
    }}
  }
  const blocked=reason=>step('blocked','say BLOCKED',undefined,undefined,reason)
  const aimed=()=>bot.blockAtCursor(4.5)?.position.equals(dest)
  const replenish=(kind,item,reason)=>{
    if(!pooled||bot.currentWindow) return blocked(reason)
    const available=entity=>bot.entities[entity.id]===entity&&entity.name==='item'&&
      entity.getDroppedItem?.()?.name===item&&entity.position.distanceTo(bot.entity.position)<=5
    const drops=Object.values(bot.entities).filter(available)
      .sort((a,b)=>a.position.distanceTo(bot.entity.position)-b.position.distanceTo(bot.entity.position)||a.id-b.id)
    const choices=drops.map(entity=>step(kind,'collect '+entity.id,()=>!bot.currentWindow&&available(entity),
      undefined,reason+'-recoverable',{sources:['recovery','policy'],params:{item,entityId:entity.id}}))
    if(!choices.length) return blocked(reason)
    choices[0].extraChoices=choices.slice(1)
    return choices[0]
  }
  if(complete()) return current ? step('close','close',()=>bot.currentWindow===current) :
    pooled ? step('DONE','say DONE',complete) : {command:'say DONE',guard:complete,complete}
  if(task.inserted===0&&quantity(bot,goal.input)<goal.count) return replenish('get-input',goal.input,'missing-input')
  if(task.fueled===0&&quantity(bot,goal.fuel)<Math.ceil(goal.count/8)) return replenish('get-fuel',goal.fuel,'missing-fuel')
  if(!furnace) {
    if(current) return blocked('unexpected-window')
    const action={item:'furnace',position:goal.position}
    const aim=placement(bot,action)
    if(!aim) {
      const stand=pooled&&approach(bot,action)
      if(!stand) return blocked('no-executable-furnace-placement')
      const safe=()=>bot.blockAt(stand.offset(0,-1,0))?.boundingBox==='block'&&
        bot.blockAt(stand)?.name==='air'&&bot.blockAt(stand.offset(0,1,0))?.name==='air'
      return step('approach',`goto ${stand.x} ${stand.y} ${stand.z}`,()=>safe()&&!bot.currentWindow&&
        Boolean(placement(bot,action,stand.offset(.5,0,.5))),undefined,'recover-furnace-placement',
      {sources:['recovery'],params:{stand:[stand.x,stand.y,stand.z]}})
    }
    if(bot.heldItem?.name!=='furnace') return step('equip','equip furnace',()=>!bot.currentWindow&&!!placement(bot,action))
    const hit=bot.blockAtCursor(4.5)
    if(hit&&Number.isInteger(hit.face)&&hit.position.plus(aimedFace(hit)).equals(dest)) {
      return step('place','right click',()=>{
        const ray=bot.blockAtCursor(4.5)
        return !bot.currentWindow&&bot.heldItem?.name==='furnace'&&!!placement(bot,action)&&!!ray&&
          Number.isInteger(ray.face)&&ray.position.plus(aimedFace(ray)).equals(dest)
      })
    }
    return step('aim','look at '+[aim.x,aim.y,aim.z].join(' '),()=>!bot.currentWindow&&!!placement(bot,action))
  }
  if(!current) {
    if(!aimed()) return step('aim','look at '+goal.position.map(n=>n+.5).join(' '),()=>block()?.name==='furnace'&&!bot.currentWindow)
    return step('open','right click',()=>!bot.currentWindow&&aimed()&&block()?.name==='furnace',()=>{
      task.window=bot.currentWindow
    })
  }
  if(!furnaceWindow(current)||current!==task.window) return blocked('unverified-furnace-window')
  const check=()=>bot.currentWindow===current&&block()?.name==='furnace'
  if(task.observed!==current) return step('window','window',check,()=>{task.observed=current})
  const [input,fuel,output]=current.slots
  if(task.inserted===0&&(input||fuel||output)) return blocked('furnace-not-empty')
  if((input&&input.name!==goal.input)||(fuel&&fuel.name!==goal.fuel)||(output&&output.name!==goal.output))
    return blocked('conflicting-furnace-contents')
  if(output) return step('take','furnace take furnace:output',()=>check()&&current.slots[2]?.name===goal.output)
  const deposit=(kind,item,count,index)=>{
    const options=storage(bot).flatMap((entry,slot)=>{
      if(entry?.name!==item) return []
      const amount=Math.min(count,entry.count)
      const ref=playerRefs[slot+9]
      return [step(kind,`furnace ${kind} ${ref} ${amount}`,()=>check()&&
        storage(bot)[slot]?.name===item&&storage(bot)[slot].count>=amount&&
        (!current.slots[index]||current.slots[index].name===item),
      ()=>{if(kind==='input')task.inserted+=amount;else task.fueled+=amount},undefined,
      {params:{item,slot:ref,count:amount}})]
    })
    if(!options.length) return blocked('missing-'+kind)
    const [preferred,...alternatives]=options
    if(pooled) preferred.extraChoices=alternatives.map(option=>({...option,sources:['recovery','policy']}))
    return preferred
  }
  if(task.inserted<goal.count) return deposit('input',goal.input,goal.count-task.inserted,0)
  const needed=Math.ceil(goal.count/8)
  if(task.fueled<needed) return deposit('fuel',goal.fuel,needed-task.fueled,1)
  return step('wait','wait 100',check)
}

module.exports={smeltGoal,planSmelt}
