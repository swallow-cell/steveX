const {Vec3}=require('vec3')
const {playerSlots,playerRefs,logicalSlot}=require('../src/commands/slot_scope')
const {recentChat}=require('../src/agent/chat_context')
const {observation,candidateId}=require('./scripts/jepa_shared/decision')

function handoffGoal(text,bot) {
  const match=/^交接\s+(\{.*\})\s*$/s.exec(text)
  if(!match) return null
  const {id,role,peer,item,count,chest}=JSON.parse(match[1]) ?? {}
  if(typeof id!=='string'||!/^[a-z0-9_-]{1,40}$/.test(id)||
    !['send','receive'].includes(role)||typeof peer!=='string'||!/^[a-zA-Z0-9_]{1,16}$/.test(peer)||
    peer.toLowerCase()===bot.username.toLowerCase()||typeof item!=='string'||!/^[a-z0-9_]+$/.test(item)||
    !Object.hasOwn(bot.registry.itemsByName,item)||!Number.isSafeInteger(count)||count<1||count>64||
    !Array.isArray(chest)||chest.length!==3||!chest.every(Number.isSafeInteger)) {
    try { require('node:fs').appendFileSync('handoff-debug.txt', JSON.stringify({id,role,peer,item,count,chest,bot:bot.username,inRegistry:typeof item==='string'&&Object.hasOwn(bot.registry.itemsByName,item)})+'\n') } catch {}
    throw Error('无效的交接目标')
  }
  return {id,role,peer,item,count,chest}
}

function planHandoff(bot,state,goal) {
  const {id,role,peer,item,count,chest}=goal
  const sending=role==='send'
  const box=new Vec3(...chest)
  const slotList=()=>playerSlots(bot).slice(9,45)
  const quantity=()=>slotList().reduce((total,slot)=>total+(slot?.name===item?slot.count:0),0)
  const task=state.handoff ??= {start:Date.now(),initial:quantity(),moved:0,rejected:new Map()}
  const labels={ask:`JEPA-REQUEST ${id} ${item} ${count} ${sending?bot.username:peer}`,
    offer:`JEPA-OFFER ${id} ${item} ${count} ${sending?peer:bot.username}`,
    ack:`JEPA-ACK ${id} ${item} ${count} ${sending?bot.username:peer}`}
  const peerUuid=()=>bot.players[peer]?.uuid
  const seenLabel=text=>Boolean(peerUuid())&&recentChat(bot,{timestamps:true}).some(message=>message.receivedAt>=task.start&&
    message.sender===peerUuid()&&(message.text===text||message.text===`<${peer}> ${text}`))
  if(sending) {
    task.peerRequested ||= seenLabel(labels.ask)
    if(task.offered) task.peerAcknowledged ||= seenLabel(labels.ack)
  } else if(task.requested) task.peerOffered ||= seenLabel(labels.offer)
  const request=()=>Boolean(sending?task.peerRequested:task.requested)
  const offer=()=>Boolean(sending?task.offered:task.peerOffered)
  const ack=()=>Boolean(sending?task.peerAcknowledged:task.acknowledged)
  const window=bot.currentWindow
  const owns=()=>bot.currentWindow===window&&task.window===window&&window?.type==='minecraft:generic_9x3'&&
    window.inventoryStart===27&&bot.blockAt(box)?.name==='chest'
  const block=bot.blockAt(box)
  const standalone=()=>bot.blockAt(box)?.name==='chest'&&bot.blockAt(box).getProperties().type==='single'
  const aim=()=>bot.blockAtCursor(4.5)?.position.equals(box)
  const stock=()=>owns()?window.slots.slice(0,27):[]
  const clean=()=>stock().every(slot=>!slot||slot.name===item)
  const inBox=()=>stock().reduce((n,slot)=>n+(slot?.name===item?slot.count:0),0)
  const receiverGain=()=>quantity()-task.initial
  const complete=()=>task.moved===count&&ack()&&(sending||receiverGain()===count)
  const goalRecord={quantities:{[item]:count},preserve:{},recognitionComplete:true,exchange:id,peer,role,chest}
  const visible={transferId:id,role,peerAvailable:Boolean(peerUuid()),requested:request(),offer:offer(),ack:ack(),moved:task.moved,
    inventory:slotList().map(slot=>slot ? [slot.name,slot.count]:null),chest:standalone(),window:owns(),
    slots:stock().map(slot=>slot ? [slot.name,slot.count]:null),aimed:Boolean(aim()),position:bot.entity.position}
  const seen=observation('coordination',visible,['peer-inventory'])
  const features={goal_count:count,teammate:peer,transfer_item:item,requested:Number(request()),
    packed:Number(sending?Boolean(task.packed):offer()),delivered:Number(sending?task.moved===count:offer()),
    accepted:Number(sending?ack():task.moved===count),confirmed:Number(complete())}
  const make=(skill,command,guard,commit,extra={})=>{
    const action={skill,command,exchange:id,chest,...extra.params}
    const stableId=candidateId('coordination',action)
    return {action,command,guard,complete,observed:seen,goal:goalRecord,features,extraChoices:[],
      sources:extra.sources ?? ['goal'],dependencies:['exchange-and-chest-binding'],
      modelAction:extra.model?{skill:extra.model,...(extra.model==='confirm'?{}:{item})}:undefined,
      reason:extra.reason ?? 'handoff-precondition',
      ...(task.rejected.get(stableId)===seen.version?{rejected:'failed-at-observation-version'}:{}),
      settle:result=>{
        if(result.ok) commit?.()
        else task.rejected.set(stableId,seen.version)
      }}
  }
  const wait=reason=>make('wait','wait 20',()=>!complete(),null,{sources:['information','recovery'],reason})
  const blocked=reason=>make('blocked','say BLOCKED',()=>!complete(),null,{reason})
  if(complete()) return make('DONE','say DONE',complete)
  if(!peerUuid()) return wait('peer-not-currently-observed')
  if(!standalone()) return blocked('handoff-chest-unavailable')
  if(window&&!owns()) return blocked('unexpected-storage-window')
  if(!sending&&!task.requested) return make('request','say '+labels.ask,()=>!!peerUuid()&&!bot.currentWindow,
    ()=>{task.requested=true},{model:'request',sources:['goal','policy']})
  if(sending?!request():!offer()) return wait(sending?'waiting-for-peer-request':'waiting-for-peer-offer')
  if(task.moved===count) {
    if(window) return make('close','close',owns,null,{sources:['information']})
    if(sending&&!task.offered) return make('offer','say '+labels.offer,()=>request()&&task.moved===count&&!bot.currentWindow,
      ()=>{task.offered=true})
    if(!sending&&!task.acknowledged) return make('confirm','say '+labels.ack,()=>receiverGain()===count&&offer()&&!bot.currentWindow,
      ()=>{task.acknowledged=true},{model:'confirm',sources:['goal','policy']})
    return wait('waiting-for-peer-confirmation')
  }
  if(sending&&!task.packed) {
    if(quantity()<count) return blocked('insufficient-handoff-inventory')
    return make('pack','inventory slots',()=>quantity()>=count&&request(),
      ()=>{task.packed=true},{model:'pack',sources:['goal','policy','information']})
  }
  if(!window) {
    const eye=bot.entity.position.offset(0,bot.entity.eyeHeight||1.62,0)
    if(!block||box.offset(.5,.5,.5).distanceTo(eye)>4.4||!bot.canSeeBlock(block))
      return blocked('handoff-chest-not-reachable')
    if(!aim()) return make('aim','look at '+chest.map(n=>n+.5).join(' '),
      ()=>standalone()&&!bot.currentWindow,null,{sources:['information']})
    return make('open','right click',()=>standalone()&&aim()&&!bot.currentWindow,
      ()=>{task.window=bot.currentWindow})
  }
  if(task.inspected!==window) return make('inspect','window',owns,()=>{task.inspected=window},{sources:['information']})
  const expected=sending?task.moved:count-task.moved
  if(!clean()||inBox()!==expected) return blocked('handoff-chest-contents-changed')
  const slots=sending?slotList():stock()
  const direction=sending?'deposit':'withdraw'
  const options=slots.flatMap((entry,index)=>{
    if(entry?.name!==item) return []
    const amount=Math.min(count-task.moved,entry.count)
    const ref=sending?playerRefs[index+9]:logicalSlot(window,index).ref
    if(!ref) return []
    const valid=()=>owns()&&clean()&&inBox()===expected&&(sending||logicalSlot(window,index).ref===ref)&&
      (sending?slotList():stock())[index]?.name===item&&(sending?slotList():stock())[index].count>=amount
    return [make(direction,`transfer ${direction} ${ref} ${amount}`,valid,
      ()=>{task.moved+=amount},{model:sending?'deliver':'receive',params:{item,ref,count:amount},sources:['goal','policy']})]
  })
  if(!options.length) return blocked('handoff-item-unavailable')
  const [first,...extra]=options
  first.extraChoices=extra.map(option=>({...option,sources:['recovery','policy']}))
  return first
}

module.exports={handoffGoal,planHandoff}
