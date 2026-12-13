const {Vec3}=require('vec3')
const {observation,candidateId}=require('./scripts/jepa_shared/decision')

const room=/^你被关在一个 3×3 的橡木木板房间里，西侧（x=(-?\d+)）中间有一扇橡木门。打开门并走出房间，走到 x 小于 (-?\d+) 的位置，完成后报告。$/
const directions={west:[-1,0],east:[1,0],north:[0,-1],south:[0,1]}
const isAir=b=>['air','cave_air','void_air'].includes(b?.name)

function escapeGoal(text) {
  const literal=/^逃脱\s+(\{.*\})\s*$/s.exec(text)
  if(literal) {
    const {door,direction}=JSON.parse(literal[1]) ?? {}
    if(!Array.isArray(door)||door.length!==3||!door.every(Number.isSafeInteger)||!Object.hasOwn(directions,direction))
      throw Error('无效的出口位置或方向')
    return {door,direction}
  }
  const match=room.exec(text)
  if(!match||match[1]!==match[2]) return null
  const wall=Number(match[1])
  if(!Number.isSafeInteger(wall)) throw Error('无效的出口位置')
  return {wall,direction:'west'}
}

function planEscape(bot,state,goal,pooled=false) {
  const {wall,direction}=goal
  const [dx,dz]=directions[direction]
  const floor=b=>b?.boundingBox==='block'
  const roomDoor=b=>b?.name==='oak_door'&&b.getProperties().half==='lower'
  const discovered=goal.door ? bot.blockAt(new Vec3(...goal.door)) :
    bot.findBlocks({matching:bot.registry.blocksByName.oak_door.id,maxDistance:6,count:16})
      .map(p=>bot.blockAt(p)).find(b=>roomDoor(b)&&b.position.x===wall)
  const door=roomDoor(discovered)?discovered:null
  const target=door?.position
  const atDoor=()=>target&&bot.blockAt(target)
  const isOpen=()=>roomDoor(atDoor())&&atDoor().getProperties().open===true
  const stand=target?.offset(dx,0,dz)
  const inside=target?.offset(-dx,0,-dz)
  const safeStand=p=>p&&isAir(bot.blockAt(p))&&isAir(bot.blockAt(p.offset(0,1,0)))&&floor(bot.blockAt(p.offset(0,-1,0)))
  const passageClear=()=>Boolean(safeStand(stand))
  const complete=()=>{
    const from=bot.entity.position
    if(!goal.door) return from.x<wall
    if(!target||!isOpen()) return false
    const longitudinal=(from.x-target.x-.5)*dx+(from.z-target.z-.5)*dz
    const lateral=Math.abs((from.x-target.x-.5)*dz-(from.z-target.z-.5)*dx)
    return longitudinal>.5&&lateral<1&&Math.abs(from.y-target.y)<1
  }
  const from=bot.entity.position.clone()
  const open=isOpen()
  const observed=observation('escape',{player:[from.x,from.y,from.z],yaw:bot.entity.yaw,
    door:target?[target.x,target.y,target.z]:goal.door ?? null,open,passageClear:passageClear()},
    target?[]:['door-position'])
  const goalRecord={quantities:{},preserve:{},recognitionComplete:true,direction,
    ...(goal.door?{door:goal.door}:{exitXLessThan:wall})}
  const features={goal_count:1,exit_side:direction,door_known:Number(Boolean(door)),door_open:Number(Boolean(open)),
    ...(target?{door_clear:Number(passageClear())}:{}),exited:Number(complete()),verified:0}
  const failed=state.escapeFailures ??= new Map()
  const option=(skill,command,guard,reason='visible-exit-workflow',extra={})=>{
    const action={skill,command,...(target?{position:[target.x,target.y,target.z]}:{}),...extra.params}
    const candidate=candidateId('escape',action)
    const selected={command,guard,complete,observed,goal:goalRecord,features,action,reason,
      sources:extra.sources ?? (skill.startsWith('aim')?['information']:['goal']),
      modelAction:({'open-door':{skill:'open-door'},exit:{skill:'exit'},DONE:{skill:'verify'}})[skill],
      dependencies:['known-door-and-exit'],extraChoices:[],
      ...(failed.get(candidate)===observed.version?{rejected:'failed-at-observation-version'}:{}),
      settle:result=>{
        const position=bot.entity.position
        if(!result.ok||(skill==='exit'&&(position.x-from.x)*dx+(position.z-from.z)*dz<.08))
          failed.set(candidate,observed.version)
      }}
    if(pooled) return selected
    if(selected.rejected) return {command:'say BLOCKED'}
    return {...selected,action:undefined,decision:{observation:observed,goal:goalRecord,reason,selectedId:candidate,
      candidates:[{id:candidate,action,sources:selected.sources,dependencies:selected.dependencies,execution:{command},policyScore:null}],
      predictions:[{id:candidate,modelVersion:'escape-rules',supported:false,reason:'escape-domain-not-trained'}]}}
  }
  const blocked=reason=>pooled?option('blocked','say BLOCKED',()=>!complete(),reason):{command:'say BLOCKED'}
  if(complete()) return pooled?option('DONE','say DONE',complete):{command:'say DONE',guard:complete,complete}
  if(!door) return blocked('door-not-currently-observed')
  if(open&&!passageClear()) return blocked('exit-passage-unavailable')
  const aimed=()=>{
    const hit=bot.blockAtCursor(4.5)
    return hit?.name==='oak_door'&&(hit.position.equals(target)||hit.position.equals(target.offset(0,1,0)))
  }
  const lateral=()=>Math.abs((bot.entity.position.x-target.x-.5)*dz-(bot.entity.position.z-target.z-.5)*dx)
  const facingExit=()=>-Math.sin(bot.entity.yaw)*dx-Math.cos(bot.entity.yaw)*dz>.995&&lateral()<.16
  const closed=()=>roomDoor(atDoor())&&!isOpen()
  const clearExit=()=>isOpen()&&passageClear()
  if(!open) {
    const aim=new Vec3(target.x+.5,target.y+.8,target.z+.5)
    return aimed()?option('open-door','right click',()=>closed()&&aimed(),undefined,{sources:['goal','policy']}):
      option('aim',`look at ${aim.x} ${aim.y} ${aim.z}`,closed)
  }
  const aimExit=()=>option('aim-exit',`look at ${stand.x+.5} ${from.y+1.62} ${stand.z+.5}`,clearExit)
  if(!facingExit()) {
    if(pooled&&lateral()>=.16&&safeStand(inside)) return option('align-exit',`goto ${inside.x} ${inside.y} ${inside.z}`,
      ()=>clearExit()&&safeStand(inside),'recovery-align-with-door',{sources:['recovery']})
    return aimExit()
  }
  const move=duration=>option('exit',`move forward ${duration}`,()=>clearExit()&&facingExit(),undefined,
    {params:{duration},sources:duration===750?['goal','policy']:['recovery','policy']})
  const preferred=move(750)
  if(pooled) preferred.extraChoices=[move(450)]
  return preferred
}

module.exports={escapeGoal,planEscape}
