const {Vec3}=require('vec3')
const {smeltGoal,planSmelt}=require('./smelt')
const {parseBlueprint,planBuild}=require('./build')
const {resourceState,planResource,resourceFeedback}=require('./resource')
const {resourceRules}=require('./multitask')
const {catalogFor,policyInput,actionSpace,commandFor,observeResult}=require('./scripts/jepa_language/adapter')
const {candidateId,observation}=require('./scripts/jepa_shared/decision')

function workflowGoal(text,bot) {
  const match=/^阶段任务\s+(\{.*\})\s*$/s.exec(text)
  if(!match) return null
  const {gather,smelt,craft,build}=JSON.parse(match[1]) ?? {}
  const recipe=smeltGoal('熔炼 '+JSON.stringify(smelt ?? null))
  if(!Number.isSafeInteger(gather)||gather<1||gather>16||recipe.input!=='oak_log'||gather<recipe.count||
    typeof craft?.item!=='string'||!Object.hasOwn(bot.registry.itemsByName,craft.item)||
    !Number.isSafeInteger(craft.repetitions)||craft.repetitions<1||craft.repetitions>16||
    !Number.isSafeInteger(craft.quantity)||craft.quantity<1||craft.quantity>64||
    !['hand','table'].includes(craft.station)) throw Error('无效的阶段任务')
  const blueprint=parseBlueprint('蓝图 '+JSON.stringify(build ?? null),bot,{floorTorch:true})
  if(blueprint.some(action=>action.position.join(' ')===recipe.position.join(' '))||
    !blueprint.some(action=>action.item===craft.item)) throw Error('蓝图需要使用制作产物且不能占据熔炉')
  return {gather,smelt:recipe,craft,blueprint}
}

const count=(bot,item)=>bot.inventory.items().reduce((sum,entry)=>sum+(entry.name===item?entry.count:0),0)
const stages=['gather','smelt','craft','build','verify']

async function planWorkflow(bot,state,goal,env) {
  const task=state.workflow ??= {index:0,resource:resourceState(bot),smelt:{},craft:{queries:{},history:[]},
    build:{goal:state.goal,failures:new Map()},failed:new Map()}
  const built=()=>goal.blueprint.every(({item,position})=>bot.blockAt(new Vec3(...position))?.name===item)
  const complete=()=>task.index===4&&built()
  const block=()=>bot.blockAt(new Vec3(...goal.smelt.position))?.name
  const inventory=env.inventory()
  const present={oak:count(bot,'oak_log'),fuel:count(bot,goal.smelt.fuel),produced:count(bot,goal.craft.item)}
  const observe=()=>observation('long',{index:task.index,inventory:inventory.map(({name,count})=>[name,count]),
    position:bot.entity.position,yaw:bot.entity.yaw,pitch:bot.entity.pitch,furnace:block() ?? null,finished:built()},
    ['terrain-outside-observation'])
  const target={quantities:{[goal.craft.item]:goal.craft.quantity},preserve:{},recognitionComplete:true,workflow:stages}
  const make=(stage,child,extra={})=>{
    const {command}=child
    const seen=observe()
    const action={skill:stage,command,...extra.params}
    const stableId=candidateId('long',action)
    return {action,command,complete,guard:()=>task.index===seen.visible.index&&(child.guard?.() ?? true),
      observed:seen,goal:target,features:{goal_count:goal.gather,material:goal.smelt.input,output_item:goal.smelt.output,
        site:'floor',skill_stage:task.index,material_available:Number(present.oak>=goal.smelt.count||
          task.smelt.smelt?.inserted>=goal.smelt.count),fuel_available:Number(present.fuel>0||task.smelt.smelt?.fueled>0),
        scoped_progress:Number(task.index>=3),verified:0},extraChoices:[],
      modelAction:command==='say BLOCKED'?undefined:extra.model===false?undefined:
        {skill:stage,...(stage==='gather'?{item:'oak_log'}:['craft','build'].includes(stage)?{item:goal.smelt.output}:{})},
      reason:extra.reason ?? 'verified-workflow-stage',sources:extra.sources ?? ['goal','policy'],
      dependencies:['current-workflow-stage','child-action-preconditions'],
      ...(child.rejected||task.failed.get(stableId)===seen.version?
        {rejected:child.rejected ?? 'failed-at-observation-version'}:{}),
      childDecision:child.decision,
      settle:result=>{
        child.settle?.(result)
        if(!result.ok) task.failed.set(stableId,seen.version)
      }}
  }
  const blocked=reason=>make(stages[task.index],{command:'say BLOCKED'},{reason,model:false})
  const advance=()=>{
    task.index++
    return planWorkflow(bot,state,goal,env)
  }
  if(task.index===0&&present.oak>=goal.gather) return advance()
  if(task.index===2&&task.craft.executed===goal.craft.repetitions&&
    present.produced-task.craft.initial>=goal.craft.quantity)
    return advance()
  if(task.index===3&&built()) return advance()
  if(task.index===4) return complete()?make('verify',{command:'say DONE',guard:complete}):blocked('workflow-blueprint-changed')

  const stage=stages[task.index]
  const gather=async (skill,quantity)=>{
    const child=await planResource(bot,task.resource,{item:'oak_log',count:quantity},{budget:env.budget,
      remaining:env.remaining,mode:'rules',compact:true,request:resourceRules,modelVersion:'resource-rules'})
    if(child.command==='say DONE') return task.index===0?advance():planWorkflow(bot,state,goal,env)
    return make(skill,{...child,settle:result=>resourceFeedback(bot,task.resource,result)},
      {sources:skill==='gather'?['goal','policy']:['recovery','policy'],params:{item:'oak_log',count:quantity}})
  }
  if(stage==='gather') return gather(stage,goal.gather)
  if(stage==='smelt') {
    const child=planSmelt(bot,task.smelt,goal.smelt,true)
    if(child.command==='say DONE'&&child.complete()) return advance()
    if(child.reason==='missing-input'&&present.oak<goal.smelt.count) return gather('recover-input',goal.smelt.count)
    const choices=[child,...child.extraChoices].map(option=>{
      const {skill,command,...params}=option.action
      return make(skill==='get-input'?'recover-input':skill==='get-fuel'?'get-fuel':stage,option,
        {params:{...params,furnace:goal.smelt.position,input:goal.smelt.input,operation:skill},
          sources:option.sources,reason:option.reason})
    })
    choices[0].extraChoices=choices.slice(1)
    return choices[0]
  }
  if(stage==='craft') {
    const craft=task.craft
    craft.initial ??= present.produced
    craft.executed ??= 0
    const {item,station}=goal.craft
    const repetitions=goal.craft.repetitions-craft.executed
    if(repetitions===0) return blocked('workflow-craft-quantity-unmet')
    const input=()=>policyInput(state.goal,{...craft,inventory:env.inventory(),workbench:env.workbench()})
    const catalog=catalogFor(bot.registry)
    const space=actionSpace(input(),catalog)
    const recipes=space.recipes.filter(r=>r.item===item&&r.stations.includes(station)&&r.max>=repetitions)
    if(!craft.queries[item]) {
      const action={skill:'recipes',item}
      return make(stage,{command:commandFor(action,space),settle:result=>Object.assign(craft,observeResult(craft,action,result))},
        {params:{item,operation:'query-recipe'},sources:['information'],model:false})
    }
    if(!recipes.length) return blocked('workflow-no-current-recipe')
    const choices=recipes.map(recipe=>{
      const action={skill:'craft',item,repetitions,station,recipeId:recipe.recipeId,version:recipe.version}
      const command=commandFor(action,space)
      return make(stage,{command,guard:()=>commandFor(action,actionSpace(input(),catalog))===command,
        settle:result=>{
          Object.assign(craft,observeResult(craft,action,result))
          if(Number.isSafeInteger(result.completedExecutions)&&result.completedExecutions>0)
            craft.executed+=Math.min(repetitions,result.completedExecutions)
        }},
        {params:{item,station,repetitions,recipeId:recipe.recipeId,recipeVersion:recipe.version}})
    })
    choices[0].extraChoices=choices.slice(1)
    return choices[0]
  }
  const child=await planBuild(bot,task.build,goal.blueprint,await env.buildWorker(),env.buildVersion,env.signal,env.budget)
  return make(stage,{...child,settle:result=>{
    if(!child.build) return
    if(result.ok) task.build.buildSteps.shift()
    else {
      task.build.buildSteps=[]
      task.build.failures.set(child.id,{version:child.version,reason:result.errorCode})
    }
  }},{params:{placementId:child.id ?? null}})
}

module.exports={workflowGoal,planWorkflow}
