const fs=require('node:fs')
const path=require('node:path')
const {createHash}=require('node:crypto')
const {Worker}=require('../../jepa-runtime/worker')
const {settings,fingerprint}=require('../../jepa-runtime/scripts/jepa_shared/decision')
const {catalogFor,counts,policyInput,actionSpace,commandFor,observeResult}=require('../../jepa-runtime/scripts/jepa_language/adapter')
const {loadGoalProgress,loadGoalRequirements}=require('../../jepa-runtime/scripts/jepa_language/goal_progress')
const {languageObservation,languagePool,forecastLanguage}=require('../../jepa-runtime/scripts/jepa_language/candidate_adapter')
const {GOALS}=require('../../jepa-runtime/scripts/jepa/task')
const {resourceState,planResource,resourceFeedback}=require('../../jepa-runtime/resource')
const {playerSlots}=require('../commands/slot_scope')
const {brief}=require('../commands/item_details')

const runtime=path.resolve(__dirname,'../../jepa-runtime')
const location=(...parts)=>path.join(runtime,...parts)
const digest=file=>createHash('sha256').update(fs.readFileSync(file)).digest('hex')
const liveInventory=bot=>playerSlots(bot).slice(9,45).filter(Boolean).map(brief)
const craftIntent=/制作|做出|做成|做[一二两三四五六七八九十\d个把根]|合成|配方|\b(?:craft|recipes?|make)\b/i
const existingMaterials=/只用背包|只用现有|不采集|不要采集|无需采集|不得补给|不许补给|\b(?:without gathering|inventory only)\b/i
const gathering=/采集|收集|砍|拾取|附近资源|找材料|寻找.*材料|\b(?:gather|collect|harvest)\b/i

function workbench(bot) {
  const id=bot.registry.blocksByName.crafting_table.id
  const eye=bot.entity.position.offset(0,bot.entity.eyeHeight||1.62,0)
  return bot.findBlocks({matching:id,maxDistance:5,count:32}).some(p=>{
    const block=bot.blockAt(p)
    return block && p.offset(.5,.5,.5).distanceTo(eye)<=4.5 && bot.canSeeBlock(block)
  })
}

class JepaClient {
  constructor(agent,options,bus) {
    this.agent=agent
    this.bus=bus
    this.model='jepa-local-v1'
    this.available=true
    this.scope=options.scope ?? 'auto'
    if(!['auto','craft','resource'].includes(this.scope)) throw Error('Invalid JEPA scope')
    this.budget=settings(['--candidate-budget',String(options.candidateBudget ?? 16)]).budget
    this.timeoutMs=options.timeoutMs ?? 90000
    if(!Number.isSafeInteger(this.timeoutMs)||this.timeoutMs<1) throw Error('Invalid JEPA timeoutMs')
    const portable=location('python','python.exe')
    const bundled=fs.existsSync(portable)
    this.python=options.python || process.env.STEVEX_JEPA_PYTHON || (bundled ? portable : null) ||
      (process.platform==='win32' && fs.existsSync('D:/py/python.exe') ? 'D:/py/python.exe' : 'python')
    const existing=path.resolve(runtime,'../runs/jepa-language/embeddinggemma-http')
    this.encoderPath=options.encoderPath || process.env.STEVEX_JEPA_ENCODER ||
      (fs.existsSync(location('encoder','model.safetensors')) ? location('encoder') :
        fs.existsSync(path.join(existing,'model.safetensors')) ? existing : null)
    if(this.encoderPath) this.encoderPath=path.resolve(this.encoderPath)
    const cached=path.resolve(runtime,'../runs/jepa-language/text-cache')
    this.textCache=path.resolve(options.textCache || (bundled || !fs.existsSync(cached) ? location('cache') : cached))
    this.logPath=options.decisionLog ? path.resolve(options.decisionLog) : null
    this.checkpoints={language:location('models','language.pt'),resource:location('models','resource.pt')}
    this.versions=Object.fromEntries(Object.entries(this.checkpoints).map(([branch,file])=>[branch,digest(file)]))
    const head=location('models','goal-head.json')
    this.goals=loadGoalRequirements(head)
    this.progress=loadGoalProgress(head,{single:true})
    this.workers=new Map()
  }

  async worker(branch,signal) {
    const existing=this.workers.get(branch)
    if(existing && !existing.closed && !existing.error) return existing
    existing?.close()
    if(branch==='language' && (!this.encoderPath || !fs.existsSync(path.join(this.encoderPath,'model.safetensors'))))
      throw Error('Set STEVEX_JEPA_ENCODER to the local EmbeddingGemma snapshot')
    const options=branch==='language' ? ['--cache',this.textCache,'--query-calibration',location('models','query-calibration.json'),
      ...(this.encoderPath ? ['--encoder-path',this.encoderPath] : [])] : []
    const worker=new Worker(this.python,[location('scripts',branch==='language'?'jepa_language':'jepa','serve.py'),
      this.checkpoints[branch],...options],runtime)
    this.workers.set(branch,worker)
    try { await worker.start(signal); return worker }
    catch(error) { worker.close(); throw error }
  }

  close() {
    for(const worker of this.workers.values()) worker.close()
    this.workers.clear()
    this.current=null
    this.state=null
  }

  async chat(_, {signal,local}) {
    const active=AbortSignal.any([signal,AbortSignal.timeout(this.timeoutMs)])
    const {bot}=this.agent
    if(bot.version!=='1.21.11') throw Error('JEPA requires Minecraft Java 1.21.11')
    const {goal,taskId,revision,remaining}=local
    if(!this.state || this.state.taskId!==taskId || this.state.revision!==revision || this.state.goal!==goal) {
      const inventory=liveInventory(bot)
      this.state={goal,taskId,revision,initialInventory:inventory,inventory,queries:{},history:[],
        failures:new Map(),visits:new Map(),resource:resourceState(bot)}
    }
    const state=this.state
    state.inventory=liveInventory(bot)
    const input=policyInput(goal,{...state,workbench:workbench(bot)})
    const recognized=this.goals(input)
    const targets=Object.entries(recognized?.targets ?? {})
    const resourceGoal=targets.length===1 && !Object.keys(recognized.preserve).length &&
      GOALS.find(g=>g.item===targets[0][0] && g.count===targets[0][1])
    const useResource=this.scope==='resource' || (this.scope==='auto' && gathering.test(goal) && !existingMaterials.test(goal))
    let proposed
    if(useResource){
      if(!resourceGoal) throw Error('JEPA resource scope requires one supported oak-chain item and quantity')
      const worker=await this.worker('resource',active)
      proposed=await planResource(bot,state.resource,resourceGoal,{budget:this.budget,remaining,
        request:payload=>worker.request(payload,active),modelVersion:this.versions.resource})
    }else{
      if(!craftIntent.test(goal) && !targets.length) throw Error('Task is outside the JEPA crafting and oak resource scope')
      const catalog=catalogFor(bot.registry)
      const space=actionSpace(input,catalog)
      const observed=languageObservation(input)
      const worker=await this.worker('language',active)
      const choices=await worker.request({operation:'propose',observationId:observed.id,input,space,limit:Math.max(8,this.budget)},active)
      const pool=languagePool({observed,space,choices:choices.candidates,reference:choices.reference,goalProgress:this.progress,
        failures:state.failures,budget:this.budget,visits:command=>state.visits.get(`${observed.version}:${command}`) ?? 0})
      const forecasts=await forecastLanguage(worker,observed,pool.candidates,this.versions.language,active,pool.goal,new Set(space.items))
      if(!pool.selected) throw Error('JEPA found no current executable candidate')
      const {action,id,execution}=pool.selected
      proposed={action,command:execution.command,version:observed.version,
        complete:()=> {
          const inventory=counts(liveInventory(bot))
          return targets.length>0 && Object.entries({...recognized.preserve,...recognized.targets})
            .every(([item,count])=>(inventory[item] ?? 0)===count)
        },
        guard:()=>action.skill!=='craft' || commandFor(action,actionSpace(policyInput(goal,{
          ...state,inventory:liveInventory(bot),workbench:workbench(bot)}),catalog))===execution.command,
        decision:{observation:observed,goal:pool.goal,candidates:pool.candidates,...forecasts,selectedId:id,reason:pool.reason}}
    }
    active.throwIfAborted()
    this.current={...proposed,useResource,state}
    return proposed.command
  }

  issued(command) {
    const current=this.current
    if(!current || command!==current.command) return null
    return {
      disposition:()=>command==='say BLOCKED' ? 'blocked' :
        command==='say DONE' ? current.complete?.() ? 'completed' : 'waiting_user' : null,
      check:()=>{
        if(this.current!==current || this.state!==current.state) return false
        try { return current.guard?.() ?? true } catch { return false }
      },
      settle:result=>{
        if(this.current!==current) return
        this.current=null
        const {state,action,version}=current
        if(current.useResource) resourceFeedback(this.agent.bot,state.resource,result)
        else if(action) {
          Object.assign(state,observeResult(state,action,result))
          const key=`${version}:${command}`
          state.visits.set(key,(state.visits.get(key)??0)+1)
          if(!result.ok) state.failures.set(fingerprint(action),{version,reason:result.errorCode})
        }
        if(this.logPath && current.decision) {
          const row={...current.decision,taskId:state.taskId,revision:state.revision,execution:{command},feedback:result}
          try { fs.appendFileSync(this.logPath,JSON.stringify(row)+'\n') }
          catch(error) { console.error('JEPA decision log:',error.message) }
        }
      }
    }
  }
}

module.exports={JepaClient}
