const fs=require('node:fs')
const path=require('node:path')
const {createHash}=require('node:crypto')
const {Worker}=require('../../jepa-runtime/worker')
const {settings,fingerprint}=require('../../jepa-runtime/scripts/jepa_shared/decision')
const {catalogFor,counts,policyInput,actionSpace,commandFor,observeResult}=require('../../jepa-runtime/scripts/jepa_language/adapter')
const {loadGoalProgress,loadGoalRequirements}=require('../../jepa-runtime/scripts/jepa_language/goal_progress')
const {languageObservation,languagePool,forecastLanguage,selectLanguage}=require('../../jepa-runtime/scripts/jepa_language/candidate_adapter')
const {selectionMode,safeForecast}=require('../../jepa-runtime/scripts/jepa_shared/selection')
const {GOALS}=require('../../jepa-runtime/scripts/jepa/task')
const {resourceState,planResource,resourceFeedback}=require('../../jepa-runtime/resource')
const multitask=require('../../jepa-runtime/multitask')
const {parseBlueprint,planBuild}=require('../../jepa-runtime/build')
const {smeltGoal,planSmelt}=require('../../jepa-runtime/smelt')
const {escapeGoal,planEscape}=require('../../jepa-runtime/escape')
const {skillPool}=require('../../jepa-runtime/skill_pool')
const {handoffGoal,planHandoff}=require('../../jepa-runtime/handoff')
const {giveGoal,planGive}=require('../../jepa-runtime/give')
const {workflowGoal,planWorkflow}=require('../../jepa-runtime/workflow')
const {mushroomWarGoal,planMushroomWar}=require('../../jepa-runtime/mushroom_war')
const {dashAndDineGoal,planDashAndDine}=require('../../jepa-runtime/dash_and_dine')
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
    this.backend=options.backend ?? 'unified-v1'
    this.available=true
    if(!['unified-v1','multitask-v2','multitask-v2-coverage','vljepa','vljepa-remote'].includes(this.backend)) throw Error('Invalid JEPA backend')
    this.vljepa=this.backend==='vljepa'
    this.remote=this.backend==='vljepa-remote'
    this.coverage=this.backend==='multitask-v2-coverage'
    this.multitask=this.coverage||this.backend==='multitask-v2'||this.vljepa||this.remote
    this.model=this.remote ? 'vljepa-remote' : this.vljepa ? 'vljepa' : this.multitask ? 'multitask-shared-v2' : 'jepa-local-v1'
    const brain=agent?.config?.brain ?? {}
    this.vision=options.vision ?? brain.vision ?? false
    this.captureMode=options.captureMode ?? brain.captureMode ?? 'on-demand'
    this.perception=options.perception ?? brain.perception ?? 'text'
    this.available=true
    this.selectionMode=selectionMode(options.selectionMode)
    this.hybridCalibration=options.hybridCalibration
    this.scope=options.scope ?? 'auto'
    if(!['auto','craft','resource'].includes(this.scope)) throw Error('Invalid JEPA scope')
    this.budget=settings(['--candidate-budget',String(options.candidateBudget ?? 16)]).budget
    this.coverageMode=settings(['--decision-mode',options.coverageMode ?? 'pool']).mode
    this.timeoutMs=options.timeoutMs ?? 90000
    if(!Number.isSafeInteger(this.timeoutMs)||this.timeoutMs<1) throw Error('Invalid JEPA timeoutMs')
    const portable=location('python','python.exe')
    const bundled=fs.existsSync(portable)
    this.python=options.python || process.env.STEVEX_JEPA_PYTHON || (bundled ? portable : 'python')
    const existing=path.resolve(runtime,'../runs/jepa-language/embeddinggemma-http')
    this.encoderPath=options.encoderPath || process.env.STEVEX_JEPA_ENCODER ||
      (fs.existsSync(location('encoder','model.safetensors')) ? location('encoder') :
        fs.existsSync(path.join(existing,'model.safetensors')) ? existing : null)
    if(this.encoderPath) this.encoderPath=path.resolve(this.encoderPath)
    const cached=path.resolve(runtime,'../runs/jepa-language/text-cache')
    this.textCache=path.resolve(options.textCache || (bundled || !fs.existsSync(cached) ? location('cache') : cached))
    this.logPath=options.decisionLog ? path.resolve(options.decisionLog) : null
    this.remoteUrl=options.remoteUrl || process.env.STEVEX_VLJEPA_URL || 'http://127.0.0.1:8000/score'
    this.visionLog=options.visionLog ? path.resolve(options.visionLog) : null
    this.checkpoints=this.remote ? {vljepa:path.join(__dirname,'vljepa_remote.js')} :
      this.vljepa ? {vljepa:location('inference.py')} :
      this.multitask ? {multitask:path.resolve(options.checkpoint ||
      location('models','multitask-shared-v2.pt'))} :
      {language:location('models','language.pt'),resource:location('models','resource.pt')}
    if(this.multitask&&!this.vljepa&&!this.remote) this.checkpoints.resource=location('models','resource.pt')
    if(this.coverage) this.checkpoints.coverage=path.resolve(options.coverageCheckpoint||
      location('models','multitask-coverage-v2.pt'))
    this.versions=Object.fromEntries(Object.entries(this.checkpoints).map(([branch,file])=>[branch,digest(file)]))
    const head=location('models','goal-head.json')
    this.goals=loadGoalRequirements(head)
    this.progress=loadGoalProgress(head,{single:true})
    this.workers=new Map()
  }

  branch() { return this.remote ? 'vljepa-remote' : this.vljepa ? 'vljepa' : this.multitask ? 'multitask' : 'language' }

  version() { return this.remote ? 'vljepa-remote' : this.versions[this.branch()] }

  async captureVision(signal,local) {
    if(!this.remote || !this.vision || this.captureMode!=='per-decision') return null
    if(!this.agent?.captureObservation) throw Error('vision capture requires an agent renderer')
    const result=await this.agent.captureObservation({signal})
    signal?.throwIfAborted?.()
    if(!result.ok) throw Error(`vision capture failed: ${result.error}`)
    const file=result.observation?.frame?.rgb?.path || result.observation?.frame?.rgb?.file
    if(!file) throw Error('vision capture produced no RGB path')
    const base64=fs.readFileSync(file).toString('base64')
    const worker=await this.worker('vljepa-remote',signal)
    worker.setImage(`data:image/png;base64,${base64}`)
    // Keep the frame so post-decision scoring reuses it instead of taking a second capture:
    // one decision is one frame, as the protocol requires (and it halves the capture cost).
    this.decisionFrame={base64,file,at:Date.now(),goal:local?.goal??null,revision:local?.revision??null}
    if(this.visionLog) try {
      fs.appendFileSync(this.visionLog,JSON.stringify({at:new Date().toISOString(),requestId:result.observation.revision,
        file,reason:'per-decision'})+'\n')
    } catch(error) { console.error('VL-JEPA vision log:',error.message) }
    return result.observation
  }

  /** The frame captured for the decision in progress, if it is still the right one. */
  frameFor(local) {
    const frame=this.decisionFrame
    if(!frame||Date.now()-frame.at>120000) return null
    if(local?.goal&&frame.goal!==local.goal) return null
    return frame
  }

  async worker(branch,signal) {
    const existing=this.workers.get(branch)
    if(existing && !existing.closed && !existing.error) return existing
    existing?.close()
    if(branch==='vljepa-remote') {
      const {RemoteJepaWorker}=require('./vljepa_remote')
      const worker=new RemoteJepaWorker({url:this.remoteUrl,timeoutMs:this.timeoutMs,logPath:this.visionLog})
      this.workers.set(branch,worker)
      return worker
    }
    if(branch==='language' && (!this.encoderPath || !fs.existsSync(path.join(this.encoderPath,'model.safetensors'))))
      throw Error('Set STEVEX_JEPA_ENCODER to the local EmbeddingGemma snapshot')
    const options=branch==='language' ? ['--cache',this.textCache,'--query-calibration',location('models','query-calibration.json'),
      ...(this.encoderPath ? ['--encoder-path',this.encoderPath] : [])] : branch==='coverage'?['--coverage']:[]
    const entry=branch==='vljepa' ? location('inference.py') :
      ['multitask','coverage'].includes(branch) ? location('multitask_serve.py') :
      location('scripts',branch==='language'?'jepa_language':'jepa','serve.py')
    const worker=new Worker(this.python,[entry,
      ...(branch==='vljepa' ? [] : [this.checkpoints[branch]]),...options],runtime)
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

  async selectSkill(proposal,instruction,signal) {
    // Only planners that build a coverage observation can be ranked by the skill pool; the give planner
    // has no observation (one drop target, nothing to choose between), so pass it through unchanged.
    if(!proposal?.observed||!proposal?.features) return proposal
    const worker=this.coverageMode==='legacy'?null:await this.worker('coverage',signal)
    const {observed,goal,features,extraChoices=[]}=proposal
    const selected=await skillPool({observed,goal,features,choices:[proposal,...extraChoices],worker,instruction,
      version:this.versions.coverage,signal,budget:this.budget,mode:this.coverageMode,
      selectionMode:this.selectionMode,calibration:this.hybridCalibration})
    // Command-specific settle handlers own furnace, doorway and staged task state.
    return {...selected,action:undefined}
  }

  async chat(messages, options) {
    const command = await this.plan(messages, options)
    const match = /^look at (\S+) (\S+) (\S+)$/.exec(command)
    if (!match) return command
    const eye = this.agent.bot.entity
    const [x, y, z] = match.slice(1).map(Number)
    if (![x, y, z].every(Number.isFinite)) return command
    const dx = x - eye.position.x, dz = z - eye.position.z
    const dy = y - eye.position.y - (eye.eyeHeight ?? eye.height)
    const yaw = Math.atan2(-dx, dz) * 180 / Math.PI
    const pitch = -Math.atan2(dy, Math.hypot(dx, dz)) * 180 / Math.PI
    const adjusted = `look angle ${yaw} ${pitch}`
    if (this.current?.command === command) this.current.command = adjusted
    return adjusted
  }

  async plan(_, {signal,local}) {
    const decisionStarted=Date.now()
    const active=AbortSignal.any([signal,AbortSignal.timeout(this.timeoutMs)])
    const {bot}=this.agent
    const {goal,taskId,revision,remaining}=local
    const odyssey=this.multitask&&this.scope!=='craft'?
      /^在你附近有 ([2-5]) 根橡木原木，走过去把它们全部采集到背包，完成后报告。$/.exec(goal):null
    const mushroom=this.coverage&&this.scope==='auto' ? mushroomWarGoal(goal) : null
    const dining=this.coverage&&this.scope==='auto' ? dashAndDineGoal(goal,bot.username) : null
    if(!['1.21.11','1.21.1'].includes(bot.version)&&!(bot.version==='1.19.2'&&odyssey)&&
        !(bot.version==='1.19.4'&&(mushroom||dining)))
      throw Error('JEPA requires Minecraft Java 1.21.11 or 1.21.1 outside supported benchmark scenarios')
    if(!this.state || this.state.taskId!==taskId || this.state.revision!==revision || this.state.goal!==goal) {
      const inventory=liveInventory(bot)
      this.state={goal,taskId,revision,initialInventory:inventory,inventory,queries:{},history:[],
        failures:new Map(),visits:new Map(),resource:resourceState(bot)}
    }
    const state=this.state
    if(dining) {
      const proposed=await planDashAndDine(bot,state,dining,{inventory:()=>liveInventory(bot),
        worker:branch=>this.worker(branch,active),versions:this.versions,budget:this.budget,signal:active})
      active.throwIfAborted()
      this.current={...proposed,state,started:decisionStarted}
      return proposed.command
    }
    if(mushroom) {
      const proposed=await planMushroomWar(bot,state,mushroom,{inventory:liveInventory(bot),
        worker:branch=>this.worker(branch,active),versions:this.versions,budget:this.budget,signal:active})
      active.throwIfAborted()
      this.current={...proposed,state,started:decisionStarted}
      return proposed.command
    }
    const smelt=this.multitask&&this.scope==='auto'?smeltGoal(goal):null
    const escape=this.multitask&&this.scope==='auto'?escapeGoal(goal):null
    const give=this.multitask&&this.scope==='auto'?giveGoal(goal,bot):null
    const handoff=this.coverage&&this.scope==='auto'?handoffGoal(goal,bot):null
    const workflow=this.coverage&&this.scope==='auto'?workflowGoal(goal,bot):null
    if(smelt||escape||give||handoff||workflow) {
      let proposed=smelt?planSmelt(bot,state,smelt,this.coverage):
        escape?planEscape(bot,state,escape,this.coverage):give?planGive(bot,state,give):handoff?planHandoff(bot,state,handoff):
          await planWorkflow(bot,state,workflow,{inventory:()=>liveInventory(bot),workbench:()=>workbench(bot),
            signal:active,remaining,budget:this.budget,buildWorker:()=>this.worker('multitask',active),
            buildVersion:this.versions.multitask})
      if(this.coverage) proposed=await this.selectSkill(proposed,goal,active)
      active.throwIfAborted()
      this.current={...proposed,state}
      return proposed.command
    }
    const blueprint=this.multitask && this.scope==='auto' ? parseBlueprint(goal,bot) : null
    if(blueprint) {
      await this.captureVision(active,local)
      const worker=await this.worker(this.branch(),active)
      // The build planner scores its own candidates, so it needs the goal text for the instruction.
      state.goal=goal
      const proposed=await planBuild(bot,state,blueprint,worker,this.version(),active,this.budget)
      active.throwIfAborted()
      this.current={...proposed,state}
      return proposed.command
    }
    state.inventory=liveInventory(bot)
    const input=policyInput(goal,{...state,workbench:workbench(bot)})
    const recognized=this.goals(input)
    const targets=Object.entries(recognized?.targets ?? {})
    const resourceGoal=odyssey ? {item:'oak_log',count:Number(odyssey[1])} :
      targets.length===1 && !Object.keys(recognized.preserve).length &&
      GOALS.find(g=>g.item===targets[0][0] && g.count===targets[0][1])
    const useResource=this.scope==='resource' || (this.scope==='auto' && gathering.test(goal) && !existingMaterials.test(goal))
    let proposed
    if(useResource){
      if(!resourceGoal) throw Error('JEPA resource scope requires one supported oak-chain item and quantity')
      const worker=await this.worker('resource',active)
      proposed=await planResource(bot,state.resource,resourceGoal,{budget:this.budget,remaining,
        compact:Boolean(odyssey),
        request:worker ? payload=>worker.request(payload,active) : multitask.resourceRules,
        mode:this.selectionMode,calibration:this.hybridCalibration,modelVersion:this.versions.resource})
    }else{
      if(!craftIntent.test(goal) && !targets.length) throw Error('Task is outside the JEPA crafting and oak resource scope')
      const catalog=catalogFor(bot.registry)
      const space=actionSpace(input,catalog)
      const observed=languageObservation(input)
      await this.captureVision(active,local)
      const worker=await this.worker(this.branch(),active)
      const choices=this.multitask ?
        await multitask.proposeCraft(worker,observed,space,recognized,this.version(),active,this.budget) :
        await worker.request({operation:'propose',observationId:observed.id,input,space,limit:Math.max(8,this.budget)},active)
      let pool=languagePool({observed,space,choices:choices.candidates,reference:choices.reference,goalProgress:this.progress,
        failures:state.failures,budget:this.budget,visits:command=>state.visits.get(`${observed.version}:${command}`) ?? 0})
      const forecasts=await safeForecast(pool.candidates,this.version(),async()=>this.multitask ?
        await multitask.forecast(worker,observed,'craft',multitask.craftState(input),goal,pool.candidates,this.version(),active) :
        await forecastLanguage(worker,observed,pool.candidates,this.versions.language,active,pool.goal,new Set(space.items)),active)
      pool=selectLanguage(pool,forecasts,observed,this.selectionMode,this.hybridCalibration)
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
        decision:{...pool,selected:undefined,observation:observed,...forecasts,selectedId:id,
          checkpoints:this.checkpoints,modelVersions:this.versions}}
    }
    active.throwIfAborted()
    if(proposed.decision) Object.assign(proposed.decision,{decisionLatencyMs:Date.now()-decisionStarted,
      checkpoints:this.checkpoints,modelVersions:this.versions})
    this.current={...proposed,useResource,state,started:Date.now()}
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
        let valid=false
        try { valid=current.guard?.() ?? true } catch {}
        if(!valid && current.decision) {
          current.decision.overrideReason='preflight-rejected'
          if(this.logPath) fs.appendFileSync(this.logPath,JSON.stringify({...current.decision,
            taskId:current.state.taskId,execution:{command,executed:false},feedback:{ok:false,errorCode:'PREFLIGHT_REJECTED'}})+'\n')
        }
        return valid
      },
      settle:result=>{
        if(this.current!==current) return
        this.current=null
        const {state,action,version}=current
        current.settle?.(result)
        if(current.build) {
          if(result.ok) state.buildSteps.shift()
          else {
            state.failures.set(current.id,{version,reason:result.errorCode})
            state.buildSteps=[]
          }
        } else if(current.useResource) resourceFeedback(this.agent.bot,state.resource,result)
        else if(action) {
          Object.assign(state,observeResult(state,action,result))
          const key=`${version}:${command}`
          state.visits.set(key,(state.visits.get(key)??0)+1)
          if(!result.ok) state.failures.set(fingerprint(action),{version,reason:result.errorCode})
        }
        if(this.logPath && current.decision) {
          const row={...current.decision,taskId:state.taskId,revision:state.revision,
            execution:{command,selectedId:current.decision.selectedId??current.decision.poolSelectionId},feedback:result,
            elapsedMs:Date.now()-current.started,actualSuccessor:{inventory:liveInventory(this.agent.bot),position:this.agent.bot.entity.position},
            taskComplete:current.complete?.()??null,
            resourceMacroOutcome:current.useResource?state.resource.history.at(-1)??null:undefined,
            ...(current.childDecision?{childDecision:current.childDecision}:{})}
          try { fs.appendFileSync(this.logPath,JSON.stringify(row)+'\n') }
          catch(error) { console.error('JEPA decision log:',error.message) }
        }
      }
    }
  }
}

module.exports={JepaClient}
