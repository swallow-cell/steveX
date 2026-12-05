const test = require('node:test')
const assert = require('node:assert/strict')
const {buildPool, alignPredictions, observation, fingerprint, candidateId, settings} = require('../jepa-runtime/scripts/jepa_shared/decision')
const {languageObservation, languagePool, forecastLanguage} = require('../jepa-runtime/scripts/jepa_language/candidate_adapter')
const {resourcePool, resourceAction} = require('../jepa-runtime/scripts/jepa_shared/resource_adapter')

const station = (version, repetitions, station) => ({skill:'craft', item:'stick', recipeId:0, version, repetitions, station})
const proposal = action => ({action})
const query = item => ({skill:'recipes',item})
const craft = station('current', 1, 'hand')
const input = extra => ({instruction:'fixture', inventory:[{name:'oak_planks',count:8}], workbench:true,
  initialInventory:[], history:[], queries:[], ...extra})
const space = {items:['stick','oak_planks','oak_log'],
  recipes:[{item:'stick',recipeId:0,version:'current',max:2,stations:['hand','table']}]}

test('candidate IDs preserve complete parameters and combine sources independent of key order', () => {
  const observed = observation('language',{},[])
  const goal = [...[station('next',1,'hand'),station('current',2,'hand'),station('current',1,'table')].map(proposal),
    proposal(Object.fromEntries(Object.entries(craft).reverse()))]
  const {candidates} = buildPool(observed,{policy:[{action:craft,policyScore:-2}],goal},action=>action)
  assert.equal(candidates.length,4)
  assert.deepEqual(candidates[0].sources,['policy','goal'])
  assert.equal(candidates[0].policyScore,-2)
  assert.equal(candidates[0].id,candidateId('language',craft))
  assert.equal(new Set(candidates.map(c=>c.id)).size,4)
  assert.notEqual(candidateId('language',craft),candidateId('resource',craft))
})

test('reservations survive policy overflow and unused places spill to other sources', () => {
  const observed = observation('language',{},[])
  const choices = prefix => Array.from({length:20},(_,i)=>proposal(query(prefix+i)))
  const sources = {policy:choices('p'),goal:choices('g'),information:choices('i'),recovery:choices('r')}
  const distribution = budget => buildPool(observed,sources,x=>x,budget).candidates
    .reduce((out,{sources:[source]})=>({...out,[source]:(out[source]??0)+1}),{})
  assert.deepEqual(distribution(16),{policy:8,goal:4,information:2,recovery:2})
  assert.deepEqual(distribution(8),{policy:4,goal:2,information:1,recovery:1})
  assert.equal(buildPool(observed,{policy:sources.policy},x=>x).candidates.length,16)
  assert.throws(()=>settings(['--candidate-budget','65']),/budget/)
})

test('unknown inventory keeps information, stale craft is rejected, and goals reach the forecast by ID', async () => {
  const choices = [{action:station('stale',1,'hand'),score:-1}]
  const failures = new Map()
  const goalProgress = {propose:()=>({goals:{targets:{stick:4},preserve:{}},generated:[craft,query('oak_planks')],
    active:true,incomplete:true})}
  const observed = languageObservation(input())
  const pool = languagePool({observed,space,choices,reference:choices,goalProgress,failures,budget:16,visits:()=>0})
  assert.equal(pool.selected.execution.command,'craft stick 1 hand 0')
  assert.deepEqual(pool.selected.sources,['goal'])
  assert.equal(pool.rejected.length,1)
  const {predictions:result} = await forecastLanguage({request:async request=>{
    assert.equal(request.observationId,observed.id)
    assert.deepEqual(request.candidates.find(({id})=>id===pool.selected.id).action,craft)
    return {predictions:request.candidates.map(({id,action})=>({id,supported:true,result:{skill:action.skill}})).reverse()}
  }},observed,pool.candidates,'frozen',AbortSignal.timeout(1000))
  assert.deepEqual(result.map(({id})=>id),pool.candidates.map(({id})=>id))
  assert.ok(result.every(({modelVersion})=>modelVersion==='frozen'))
  assert.throws(()=>alignPredictions(pool.candidates,result.slice(1),'frozen'),/Incomplete/)
  assert.throws(()=>alignPredictions(pool.candidates,[result[0],result[0]],'frozen'),/Invalid/)
  const unknown = languageObservation(input({inventory:null}))
  const unavailable = languagePool({observed:unknown,space:{...space,recipes:[]},choices,reference:choices,
    failures,budget:16,visits:()=>0})
  assert.ok(unknown.unknown.includes('inventory'))
  assert.deepEqual(unavailable.selected.action,{skill:'inventory'})
  assert.equal(unavailable.goal.recognitionComplete,false)
})

test('recovery excludes unchanged failed action, supplies information, and allows a new observation version', () => {
  const history = [{skill:'craft',item:'stick',ok:false,errorCode:'MISSING_MATERIALS'}]
  const prior = languageObservation(input({history}))
  const failures = new Map([[fingerprint(craft),{version:prior.version,reason:history[0].errorCode}]])
  const choices = [{action:craft,score:-1}]
  const run = observed => languagePool({observed,space,choices,reference:choices,failures,budget:16,visits:()=>0})
  const pool = run(prior)
  assert.deepEqual(pool.selected.action,query('stick'))
  assert.equal(pool.reason,'recovery')
  assert.ok(pool.rejected.some(result => result.reason.includes('observation version')))
  assert.ok(run(languageObservation(input({history,inventory:[]}))).candidates.some(({action})=>action.skill==='craft'))
})

test('resource IDs include both coordinates and entity identity; exploration bypasses acquisition utility', async () => {
  const make = (id,kind,x,y) => ({id,kind,ruleCost:x,feature:[x],target:{x,y,z:0},
    stand:{x,y,z:1}})
  const explore = make('explore','explore',1,3)
  const failed = make('failed','harvest',2,3)
  const alternate = make('new','harvest',2,4)
  const observed = observation('resource',{vector:[]},[])
  const id = action => candidateId('resource',resourceAction(action))
  const run = expert => resourcePool({observed,actions:[explore,failed,alternate],goal:{item:'oak_log',count:1},
    history:[{ok:false,id:failed.id,candidateId:id(failed),version:observed.version,error:'NO_PATH'}],
    expert,mode:'prediction',budget:16,validate:()=>true,modelVersion:'frozen',
    request:async message=>message.operation==='propose' ? {proposals:[]} :
      {predictions:message.candidates.map(({id,skill})=>skill==='explore' ?
        {id,supported:false,reason:'outside-resource-acquisition-model'} :
        {id,supported:true,result:{probability:.9,durationSeconds:1}}).reverse()}})
  const acquisition = await run(1)
  assert.equal(acquisition.selected,alternate)
  assert.deepEqual(acquisition.candidates.find(c=>c.id===id(alternate)).sources,['goal','recovery'])
  assert.ok(acquisition.predictions.find(p=>p.id===id(alternate)).supported)
  assert.equal((await run(0)).selected,explore)
  const drop = {...alternate,kind:'pickup',target:{...alternate.target,entityId:13}}
  assert.notEqual(id(drop),id({...drop,target:{...drop.target,entityId:14}}))
})
