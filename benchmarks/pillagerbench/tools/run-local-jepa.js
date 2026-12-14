const fs = require('node:fs')
const net = require('node:net')
const path = require('node:path')
const { spawn } = require('node:child_process')
const { parseArgs } = require('node:util')
const { Runner } = require('../harness/runner')
const { caseOf, matchSeed } = require('../harness/catalog')

async function checkPorts(ports) {
  const listeners = []
  try {
    for (const port of ports) {
      const server = net.createServer()
      await new Promise((resolve, reject) => {
        server.once('error', reject)
        server.listen(port, '127.0.0.1', resolve)
      })
      listeners.push(server)
    }
  } finally {
    await Promise.all(listeners.map(server => new Promise(resolve => server.close(resolve))))
  }
}

async function main() {
  const { values } = parseArgs({ options: {
    stage: {type: 'string'}, output: {type: 'string'}, python: {type: 'string'},
    case: {type: 'string', default: '1'}, repeat: {type: 'string', default: '1'},
    episodes: {type: 'string', default: '5'}, seed: {type: 'string', default: '20261204'},
    'mc-port': {type: 'string', default: '41684'}, 'bridge-port': {type: 'string', default: '41690'},
    'web-port': {type: 'string', default: '41699'},
  } })
  if (!values.stage || !values.output) throw Error('Use --stage <patched PillagerBench> --output <new directory>')
  const root = path.resolve(__dirname, '../../..')
  const stage = path.resolve(values.stage)
  const out = path.resolve(values.output)
  const matchCase = Number(values.case), repeat = Number(values.repeat), episodes = Number(values.episodes)
  const baseSeed = Number(values.seed)
  const mcPort = Number(values['mc-port']), bridgePort = Number(values['bridge-port']), webPort = Number(values['web-port'])
  const ports = [mcPort, webPort, ...Array.from({length: 4}, (_, index) => bridgePort + index)]
  if (new Set(ports).size !== ports.length || ports.some(port => !Number.isInteger(port) || port < 1024 || port > 65535)) throw Error('Use distinct unprivileged ports')
  if (!Number.isSafeInteger(baseSeed) || baseSeed < 0 || ![1, 2, 3].includes(repeat) ||
      ![1, 2, 3, 4, 5].includes(episodes)) throw Error('Invalid seed, repeat or episode count')
  const { scenario } = caseOf(matchCase)
  for (const file of ['main.py', 'agents/stevex_team.py', 'bench/mc_server/server.jar', `bench/mc_server/${scenario}/level.dat`]) {
    if (!fs.existsSync(path.join(stage, file))) throw Error(`Missing PillagerBench input: ${file}`)
  }
  const controller = path.resolve(__dirname, '../arms/stevex-team.js')
  const venv = path.join(stage, process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python')
  const python = values.python || (fs.existsSync(venv) ? venv : 'python')
  const context = {
    exp: { name: 'local-jepa' },
    config: {
      pillagerbench: { mcPort, bridgePort, serverVersion: '1.19.4' },
      arms: { B: { agent: 'stevex_team', webPort } },
      match: { episodes, episodeTimeoutSec: 120 },
    },
  }
  const config = Runner.prototype.matchConfig.call(context, { arm: 'B', case: matchCase, repeat }, out, matchSeed(baseSeed, matchCase, repeat))
  config.agents.stevex_team.node = process.execPath
  await checkPorts(ports)
  fs.mkdirSync(out)
  fs.writeFileSync(path.join(out, 'match.yaml'), JSON.stringify(config, null, 2))
  const log = fs.openSync(path.join(out, 'run.log'), 'w')
  let child
  try {
    child = spawn(python, ['main.py', '-cd', out, '-cn', 'match'], {
      cwd: stage, stdio: ['ignore', log, log],
      env: { ...process.env, PYTHONUTF8: '1', STEVEX_PILLAGER_PROVIDER: 'jepa',
        STEVEX_PILLAGER_ROOT: root, STEVEX_TEAM_CONTROLLER: controller,
        JAVA_TOOL_OPTIONS: [process.env.JAVA_TOOL_OPTIONS, '-Dfile.encoding=UTF-8 -Dstdout.encoding=UTF-8 -Dstderr.encoding=UTF-8'].filter(Boolean).join(' ') },
    })
  } finally { fs.closeSync(log) }
  const code = await new Promise((resolve, reject) => {
    child.once('error', reject)
    child.once('exit', resolve)
  })
  if (code !== 0) throw Error(`PillagerBench failed (${code}); inspect ${path.join(out, 'run.log')}`)
  for (let i = 0; i < episodes; i++) {
    const trial = JSON.parse(fs.readFileSync(path.join(out, 'logs', 'scenario0', `episode${i}`, 'trial.json'), 'utf8'))
    const { red_team: red, blue_team: blue } = trial.score?.final ?? {}
    if (!trial.valid || trial.timeout_s !== 120 || !Number.isFinite(red) || !Number.isFinite(blue)) {
      throw Error(`Invalid referee result in episode ${i + 1}`)
    }
    console.log(`Episode ${i + 1}: Red ${red} - Blue ${blue}`)
  }
}

main().catch(error => { console.error(error.message); process.exitCode = 1 })
