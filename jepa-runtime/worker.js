const {spawn} = require('node:child_process')
const {createInterface} = require('node:readline')

class Worker {
  constructor(python, args, cwd) {
    this.child = spawn(python,args,{cwd,windowsHide:true,stdio:['pipe','pipe','inherit'],
      env:{...process.env,PYTHONUTF8:'1',PYTHONNOUSERSITE:'1',HF_HUB_OFFLINE:'1',OPENBLAS_NUM_THREADS:'1'}})
    this.child.on('error', error => { this.error = error })
    this.child.stdin.on('error', error => { this.error ??= error })
    this.child.on('close', () => { this.closed = true })
    this.lines = createInterface({input:this.child.stdout})[Symbol.asyncIterator]()
  }

  async read(signal) {
    signal.throwIfAborted()
    let cancel
    try {
      const aborted = new Promise((_,reject)=>{
        cancel=()=>{this.close(); reject(signal.reason)}
        signal.addEventListener('abort',cancel,{once:true})
      })
      const next = await Promise.race([this.lines.next(),aborted])
      signal.throwIfAborted()
      if(next.done) throw this.error ?? Error('JEPA process exited')
      const reply=JSON.parse(next.value)
      if(reply.error) throw Error(reply.error)
      return reply
    } finally { signal.removeEventListener('abort',cancel) }
  }

  async start(signal) {
    if(!(await this.read(signal)).ready) throw Error('JEPA process failed to initialize')
  }

  async request(payload,signal) {
    signal.throwIfAborted()
    if(this.closed || this.error) throw this.error ?? Error('JEPA process exited')
    this.child.stdin.write(JSON.stringify(payload)+'\n')
    return this.read(signal)
  }

  close() {
    this.closed=true
    this.child.stdin.destroy()
    if(this.child.exitCode===null && !this.child.signalCode && this.child.pid) this.child.kill()
  }
}
module.exports={Worker}
