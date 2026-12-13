const fs = require('node:fs')

// Remote VL-JEPA scorer. Implements the same `request(payload)` contract as the
// local Worker (jepa-runtime/worker.js), so JepaClient's candidate pool and
// selection logic are reused unchanged. The current per-decision RGB frame is
// attached as base64 and consumed by exactly one request.
function candidateText(action) {
  if (typeof action === 'string') return action
  if (action?.text) return String(action.text)
  if (!action || typeof action !== 'object') return String(action)
  const parts = [action.skill || action.command || '']
  for (const key of ['item', 'from', 'to', 'position', 'direction', 'count', 'repetitions', 'station', 'block', 'volume']) {
    const value = action[key]
    if (value === undefined || value === null) continue
    parts.push(Array.isArray(value) ? value.join(',') : String(value))
  }
  return parts.filter(Boolean).join(' ')
}

class RemoteJepaWorker {
  constructor(options = {}) {
    this.url = options.url || process.env.STEVEX_VLJEPA_URL || 'http://127.0.0.1:8000/score'
    this.timeoutMs = options.timeoutMs || 120000
    this.image = null
    this.closed = false
    this.logPath = options.logPath || null
  }

  setImage(image) {
    this.image = image
  }

  async request(payload, signal) {
    if (this.closed) throw Error('VL-JEPA remote worker is closed')
    const candidates = (payload.candidates || []).map(entry => ({
      id: entry.id,
      text: candidateText(entry.action),
    }))
    const controller = new AbortController()
    const abort = () => controller.abort(signal?.reason)
    signal?.addEventListener('abort', abort, { once: true })
    const timer = setTimeout(() => controller.abort(new Error('vljepa-timeout')), this.timeoutMs)
    try {
      const response = await fetch(this.url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: this.image, instruction: payload.instruction || '', candidates }),
        signal: controller.signal,
      })
      const data = await response.json()
      if (!response.ok) throw Error(data.error || `VL-JEPA remote ${response.status}`)
      if (this.logPath) {
        try {
          fs.appendFileSync(this.logPath, JSON.stringify({ at: new Date().toISOString(),
            instruction: payload.instruction || '', candidates, predictions: data.predictions }) + '\n')
        } catch (error) { console.error('VL-JEPA vision log:', error.message) }
      }
      const predictions = (data.predictions || []).map(entry => ({
        id: entry.id,
        supported: true,
        result: { score: entry.score, latent: Array.isArray(entry.latent) ? entry.latent : [] },
      }))
      // The shared forecast contract is ranked output: `forecast()` derives its `order` from this
      // array, so returning the request order would turn every selection into "first candidate".
      predictions.sort((a, b) => b.result.score - a.result.score)
      return { predictions }
    } finally {
      clearTimeout(timer)
      signal?.removeEventListener('abort', abort)
    }
  }

  close() { this.closed = true }
}

module.exports = { RemoteJepaWorker, candidateText }
