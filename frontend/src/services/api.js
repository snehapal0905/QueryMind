// Thin wrapper around the FastAPI backend (proxied at /api by Vite).
async function request(path, options = {}) {
  const res = await fetch(`/api${path}`, {
    headers: options.body instanceof FormData ? {} : { 'Content-Type': 'application/json' },
    ...options,
  })
  if (!res.ok) {
    let detail = res.statusText
    try { detail = (await res.json()).detail ?? detail } catch { /* not JSON */ }
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail))
  }
  return res.json()
}

const post = (path, body) => request(path, { method: 'POST', body: JSON.stringify(body ?? {}) })

export const api = {
  health: () => request('/health'),
  datasets: () => request('/datasets'),
  dataset: (id) => request(`/datasets/${id}`),
  samples: () => request('/datasets/samples'),
  loadSample: (name) => request(`/datasets/samples/${name}`, { method: 'POST' }),
  upload: (file) => { const fd = new FormData(); fd.append('file', file); return request('/datasets/upload', { method: 'POST', body: fd }) },
  deleteDataset: (id) => request(`/datasets/${id}`, { method: 'DELETE' }),
  runSql: (id, sql) => post(`/datasets/${id}/sql`, { sql }),
  sqlHistory: (id) => request(`/datasets/${id}/sql/history`),
  knowledge: (id) => request(`/datasets/${id}/knowledge`),
  searchKnowledge: (id, q, mode) => request(`/datasets/${id}/knowledge/search?q=${encodeURIComponent(q)}&mode=${mode}`),
  predict: (id, target) => post(`/datasets/${id}/ml/predict`, { target }),
  anomalies: (id, contamination) => post(`/datasets/${id}/ml/anomalies`, { contamination }),
  clusters: (id) => post(`/datasets/${id}/ml/clusters`, {}),
  forecast: (id, question, horizon) => post(`/datasets/${id}/ml/forecast`, { question, horizon }),
  experiments: (id) => request(`/datasets/${id}/ml/experiments`),
  runs: () => request('/agent/runs'),
  run: (id) => request(`/agent/runs/${id}`),
  reportUrl: (runId, ext) => `/api/reports/${runId}.${ext}`,
}

// Streams agent progress: calls onEvent for every NDJSON line from /api/agent/stream.
export async function streamAgent(body, onEvent) {
  const res = await fetch('/api/agent/stream', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  })
  if (!res.ok || !res.body) throw new Error(`Agent request failed (${res.status})`)
  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const lines = buffer.split('\n')
    buffer = lines.pop()
    for (const line of lines) if (line.trim()) onEvent(JSON.parse(line))
  }
  if (buffer.trim()) onEvent(JSON.parse(buffer))
}
