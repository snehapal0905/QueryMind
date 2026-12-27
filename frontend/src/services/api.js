// Thin wrapper around the FastAPI backend (proxied at /api by Vite).
async function request(path, options = {}) {
  const res = await fetch(`/api${path}`, {
    headers: options.body instanceof FormData ? {} : { 'Content-Type': 'application/json' },
    ...options,
  })
  if (!res.ok) {
    let detail = res.statusText
    try { detail = (await res.json()).detail ?? detail } catch { /* not JSON */ }
    if (res.status === 401) window.dispatchEvent(new Event('qm:signed-out'))
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail))
  }
  return res.json()
}

const post = (path, body) => request(path, { method: 'POST', body: JSON.stringify(body ?? {}) })

export const api = {
  me: () => request('/auth/me'),
  signIn: ({ email, password }) => post('/auth/signin', { email, password }),
  signUp: ({ email, password, name }) => post('/auth/signup', { email, password, name }),
  signOut: () => post('/auth/signout'),
  forgot: (email) => post('/auth/forgot', { email }),
  resetPassword: (token, password) => post('/auth/reset', { token, password }),
  confirmEmail: (token) => post('/auth/confirm', { token }),
  resendConfirmation: () => post('/auth/confirm/resend'),
  changePassword: (body) => post('/auth/password', body),
  deleteAccount: (password) => post('/auth/delete', { password }),
  preferences: () => request('/preferences'),
  savePreferences: (body) => request('/preferences', { method: 'PUT', body: JSON.stringify(body) }),
  files: () => request('/files'),
  deleteFile: (path) => request(`/files/${path.split('/').map(encodeURIComponent).join('/')}`, { method: 'DELETE' }),
  practiceNext: (id, skill) => request(`/practice/${id}/next${skill ? `?skill=${skill}` : ''}`),
  practiceCheck: (id, ex, answer, hints_used) => post(`/practice/${id}/${ex}/check`, { answer, hints_used }),
  practiceHint: (id, ex, n) => post(`/practice/${id}/${ex}/hint/${n}`),
  practiceSolution: (id, ex) => post(`/practice/${id}/${ex}/solution`),
  projectUrl: (id) => `/api/datasets/${id}/project`,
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
  // open-ended agent
  agentConfig: () => request('/autopilot/config'),
  sessions: () => request('/autopilot/sessions'),
  session: (id) => request(`/autopilot/sessions/${id}`),
  deleteSession: (id) => request(`/autopilot/sessions/${id}`, { method: 'DELETE' }),
  fileUrl: (path) => `/api/files/${path.split('/').map(encodeURIComponent).join('/')}`,
  // saved models and documents
  models: () => request('/models'),
  trainModel: (body) => post('/models', body),
  predictOne: (id, values) => post(`/models/${id}/predict`, { values }),
  scoreDataset: (id, dataset) => post(`/models/${id}/score`, { dataset }),
  deleteModel: (id) => request(`/models/${id}`, { method: 'DELETE' }),
  dashboards: () => request('/dashboards'),
  newDashboard: (body) => post('/dashboards', body),
  dashboardData: (id, filters) => post(`/dashboards/${id}/data`, { filters }),
  editDashboard: (id, body) => request(`/dashboards/${id}`, { method: 'PATCH', body: JSON.stringify(body) }),
  deleteDashboard: (id) => request(`/dashboards/${id}`, { method: 'DELETE' }),
  pinTile: (id, tile) => post(`/dashboards/${id}/tiles`, tile),
  datasetReportUrl: (id) => `/api/datasets/${id}/report`,
  documents: () => request('/documents'),
  addDocument: (file) => { const fd = new FormData(); fd.append('file', file); return request('/documents', { method: 'POST', body: fd }) },
  deleteDocument: (id) => request(`/documents/${id}`, { method: 'DELETE' }),
  reportUrl: (runId, ext) => `/api/reports/${runId}.${ext}`,
}

// Streams agent progress: calls onEvent for every NDJSON line from /api/agent/stream.
export const streamAgent = (body, onEvent) => stream('/agent/stream', body, onEvent)
export const streamMessage = (body, onEvent, signal) => stream('/autopilot/message', body, onEvent, signal)
export const streamDecision = (id, body, onEvent, signal) => stream(`/autopilot/sessions/${id}/decision`, body, onEvent, signal)

async function stream(path, body, onEvent, signal) {
  const res = await fetch(`/api${path}`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal,
  })
  if (!res.ok || !res.body) {
    if (res.status === 401) window.dispatchEvent(new Event('qm:signed-out'))
    let detail = `Agent request failed (${res.status})`
    try { detail = (await res.json()).detail ?? detail } catch { /* not JSON */ }
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail))
  }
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
