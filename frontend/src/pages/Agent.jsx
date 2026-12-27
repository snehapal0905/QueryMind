import { AlertTriangle, Bot, Check, ChevronRight, FileDown, FileText, Loader2, LayoutGrid, Lock, Paperclip, Pin, Plus, Send, ShieldQuestion, Square, Trash2, X } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { ChartFromSpec } from '../components/Charts'
import Markdown from '../components/Markdown'
import { DataTable, ErrorBox } from '../components/ui'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { useDatasets } from '../hooks/useDatasets'
import { useAccount } from '../hooks/useAccount'
import { api, streamDecision, streamMessage } from '../services/api'
import { ideas } from '../services/ideas'

const DATA_FILE = /\.(csv|tsv|jsonl?|ndjson|xlsx?|parquet)$/i
const words = (name) => { const t = name.replaceAll('_', ' '); return t[0].toUpperCase() + t.slice(1) }

function CallArgs({ call }) {
  const { sql, code, ...rest } = call.args || {}
  return (
    <>
      {(sql || code) && <pre className="max-h-72 overflow-auto rounded-lg bg-slate-900 p-3 font-mono text-xs text-slate-100">{sql || code}</pre>}
      {Object.keys(rest).length > 0 && <pre className="overflow-auto whitespace-pre-wrap text-xs text-slate-600">{JSON.stringify(rest, null, 2)}</pre>}
    </>
  )
}

function ToolStep({ call, result, active }) {
  const [open, setOpen] = useState(false)
  const r = result?.result
  return (
    <div className="rounded-xl border border-slate-200 bg-white">
      <button className="flex w-full items-center gap-2 px-3 py-2 text-left text-sm" onClick={() => setOpen(!open)} aria-expanded={open}>
        {!result ? (active ? <Loader2 size={14} className="animate-spin text-indigo-500" /> : <span className="h-3.5 w-3.5 rounded-full border border-slate-300" />)
          : result.ok ? <Check size={14} className="text-emerald-600" /> : <X size={14} className="text-red-500" />}
        <span className="font-medium text-slate-700">{words(call.name)}</span>
        <span className="min-w-0 flex-1 truncate font-mono text-xs text-slate-400">{Object.values(call.args || {}).map((v) => (typeof v === 'string' ? v : JSON.stringify(v))).join(' · ')}</span>
        {result?.ms > 0 && <span className="text-xs text-slate-400">{(result.ms / 1000).toFixed(1)}s</span>}
        <ChevronRight size={14} className={`text-slate-400 transition ${open ? 'rotate-90' : ''}`} />
      </button>
      {open && (
        <div className="space-y-2 border-t border-slate-100 p-3">
          <CallArgs call={call} />
          {r?.error ? <div className="whitespace-pre-wrap text-xs text-red-600">{r.error}</div>
            : r?.columns && r?.rows ? <DataTable columns={r.columns} rows={r.rows} />
              : r && <pre className="max-h-80 overflow-auto whitespace-pre-wrap rounded-lg bg-slate-50 p-3 text-xs text-slate-600">{r.output ?? JSON.stringify(r, null, 2)}</pre>}
        </div>
      )}
    </div>
  )
}

function Files({ result }) {
  const files = result?.result?.files?.filter((f) => typeof f === 'string') || (typeof result?.result?.file === 'string' ? [result.result.file] : [])
  if (!files.length) return null
  return (
    <div className="flex flex-wrap gap-3">
      {files.map((f) => /\.(png|jpe?g)$/i.test(f)
        ? <img key={f} src={api.fileUrl(f)} alt={f.split('/').pop()} className="max-h-96 rounded-xl border border-slate-200 bg-white" />
        : <a key={f} href={api.fileUrl(f)} className="btn-ghost"><FileDown size={15} />{f.split('/').pop()}</a>)}
    </div>
  )
}

function PinChart({ spec }) {
  const [state, setState] = useState(null)
  if (!spec.sql || spec.series) return null  // dashboard tiles show one series
  const pin = async () => {
    setState('busy')
    try {
      const target = (await api.dashboards())[0] || await api.newDashboard({ name: 'My dashboard' })
      await api.pinTile(target.id, { title: spec.title, kind: spec.type, sql: spec.sql })
      setState(target)
    } catch (e) { setState({ error: e.message }) }
  }
  return (
    <div className="mt-1 text-right text-xs text-slate-500">
      {state?.id ? <Link className="text-indigo-600" to={`/dashboards/${state.id}`}>Pinned to {state.name}</Link>
        : <button className="inline-flex items-center gap-1 hover:text-indigo-600" onClick={pin} disabled={state === 'busy'}><Pin size={12} />{state?.error ? `Not pinned: ${state.error}` : 'Pin to dashboard'}</button>}
    </div>
  )
}

function Approval({ event, onDecide, busy }) {
  return (
    <div className="rounded-xl border border-amber-300 bg-amber-50 p-4">
      <div className="mb-2 flex items-center gap-2 text-sm font-semibold text-amber-900"><ShieldQuestion size={16} />
        {event.name === 'run_python' ? 'Run this Python code on your computer?' : `Allow "${words(event.name)}"?`}</div>
      <CallArgs call={event} />
      {event.name === 'run_python' && <p className="mt-2 text-xs text-amber-900">The code runs with your own file and internet access. Read it before you allow it.</p>}
      <div className="mt-3 flex gap-2">
        <button className="btn-primary" disabled={busy} onClick={() => onDecide(event.id, true)}>Allow once</button>
        <button className="btn-ghost" disabled={busy} onClick={() => onDecide(event.id, false)}>Decline</button>
      </div>
    </div>
  )
}

function Transcript({ events, draft, busy, onDecide, onAsk }) {
  const results = new Map(events.filter((e) => e.type === 'tool_result').map((e) => [e.id, e]))
  const decided = new Set(events.filter((e) => e.type === 'decision' || e.type === 'tool_result').map((e) => e.id))
  const firstOpen = events.find((e) => e.type === 'tool_call' && !results.has(e.id))?.id
  return (
    <div className="space-y-4">
      {events.map((e, i) => {
        switch (e.type) {
          case 'user': return <div key={i} className="flex justify-end"><div className="max-w-2xl whitespace-pre-wrap rounded-2xl rounded-br-sm bg-slate-900 px-4 py-2.5 text-sm text-white">{e.text}</div></div>
          case 'note': return <div key={i} className="text-sm text-slate-500">{e.text}</div>
          case 'tool_call': return <ToolStep key={i} call={e} result={results.get(e.id)} active={busy && e.id === firstOpen} />
          case 'tool_result': return (e.charts?.length > 0 || e.ok) && (
            <div key={i} className="space-y-4 empty:hidden">
              {e.charts?.length > 0 && <div className="grid gap-4 xl:grid-cols-2">{e.charts.map((c, j) => <div key={j} className="min-w-0"><ChartFromSpec spec={c} /><PinChart spec={c} /></div>)}</div>}
              <Files result={e} />
              {e.result?.dashboard_id && <Link className="btn-primary" to={`/dashboards/${e.result.dashboard_id}`}><LayoutGrid size={15} />Open {e.result.name}</Link>}
            </div>)
          case 'approval': return !decided.has(e.id) && <Approval key={i} event={e} onDecide={onDecide} busy={busy} />
          case 'check': return <div key={i} className="text-xs text-slate-500">Checked the draft answer: {e.numbers.map((n) => n.toLocaleString()).join(', ')} did not come from your data, so the agent is correcting it.</div>
          case 'message': return (
            <div key={i} className="card p-5"><Markdown text={e.text} />
              {e.link && <Link to={e.link} className="btn-primary mt-3">{e.link === '/practice' ? 'Open Practice' : 'Open Datasets'}</Link>}
              {!busy && i === events.length - 1 && e.next?.length > 0 && <div className="mt-4 flex flex-wrap items-center gap-2 text-sm"><span className="text-slate-500">Ask next:</span>
                {e.next.map((s) => <button key={s} className="btn-ghost" onClick={() => onAsk(s)}>{s}</button>)}</div>}
              {e.unsupported?.length > 0 && <div className="mt-3 flex items-start gap-2 rounded-lg bg-amber-50 px-3 py-2 text-sm text-amber-900"><AlertTriangle size={15} className="mt-0.5 shrink-0" />
                Not found in any result, so do not rely on: {e.unsupported.map((n) => n.toLocaleString()).join(', ')}</div>}
            </div>)
          case 'error': return <ErrorBox key={i} error={e.text} />
          default: return null
        }
      })}
      {draft && <div className="card p-5 opacity-80"><Markdown text={draft} /></div>}
      {busy && !draft && <div className="flex items-center gap-2 text-sm text-slate-500"><Loader2 size={15} className="animate-spin text-indigo-500" />Working…</div>}
    </div>
  )
}

export default function Agent() {
  const { datasets, active, refresh } = useDatasets()
  const { me, prefs } = useAccount()
  const { state: handed } = useLocation()
  const go = useNavigate()
  const [config, setConfig] = useState(null)
  const [sessions, setSessions] = useState([])
  const [id, setId] = useState(null)
  const [events, setEvents] = useState([])
  const [draft, setDraft] = useState('')
  const [text, setText] = useState('')
  const [model, setModel] = useState(() => localStorage.getItem('qm.model') || '')
  const [auto, setAuto] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [docs, setDocs] = useState([])
  const abort = useRef(null)
  const bottom = useRef(null)
  const picker = useRef(null)

  const loadSessions = useCallback(() => api.sessions().then(setSessions).catch(() => {}), [])
  useEffect(() => {
    api.agentConfig().then((c) => {
      setConfig(c)
      setModel((m) => (c.models.some((x) => x.id === m) ? m : c.models[0].id))
    }).catch(setError)
    api.documents().then(setDocs).catch(() => {})
    loadSessions()
    return () => abort.current?.abort()
  }, [loadSessions])
  useEffect(() => { bottom.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }) }, [events.length, busy])

  const work = async (start) => {
    setBusy(true); setError(null); setDraft('')
    abort.current = new AbortController()
    try {
      await start((e) => {
        if (e.type === 'status') setId(e.session_id)
        else if (e.type === 'delta') setDraft((d) => d + e.text)
        else { setDraft(''); setEvents((x) => [...x, e]) }
      }, abort.current.signal)
    } catch (err) {
      if (err.name !== 'AbortError') setError(err)
    } finally {
      setBusy(false); setDraft('')
      loadSessions(); refresh()
    }
  }
  const send = (value) => {
    const message = (value ?? text).trim()
    if (!message || busy) return
    setText('')
    work((on, signal) => streamMessage({ text: message, session_id: id, model, auto_approve: auto, dataset_id: active?.id }, on, signal))
  }
  const decide = (callId, approve) => work((on, signal) => streamDecision(id, { call_id: callId, approve, auto_approve: auto }, on, signal))
  const open = async (sid) => { if (busy) return; setError(null); const s = await api.session(sid).catch(setError); if (s) { setId(sid); setEvents(s.events) } }
  // A question or chat handed over from the home page. Clearing the state first keeps a reload from asking again.
  const taken = useRef(null)
  useEffect(() => {
    if (!model || !handed || taken.current === handed) return
    taken.current = handed
    go('/agent', { replace: true, state: null })
    if (handed.ask) send(handed.ask); else if (handed.open) open(handed.open)
  }, [model, handed])
  const fresh = () => { if (!busy) { setId(null); setEvents([]); setError(null) } }
  const remove = async (sid) => { await api.deleteSession(sid).catch(setError); if (sid === id) fresh(); loadSessions() }
  const attach = async (files) => {
    setError(null)
    for (const f of files) {
      try { await (DATA_FILE.test(f.name) ? api.upload(f) : api.addDocument(f)) } catch (e) { setError(new Error(`${f.name}: ${e.message}`)) }
    }
    refresh(); api.documents().then(setDocs).catch(() => {})
  }
  const chosen = config?.models.find((m) => m.id === model)

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1fr)_230px]" onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); attach([...e.dataTransfer.files]) }}>
      <div className="min-w-0">
        <div className="mb-5 flex flex-wrap items-center gap-3">
          <h1 className="flex items-center gap-2 text-2xl font-bold tracking-tight text-slate-900"><Bot size={24} className="text-indigo-600" />Ask</h1>
          <select aria-label="Model" className="input ml-auto w-auto max-w-72" value={model} disabled={busy} onChange={(e) => { setModel(e.target.value); localStorage.setItem('qm.model', e.target.value) }}>
            {config?.models.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
          </select>
        </div>

        {events.length === 0 && !busy && (
          <div className="card p-6">
            <p className="text-slate-700">Give the agent a goal. It explores your data, joins files, cleans, trains models and makes charts, and shows every step.</p>
            {datasets.length === 0
              ? <p className="mt-3 text-sm text-slate-500">Start by attaching a CSV, Excel, Parquet, PDF or Word file below, or drop it on this page.</p>
              : <div className="mt-4 flex flex-wrap gap-2">{ideas(active, prefs).map((s) => <button key={s} className="btn-ghost text-left" onClick={() => send(s)}>{s}</button>)}</div>}
            {model === 'builtin' && config?.local_mode && <p className="mt-4 text-sm text-slate-500">Built-in rules answer common questions only. For open-ended work, install <span className="font-medium">Ollama</span> and run <code className="rounded bg-slate-100 px-1 font-mono text-xs">ollama pull qwen3.5:4b</code>. It is free and stays on your computer.</p>}
          </div>
        )}
        <Transcript events={events} draft={draft} busy={busy} onDecide={decide} onAsk={send} />
        <div className="mt-4"><ErrorBox error={error} /></div>

        <div className="sticky bottom-0 mt-6 bg-gradient-to-t from-slate-50 from-80% pb-4 pt-6">
          <div className="card flex items-end gap-2 p-2 focus-within:border-indigo-400 focus-within:ring-2 focus-within:ring-indigo-100">
            <input ref={picker} type="file" multiple hidden accept=".csv,.tsv,.json,.jsonl,.xlsx,.xls,.parquet,.pdf,.docx,.md,.txt,.html" onChange={(e) => { attach([...e.target.files]); e.target.value = '' }} />
            <button className="rounded-lg p-2 text-slate-500 hover:bg-slate-100" title="Attach files" aria-label="Attach files" onClick={() => picker.current.click()}><Paperclip size={18} /></button>
            <textarea aria-label="Message" rows={Math.min(6, text.split('\n').length)} className="max-h-48 flex-1 resize-none bg-transparent px-1 py-2 text-sm outline-none" placeholder="What should I find out or do?"
              value={text} onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send() } }} />
            {busy ? <button className="btn-ghost" onClick={() => abort.current?.abort()}><Square size={14} />Stop</button>
              : <button className="btn-primary" onClick={() => send()} disabled={!text.trim() || !model}><Send size={15} />Send</button>}
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 px-1 text-xs text-slate-500">
            {chosen && <span className="flex items-center gap-1"><Lock size={11} />{chosen.local ? (me.accounts ? 'Your data stays on this server, in your account' : 'Your data stays on this computer') : 'Query results are sent to this model’s provider'}</span>}
            {config?.local_mode && <label className="flex items-center gap-1.5"><input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} />Run code and deletions without asking</label>}
          </div>
          <div ref={bottom} />
        </div>
      </div>

      <aside className="space-y-6 xl:sticky xl:top-8 xl:h-fit">
        <div>
          <button className="btn-ghost w-full justify-center" onClick={fresh} disabled={busy}><Plus size={15} />New chat</button>
          <ul className="mt-3 max-h-80 space-y-0.5 overflow-auto">
            {sessions.map((s) => (
              <li key={s.id} className={`group flex items-center rounded-lg ${s.id === id ? 'bg-indigo-50' : 'hover:bg-slate-100'}`}>
                <button className="min-w-0 flex-1 truncate px-2.5 py-1.5 text-left text-sm text-slate-700" onClick={() => open(s.id)}>{s.title}</button>
                <button aria-label={`Delete chat ${s.title}`} className="p-1.5 text-slate-400 opacity-0 hover:text-red-600 focus:opacity-100 group-hover:opacity-100" onClick={() => remove(s.id)}><Trash2 size={13} /></button>
              </li>
            ))}
          </ul>
        </div>
        {docs.length > 0 && (
          <div>
            <div className="label mb-2">Documents</div>
            <ul className="space-y-1">{docs.map((d) => (
              <li key={d.id} className="group flex items-center gap-2 text-sm text-slate-600"><FileText size={13} className="shrink-0" /><span className="min-w-0 flex-1 truncate" title={d.name}>{d.name}</span>
                <button aria-label={`Remove ${d.name}`} className="text-slate-400 opacity-0 hover:text-red-600 focus:opacity-100 group-hover:opacity-100" onClick={() => api.deleteDocument(d.id).then(() => setDocs((x) => x.filter((y) => y.id !== d.id))).catch(setError)}><Trash2 size={13} /></button></li>
            ))}</ul>
          </div>
        )}
      </aside>
    </div>
  )
}
