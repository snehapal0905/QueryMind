import { ArrowRight, Database, FileDown, GraduationCap, LayoutGrid, Loader2, Paperclip } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { ErrorBox } from '../components/ui'
import { useAccount } from '../hooks/useAccount'
import { useDatasets } from '../hooks/useDatasets'
import { api } from '../services/api'
import { ideas } from '../services/ideas'

export default function Overview() {
  const { prefs } = useAccount()
  const { datasets, active, refresh, setActiveId } = useDatasets()
  const [text, setText] = useState('')
  const [sessions, setSessions] = useState([])
  const [samples, setSamples] = useState([])
  const [busy, setBusy] = useState(null)
  const [error, setError] = useState(null)
  const picker = useRef(null)
  const go = useNavigate()
  useEffect(() => { api.sessions().then(setSessions).catch(() => {}); api.samples().then(setSamples).catch(() => {}) }, [])
  const ask = (q) => { if (q.trim()) go('/agent', { state: { ask: q.trim() } }) }
  const load = async (name, start) => {
    setBusy(name); setError(null)
    try { const ds = await start(); await refresh(); setActiveId(ds.id) } catch (e) { setError(e) } finally { setBusy(null) }
  }
  const pick = (files) => files?.[0] && load(files[0].name, () => api.upload(files[0]))
  const student = prefs?.role === 'student'
  return (
    <div className="mx-auto max-w-4xl space-y-10 py-4 md:py-10" onDragOver={(e) => e.preventDefault()} onDrop={(e) => { e.preventDefault(); pick(e.dataTransfer.files) }}>
      <section>
        <h1 className="text-3xl font-bold tracking-tight text-slate-900 md:text-4xl">{prefs?.name ? `Hi ${prefs.name.split(' ')[0]}, what do you need?` : 'What do you need?'}</h1>
        <p className="mt-2 text-slate-600">{active ? <>Say it in English or Hinglish. I will use <span className="font-medium text-slate-900">{active.file_name}</span>.</> : 'Start with a file: CSV, Excel, JSON or Parquet.'}</p>
        <input ref={picker} type="file" hidden accept=".csv,.tsv,.json,.jsonl,.xlsx,.xls,.parquet" onChange={(e) => { pick(e.target.files); e.target.value = '' }} />
        {active ? (
          <>
            <form className="card mt-6 flex items-end gap-2 p-2 focus-within:border-indigo-400 focus-within:ring-2 focus-within:ring-indigo-100" onSubmit={(e) => { e.preventDefault(); ask(text) }}>
              <button type="button" className="rounded-lg p-2.5 text-slate-500 hover:bg-slate-100" aria-label="Add a file" title="Add a file" onClick={() => picker.current.click()}><Paperclip size={19} /></button>
              <textarea aria-label="What do you need?" rows={2} className="min-w-0 flex-1 resize-none bg-transparent px-1 py-2 outline-none" placeholder={ideas(active, prefs)[0]} value={text} onChange={(e) => setText(e.target.value)}
                onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); ask(text) } }} />
              <button className="btn-primary" disabled={!text.trim()}>Go<ArrowRight size={16} /></button>
            </form>
            <ul className="mt-4 grid grid-cols-1 gap-x-6 sm:grid-cols-2">{ideas(active, prefs).map((s) => (
              <li key={s}><button className="flex w-full items-center justify-between gap-3 border-b border-slate-200 py-2.5 text-left text-sm text-slate-700 hover:text-indigo-700" onClick={() => ask(s)}>{s}<ArrowRight size={14} className="shrink-0 text-slate-400" /></button></li>))}</ul>
          </>) : (
          <div className="mt-6">
            <button className="btn-primary" onClick={() => picker.current.click()} disabled={!!busy}><Paperclip size={16} />Choose a file</button>
            <p className="mt-6 text-sm text-slate-600">No file at hand? Try one of these:</p>
            <div className="mt-2 flex flex-wrap gap-2">{samples.map((s) => <button key={s} className="btn-ghost" disabled={!!busy} onClick={() => load(s, () => api.loadSample(s))}><Database size={15} />{s}</button>)}</div>
          </div>)}
        {busy && <p role="status" className="mt-4 flex items-center gap-2 text-sm text-slate-600"><Loader2 size={15} className="animate-spin" />Reading {busy}…</p>}
        <div className="mt-4"><ErrorBox error={error} /></div>
      </section>

      {active && (
        <section className="grid grid-cols-1 gap-x-8 gap-y-5 border-t border-slate-200 pt-8 sm:grid-cols-3">
          {[[LayoutGrid, 'Dashboard', 'Charts chosen for your data, with filters', () => ask('Make a dashboard')],
            [FileDown, student ? 'Project pack' : 'Report', student ? 'Notebook, Word report, slides and viva questions' : 'One file you can send to anyone', () => ask(student ? 'Make a project' : 'Make a full report')],
            [GraduationCap, 'Practice', 'SQL and statistics exercises on this data', () => go('/practice')],
          ].map(([Icon, title, note, run]) => (
            <button key={title} className="group flex gap-3 text-left" onClick={run}><Icon size={20} className="mt-0.5 shrink-0 text-indigo-600" />
              <span><span className="font-semibold text-slate-900 group-hover:text-indigo-700">{title}</span><span className="mt-0.5 block text-sm text-slate-600">{note}</span></span></button>))}
        </section>)}

      {(sessions.length > 0 || datasets.length > 1) && (
        <section className="grid grid-cols-1 gap-8 border-t border-slate-200 pt-8 sm:grid-cols-2">
          {sessions.length > 0 && <div><h2 className="mb-2 font-semibold text-slate-900">Recent chats</h2><ul>{sessions.slice(0, 5).map((s) => <li key={s.id}><button className="w-full truncate py-1.5 text-left text-sm text-slate-700 hover:text-indigo-700" onClick={() => go('/agent', { state: { open: s.id } })}>{s.title}</button></li>)}</ul></div>}
          <div><h2 className="mb-2 font-semibold text-slate-900">Your data</h2><ul>{datasets.slice(0, 5).map((d) => <li key={d.id}><button aria-pressed={d.id === active?.id} className={`w-full truncate py-1.5 text-left text-sm hover:text-indigo-700 ${d.id === active?.id ? 'font-semibold text-indigo-700' : 'text-slate-700'}`} onClick={() => setActiveId(d.id)}>{d.file_name} <span className="font-normal text-slate-500">{d.rows.toLocaleString()} rows</span></button></li>)}</ul>
            <Link to="/datasets" className="mt-1 inline-block text-sm text-indigo-600 hover:underline">All data</Link></div>
        </section>)}
    </div>
  )
}
