import { Activity as ActivityIcon, Download } from 'lucide-react'
import { useEffect, useState } from 'react'
import AgentTimeline from '../components/AgentTimeline'
import AnswerCard from '../components/AnswerCard'
import { Empty, PageHeader, Spinner, Stat } from '../components/ui'
import { api } from '../services/api'

const STATUS = { completed: 'bg-emerald-50 text-emerald-700', failed: 'bg-red-50 text-red-700', running: 'bg-amber-50 text-amber-700' }

export default function Activity() {
  const [runs, setRuns] = useState(null)
  const [selected, setSelected] = useState(null)
  const [detail, setDetail] = useState(null)
  useEffect(() => { api.runs().then((r) => { setRuns(r); if (r[0]) setSelected(r[0].id) }) }, [])
  useEffect(() => { setDetail(null); if (selected) api.run(selected).then((d) => setDetail({ ...d, run_id: d.id })) }, [selected])

  if (!runs) return <Spinner label="Loading runs…" />
  if (!runs.length) return <Empty title="No agent runs yet">Ask a question in the AI Analyst and every agent step will be recorded here.</Empty>
  const done = runs.filter((r) => r.status === 'completed')
  const avg = runs.reduce((a, r) => a + r.duration_ms, 0) / runs.length
  return (
    <div>
      <PageHeader title="Agent Activity" icon={ActivityIcon} subtitle="Observability: every run, every agent step, every query — with downloadable reports" />
      <div className="mb-6 grid gap-3 sm:grid-cols-4">
        <Stat label="Runs" value={runs.length} />
        <Stat label="Completion rate" value={`${Math.round((done.length / runs.length) * 100)}%`} />
        <Stat label="Avg duration" value={`${(avg / 1000).toFixed(1)}s`} />
        <Stat label="Avg steps / run" value={(runs.reduce((a, r) => a + r.steps, 0) / runs.length).toFixed(1)} />
      </div>
      <div className="grid gap-6 lg:grid-cols-[360px_1fr]">
        <div className="card max-h-[75vh] divide-y divide-slate-100 overflow-auto">
          {runs.map((r) => (
            <button key={r.id} onClick={() => setSelected(r.id)} className={`block w-full p-3 text-left hover:bg-slate-50 ${selected === r.id ? 'bg-indigo-50' : ''}`}>
              <div className="flex items-center gap-2 text-xs"><span className="font-mono text-slate-400">#{r.id}</span><span className={`badge ${STATUS[r.status]}`}>{r.status}</span><span className="ml-auto text-slate-400">{(r.duration_ms / 1000).toFixed(1)}s</span></div>
              <div className="mt-1 line-clamp-2 text-sm text-slate-800">{r.question}</div>
              <div className="mt-1 flex flex-wrap gap-1">{r.tasks.map((t) => <span key={t} className="badge bg-slate-100 text-slate-600">{t}</span>)}</div>
            </button>
          ))}
        </div>
        <div>
          {!detail ? <Spinner label="Loading run…" /> : (
            <div className="space-y-4">
              <div className="card p-4">
                <div className="mb-3 flex items-center justify-between"><div className="label">Execution trace</div>
                  <div className="flex gap-2">{['pdf', 'md', 'csv'].map((ext) => <a key={ext} className="btn-ghost py-1 text-xs" href={api.reportUrl(detail.id, ext)}><Download size={13} />{ext.toUpperCase()}</a>)}</div></div>
                <AgentTimeline steps={detail.trace || []} />
              </div>
              <AnswerCard result={detail} />
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
