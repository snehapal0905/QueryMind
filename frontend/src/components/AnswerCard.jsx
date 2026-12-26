import { ChevronDown, Download, FileText, Lightbulb, ShieldCheck, ShieldAlert, TriangleAlert } from 'lucide-react'
import { useState } from 'react'
import { api } from '../services/api'
import { ChartFromSpec } from './Charts'
import { DataTable } from './ui'

function Collapse({ title, children, defaultOpen = false }) {
  const [open, setOpen] = useState(defaultOpen)
  return (
    <div className="rounded-xl border border-slate-200">
      <button className="flex w-full items-center justify-between px-3 py-2 text-left text-sm font-medium text-slate-700" onClick={() => setOpen(!open)}>
        {title}<ChevronDown size={16} className={`transition ${open ? 'rotate-180' : ''}`} />
      </button>
      {open && <div className="border-t border-slate-100 p-3">{children}</div>}
    </div>
  )
}

export default function AnswerCard({ result }) {
  const ins = result.insights || {}
  const final = result.sql?.final
  const attempts = result.sql?.attempts || []
  const grounded = result.review?.grounded
  return (
    <div className="space-y-4">
      <div className="rounded-2xl bg-gradient-to-br from-indigo-600 to-indigo-500 p-5 text-white">
        <div className="mb-1 flex items-center gap-2 text-xs uppercase tracking-wide text-indigo-100">
          <Lightbulb size={14} />Answer · written by {ins.writer}
        </div>
        <p className="text-[15px] leading-relaxed">{ins.summary}</p>
        {ins.notes?.map((n) => (
          <p key={n} className="mt-2 flex items-start gap-2 rounded-lg bg-white/15 px-3 py-2 text-sm">
            <TriangleAlert size={15} className="mt-0.5 shrink-0" />{n}
          </p>
        ))}
        <div className="mt-3 flex flex-wrap items-center gap-2 text-xs">
          <span className="badge bg-white/15 text-white">
            {grounded ? <ShieldCheck size={13} className="mr-1" /> : <ShieldAlert size={13} className="mr-1" />}
            {grounded ? 'Every number verified against results' : 'Grounding check failed — template used'}
          </span>
          {result.run_id && ['pdf', 'md', 'csv'].map((ext) => (
            <a key={ext} href={api.reportUrl(result.run_id, ext)} className="badge bg-white text-indigo-700 hover:bg-indigo-50">
              <Download size={12} className="mr-1" />{ext.toUpperCase()}
            </a>
          ))}
        </div>
      </div>

      {ins.findings?.length > 0 && (
        <div className="grid gap-3 md:grid-cols-2">
          {ins.findings.map((f, i) => (
            <div key={i} className="card p-3">
              <div className="text-sm text-slate-800">{f.finding}</div>
              <div className="mt-1 text-xs text-slate-500"><span className="badge mr-1 bg-slate-100 uppercase">{f.source}</span>{f.evidence}</div>
            </div>
          ))}
        </div>
      )}

      {result.ml_results?.anomaly_detection?.anomalies?.length > 0 && (
        <div className="card p-4">
          <div className="mb-2 text-sm font-semibold">Most suspicious rows — and why</div>
          <DataTable columns={['row', 'anomaly score', 'Isolation Forest + LOF agree', 'why it is unusual']}
            rows={result.ml_results.anomaly_detection.anomalies.slice(0, 8).map((a) => [a.row, a.score, a.confirmed_by_lof ? 'yes' : '—', a.reasons.join('; ') || 'unusual combination of values'])} />
        </div>
      )}

      {result.charts?.length > 0 && (
        <div className="grid gap-4 lg:grid-cols-2">{result.charts.map((c, i) => <ChartFromSpec key={i} spec={c} />)}</div>
      )}

      {(ins.recommendations?.length > 0 || ins.limitations?.length > 0) && (
        <div className="grid gap-3 md:grid-cols-2">
          {ins.recommendations?.length > 0 && (
            <div className="card p-4"><div className="mb-2 flex items-center gap-2 text-sm font-semibold text-emerald-700"><Lightbulb size={15} />Recommendations</div>
              <ul className="list-disc space-y-1 pl-5 text-sm text-slate-700">{ins.recommendations.map((r) => <li key={r}>{r}</li>)}</ul></div>
          )}
          {ins.limitations?.length > 0 && (
            <div className="card p-4"><div className="mb-2 flex items-center gap-2 text-sm font-semibold text-amber-700"><TriangleAlert size={15} />Limitations</div>
              <ul className="list-disc space-y-1 pl-5 text-sm text-slate-700">{ins.limitations.map((r) => <li key={r}>{r}</li>)}</ul></div>
          )}
        </div>
      )}

      <div className="space-y-2">
        {attempts.length > 0 && (
          <Collapse title={`Generated SQL (${attempts.length} attempt${attempts.length > 1 ? 's' : ''})`} defaultOpen>
            {attempts.map((a, i) => (
              <div key={i} className="mb-3">
                <div className="mb-1 flex items-center gap-2 text-xs">
                  <span className={`badge ${a.ok ? 'bg-emerald-50 text-emerald-700' : 'bg-red-50 text-red-700'}`}>{a.ok ? 'valid' : 'rejected'}</span>
                  <span className="text-slate-500">by {a.generator} · {a.explanation}</span>
                </div>
                <pre className="overflow-auto rounded-lg bg-slate-900 p-3 font-mono text-xs text-slate-100">{a.sql}</pre>
                {a.errors?.length > 0 && <div className="mt-1 text-xs text-red-600">{a.errors.join(' · ')}</div>}
              </div>
            ))}
            {final?.result && <DataTable columns={final.result.columns} rows={final.result.rows} />}
          </Collapse>
        )}
        {result.rag_context?.hits?.length > 0 && (
          <Collapse title="Retrieved context (schema-aware RAG)">
            <ol className="space-y-1 text-xs text-slate-600">
              {result.rag_context.hits.map((h, i) => <li key={i}><span className="badge mr-1 bg-slate-100">{h.content_type}</span>{h.text}</li>)}
            </ol>
          </Collapse>
        )}
        <Collapse title="Plan"><pre className="text-xs text-slate-600">{JSON.stringify(result.plan, null, 2)}</pre></Collapse>
      </div>
      {result.run_id && <div className="flex items-center gap-1 text-xs text-slate-400"><FileText size={12} />Run #{result.run_id} · {(result.duration_ms / 1000).toFixed(1)}s · LLM: {result.llm}</div>}
    </div>
  )
}
