import { ArrowRight, Check, CircleDot, Eye, GraduationCap, Lightbulb, Play, X } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import { DataTable, Empty, ErrorBox, PageHeader, Spinner } from '../components/ui'
import { useDatasets } from '../hooks/useDatasets'
import { api } from '../services/api'

function Skills({ progress, current, onPick }) {
  return (
    <nav aria-label="Skills" className="card h-fit p-3">
      <ul className="grid grid-cols-1 gap-0.5 sm:grid-cols-2 lg:grid-cols-1">
        {Object.entries(progress).map(([id, p]) => (
          <li key={id}><button onClick={() => onPick(id)} aria-current={id === current} className={`flex w-full items-center gap-3 rounded-lg px-3 py-2 text-left text-sm ${id === current ? 'bg-indigo-50 text-indigo-800' : 'text-slate-700 hover:bg-slate-50'}`}>
            <span className="min-w-0 flex-1">{p.name}</span>
            <span className="flex gap-1" role="img" aria-label={p.done ? 'finished' : `level ${p.level} of 3`}>{[1, 2, 3].map((n) => <span key={n} className={`h-2 w-4 rounded-full ${p.done || n < p.level ? 'bg-indigo-600' : n === p.level && p.streak ? 'bg-indigo-300' : 'bg-slate-200'}`} />)}</span>
          </button></li>))}
      </ul>
      <p className="px-3 pb-1 pt-3 text-xs text-slate-500">Two right answers in a row, with at most one hint, finish a level.</p>
    </nav>
  )
}

export default function Practice() {
  const { active, loading } = useDatasets()
  const [data, setData] = useState(null)
  const [progress, setProgress] = useState(null)
  const [answer, setAnswer] = useState('')
  const [hints, setHints] = useState([])
  const [result, setResult] = useState(null)
  const [shown, setShown] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [picked, setPicked] = useState(null)
  const next = useCallback(async (skill) => {
    if (!active) return
    setBusy(true); setError(null)
    try {
      const d = await api.practiceNext(active.id, skill)
      setData(d); setProgress(d.progress); setHints([]); setResult(null); setShown(null)
      setAnswer(d.exercise.kind === 'sql' ? `SELECT \nFROM ${d.table}` : '')
    } catch (e) { setError(e) } finally { setBusy(false) }
  }, [active?.id])
  useEffect(() => { setData(null); setPicked(null); next() }, [next])
  if (!active) return loading ? <Spinner label="Loading…" /> : <Empty title="Practise on your own data">Load a dataset first. The exercises are made from its columns.</Empty>
  const e = data?.exercise
  const check = async (value = answer) => {
    setBusy(true); setError(null)
    try { const r = await api.practiceCheck(active.id, e.id, value, hints.length); setResult(r); setProgress(r.progress) } catch (x) { setError(x) } finally { setBusy(false) }
  }
  const hint = async () => { try { const h = await api.practiceHint(active.id, e.id, hints.length + 1); setHints([...hints, h.hint]) } catch (x) { setError(x) } }
  const reveal = async () => { try { setShown(await api.practiceSolution(active.id, e.id)) } catch (x) { setError(x) } }
  return (
    <div>
      <PageHeader title="Practice" subtitle={`Exercises made from ${active.file_name}, checked by running them`} icon={GraduationCap} />
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[1fr_280px]">
        <div className="min-w-0 space-y-4">
          <ErrorBox error={error} />
          {!e ? !error && <Spinner label="Preparing an exercise…" /> : (
            <article className="card p-6">
              <div className="text-sm font-medium text-indigo-700">{e.skill_name} · level {e.level}</div>
              <p className="mt-1 text-sm text-slate-500">{e.lesson}</p>
              <h2 className="mt-4 text-lg font-semibold leading-snug text-slate-900">{e.prompt}</h2>
              {e.kind === 'sql' ? (
                <>
                  <details className="mt-3 text-sm"><summary className="cursor-pointer text-slate-500">Columns of {data.table}</summary>
                    <ul className="mt-2 flex flex-wrap gap-1.5">{data.columns.map((c) => <li key={c.name} className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-xs text-slate-700">{c.name} <span className="text-slate-500">{c.type}</span></li>)}</ul></details>
                  <textarea aria-label="Your SQL" spellCheck={false} className="input mt-4 h-36 font-mono text-sm" value={answer} onChange={(x) => setAnswer(x.target.value)} onKeyDown={(x) => { if (x.key === 'Enter' && (x.ctrlKey || x.metaKey)) check() }} />
                </>) : (
                <div className="mt-4 space-y-2" role="radiogroup" aria-label="Answers">{e.options.map((o) => {
                  const picked = answer === o
                  return <button key={o} role="radio" aria-checked={picked} disabled={busy || result?.correct || !!shown} onClick={() => { setAnswer(o); check(o) }} className={`flex w-full items-center gap-3 rounded-xl border px-4 py-3 text-left text-sm ${picked ? 'border-indigo-500 bg-indigo-50' : 'border-slate-200 hover:border-slate-300'}`}><CircleDot size={16} className={picked ? 'text-indigo-600' : 'text-slate-300'} />{o}</button>
                })}</div>)}
              {hints.length > 0 && <ol className="mt-4 space-y-1.5 text-sm text-slate-700">{hints.map((h, i) => <li key={i} className="flex gap-2"><Lightbulb size={15} className="mt-0.5 shrink-0 text-amber-600" />{h}</li>)}</ol>}
              <div className="mt-4 flex flex-wrap gap-2">
                {e.kind === 'sql' && !result?.correct && <button className="btn-primary" onClick={() => check()} disabled={busy}><Play size={15} />Check <span className="text-xs opacity-70">Ctrl+Enter</span></button>}
                {(result?.correct || shown) && <button className="btn-primary" onClick={() => next(picked)} disabled={busy}>Next exercise<ArrowRight size={15} /></button>}
                {!result?.correct && !shown && hints.length < e.hints && <button className="btn-ghost" onClick={hint}><Lightbulb size={15} />Hint</button>}
                {!result?.correct && !shown && <button className="btn-ghost" onClick={reveal}><Eye size={15} />Show solution</button>}
              </div>
              <div aria-live="polite">
                {result && <div className={`mt-4 flex gap-2 rounded-xl p-3 text-sm ${result.correct ? 'bg-emerald-50 text-emerald-900' : 'bg-amber-50 text-amber-900'}`}>{result.correct ? <Check size={17} className="mt-0.5 shrink-0" /> : <X size={17} className="mt-0.5 shrink-0" />}<span>{result.feedback}</span></div>}
                {shown && <div className="mt-4 space-y-2 rounded-xl bg-slate-50 p-4 text-sm text-slate-700"><pre className="whitespace-pre-wrap font-mono text-xs">{shown.solution}</pre><p>{shown.why}</p></div>}
              </div>
              {result?.columns && <div className="mt-4"><div className="mb-1 text-xs text-slate-500">Your result{result.rows.length === 20 ? ' (first 20 rows)' : ''}</div><DataTable columns={result.columns} rows={result.rows} /></div>}
            </article>)}
        </div>
        {progress && <Skills progress={progress} current={e?.skill} onPick={(s) => { setPicked(s); next(s) }} />}
      </div>
    </div>
  )
}
