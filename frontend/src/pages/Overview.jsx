import { ArrowRight, Bot, Brain, Database, FlaskConical, MessageSquareText, Search, ShieldCheck, Sparkles } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Stat } from '../components/ui'
import { useDatasets } from '../hooks/useDatasets'
import { api } from '../services/api'

const PILLARS = [
  { icon: Search, title: 'Schema-aware RAG', text: 'Columns, business metrics and past questions are embedded in Qdrant and retrieved with hybrid dense + BM25 search fused by RRF.' },
  { icon: Bot, title: 'Agentic workflow', text: 'A LangGraph of 8 agents plans the work, writes SQL, validates and repairs it, runs ML and reviews the answer.' },
  { icon: FlaskConical, title: 'Real machine learning', text: 'scikit-learn and statsmodels train, cross-validate and compare models. The LLM explains — it never invents numbers.' },
  { icon: ShieldCheck, title: 'Safe by design', text: 'SQLGlot AST validation, read-only DuckDB with file access disabled, timeouts, and a grounding check on every answer.' },
]

const FLOW = ['Planner', 'Data Analyst', 'RAG Retriever', 'SQL Agent', 'Validator ↺ Repair', 'ML Agent', 'Insight Agent', 'Reviewer']

export default function Overview() {
  const { datasets } = useDatasets()
  const [runs, setRuns] = useState([])
  const [health, setHealth] = useState(null)
  useEffect(() => { api.runs().then(setRuns).catch(() => {}); api.health().then(setHealth).catch(() => {}) }, [])
  return (
    <div className="space-y-8">
      <section className="relative overflow-hidden rounded-3xl bg-gradient-to-br from-indigo-700 via-indigo-600 to-cyan-600 p-8 text-white md:p-12">
        <div className="absolute -right-20 -top-20 h-72 w-72 rounded-full bg-white/10 blur-2xl" />
        <div className="relative max-w-3xl">
          <div className="mb-4 inline-flex items-center gap-2 rounded-full bg-white/15 px-3 py-1 text-xs font-medium"><Sparkles size={14} />ML + RAG + Agents</div>
          <h1 className="text-4xl font-extrabold tracking-tight md:text-5xl">Your autonomous AI data scientist</h1>
          <p className="mt-4 text-lg text-indigo-100">Upload a dataset, ask in plain English. QueryMind plans the analysis, retrieves the right schema, writes safe SQL, trains real models and explains the results — with the numbers to prove it.</p>
          <div className="mt-6 flex flex-wrap gap-3">
            <Link to={datasets.length ? '/analyst' : '/datasets'} className="btn bg-white text-indigo-700 hover:bg-indigo-50">
              {datasets.length ? 'Ask a question' : 'Load a dataset'}<ArrowRight size={16} />
            </Link>
            <Link to="/how-it-works" className="btn border border-white/30 text-white hover:bg-white/10">How it works</Link>
          </div>
        </div>
      </section>

      <section className="grid gap-3 sm:grid-cols-4">
        <Stat label="Datasets" value={datasets.length} icon={Database} />
        <Stat label="Agent runs" value={runs.length} icon={MessageSquareText} />
        <Stat label="LLM" value={health?.llm ?? '…'} hint={health?.llm_enabled ? 'reasoning enabled' : 'rule-based mode (no API key)'} icon={Brain} />
        <Stat label="Embeddings" value={health?.embedder?.split('/').pop() ?? '…'} hint={health?.vector_store} icon={Search} />
      </section>

      <section className="card p-6">
        <div className="mb-4 font-semibold text-slate-800">One question, eight agents</div>
        <div className="flex flex-wrap items-center gap-2">
          {FLOW.map((f, i) => (
            <div key={f} className="flex items-center gap-2">
              <div className="rounded-xl border border-indigo-100 bg-indigo-50 px-3 py-2 text-sm font-medium text-indigo-700">{i + 1}. {f}</div>
              {i < FLOW.length - 1 && <ArrowRight size={16} className="text-slate-300" />}
            </div>
          ))}
        </div>
      </section>

      <section className="grid gap-4 md:grid-cols-2">
        {PILLARS.map(({ icon: Icon, title, text }) => (
          <div key={title} className="card flex gap-4 p-5">
            <div className="h-fit rounded-xl bg-indigo-50 p-2.5 text-indigo-600"><Icon size={20} /></div>
            <div><div className="font-semibold text-slate-900">{title}</div><p className="mt-1 text-sm text-slate-600">{text}</p></div>
          </div>
        ))}
      </section>

      {runs.length > 0 && (
        <section className="card p-5">
          <div className="mb-3 flex items-center justify-between"><div className="font-semibold">Recent analyses</div><Link to="/activity" className="text-sm text-indigo-600">View all</Link></div>
          <ul className="divide-y divide-slate-100">
            {runs.slice(0, 5).map((r) => (
              <li key={r.id} className="flex items-center gap-3 py-2 text-sm">
                <span className={`h-2 w-2 rounded-full ${r.status === 'completed' ? 'bg-emerald-500' : 'bg-red-400'}`} />
                <span className="flex-1 truncate">{r.question}</span>
                <span className="text-xs text-slate-400">{r.tasks.join(' · ')}</span>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  )
}
