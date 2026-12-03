import { BookOpen, ExternalLink } from 'lucide-react'
import { PageHeader } from '../components/ui'

function Box({ title, sub, tone = 'indigo' }) {
  const tones = {
    indigo: 'border-indigo-200 bg-indigo-50 text-indigo-800', cyan: 'border-cyan-200 bg-cyan-50 text-cyan-800',
    emerald: 'border-emerald-200 bg-emerald-50 text-emerald-800', amber: 'border-amber-200 bg-amber-50 text-amber-800',
    slate: 'border-slate-200 bg-white text-slate-800',
  }
  return (
    <div className={`rounded-xl border px-3 py-2 text-center ${tones[tone]}`}>
      <div className="text-sm font-semibold">{title}</div>
      {sub && <div className="text-[11px] opacity-80">{sub}</div>}
    </div>
  )
}
const Down = () => <div className="mx-auto h-5 w-px bg-slate-300" />

function Architecture() {
  return (
    <div className="card p-6">
      <div className="mx-auto max-w-3xl">
        <Box title="React dashboard" sub="Vite · Tailwind · Recharts" tone="slate" /><Down />
        <Box title="FastAPI backend" sub="REST + NDJSON streaming" tone="slate" /><Down />
        <Box title="LangGraph workflow" sub="stateful agents, conditional edges, bounded retries" /><Down />
        <div className="grid grid-cols-3 gap-3">
          <Box title="Planner" sub="LLM or rule-based" />
          <Box title="RAG Retriever" sub="Qdrant + BM25 → RRF" tone="cyan" />
          <Box title="Data / SQL agents" sub="SQLGlot → DuckDB" tone="cyan" />
        </div><Down />
        <Box title="ML Agent" sub="regression · classification · anomalies · clustering · forecasting" tone="emerald" /><Down />
        <div className="grid grid-cols-2 gap-3">
          <Box title="Insight Agent" sub="findings + evidence + charts" tone="amber" />
          <Box title="Reviewer" sub="every number must exist in the results" tone="amber" />
        </div><Down />
        <Box title="Answer · charts · PDF report" tone="slate" />
      </div>
    </div>
  )
}

const SECTIONS = [
  {
    title: '1. Upload & profile', body: 'Files are validated (type, size), read with pandas, profiled (semantic types, missing values, ranges, correlations) and saved as Parquet. Each query opens a fresh in-memory DuckDB connection containing only that table, then disables external file/network access.',
  },
  {
    title: '2. Build the knowledge base (RAG)', body: 'The profile becomes small chunks: one for the table, one per column, one per business metric (e.g. revenue = SUM(quantity * unit_price * (1 - discount)), inferred from column names like a semantic layer) and — later — every successful question → SQL pair. Chunks are embedded with all-MiniLM-L6-v2 and stored in Qdrant.',
  },
  {
    title: '3. Retrieve with hybrid search', body: 'Dense vector search understands meaning ("money made" ≈ revenue); BM25 matches exact names ("unit_price"). Reciprocal Rank Fusion merges both lists: score = Σ 1/(60 + rank). The top chunks ground the SQL prompt.',
  },
  {
    title: '4. Generate, validate, repair SQL', body: 'The SQL agent writes a query (LLM when a key is configured, otherwise a deterministic parser). SQLGlot parses it into an AST and enforces: one read-only statement, allow-listed table and columns, no file/system functions. Errors go back to the repair node — at most 2 retries, then an explicit failure.',
  },
  {
    title: '5. Run real ML when needed', body: 'The planner chooses tasks. Prediction cross-validates baseline, linear, random-forest and XGBoost models and picks the best by 5-fold CV; anomalies use Isolation Forest + LOF; clustering picks k by silhouette; forecasting back-tests naive, seasonal-naive, Holt-Winters and SARIMA on a time-based holdout.',
  },
  {
    title: '6. Explain — and prove it', body: 'The Insight agent turns results into findings, each with its evidence. An optional LLM summary is checked by the Reviewer: any number that is not in the SQL rows or model metrics causes the summary to be replaced by the deterministic one.',
  },
]

const REFS = [
  ['Vanna AI', 'https://github.com/vanna-ai/vanna', 'MIT · archived', 'retrieval of schema + past question/SQL pairs'],
  ['Wren AI', 'https://github.com/Canner/WrenAI', 'mixed (check per component)', 'semantic layer of business metrics'],
  ['LangGraph', 'https://github.com/langchain-ai/langgraph', 'MIT', 'stateful agent graph (used as a dependency)'],
  ['PandasAI', 'https://github.com/sinaptik-ai/pandas-ai', 'MIT + separate ee/ license', 'conversational data analysis'],
  ['DB-GPT', 'https://github.com/eosphoros-ai/DB-GPT', 'MIT', 'data agents product shape'],
]

export default function HowItWorks() {
  return (
    <div className="space-y-6">
      <PageHeader title="How QueryMind works" icon={BookOpen} subtitle="The LLM plans and explains; SQL, Python and scikit-learn compute. That separation is what makes the answers trustworthy." />
      <Architecture />
      <div className="grid gap-4 md:grid-cols-2">
        {SECTIONS.map((s) => (
          <div key={s.title} className="card p-5"><div className="font-semibold text-slate-900">{s.title}</div><p className="mt-2 text-sm leading-relaxed text-slate-600">{s.body}</p></div>
        ))}
      </div>
      <div className="card p-5">
        <div className="mb-3 font-semibold">Reference projects (ideas studied, no code copied)</div>
        <table className="min-w-full text-sm">
          <thead className="text-left text-xs uppercase text-slate-500"><tr><th className="py-1">Project</th><th>License</th><th>What we learned</th></tr></thead>
          <tbody className="divide-y divide-slate-100">
            {REFS.map(([name, url, lic, idea]) => (
              <tr key={name}><td className="py-2"><a href={url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 font-medium text-indigo-600">{name}<ExternalLink size={12} /></a></td>
                <td className="text-xs text-slate-500">{lic}</td><td className="text-slate-600">{idea}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
