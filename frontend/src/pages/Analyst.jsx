import { MessageSquareText, Send, Sparkles } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import AgentTimeline from '../components/AgentTimeline'
import AnswerCard from '../components/AnswerCard'
import { Empty, ErrorBox, PageHeader } from '../components/ui'
import { useDatasets } from '../hooks/useDatasets'
import { streamAgent } from '../services/api'

function suggestions(ds) {
  if (!ds) return []
  if (/churn/i.test(ds.file_name)) return [
    'Predict whether customers will churn', 'What is the churn rate by contract?',
    'Average monthly charges by internet service', 'Segment customers into groups',
  ]
  return [
    'Which region has the highest revenue?', 'What are the top 5 product categories by sales?',
    'Which month has the highest sales?', 'Find unusual transactions and explain why they are suspicious',
    'Predict next 3 months revenue', 'Analyze this dataset and give me insights',
  ]
}

export default function Analyst() {
  const { active } = useDatasets()
  const [question, setQuestion] = useState('')
  const [turns, setTurns] = useState([])
  const [running, setRunning] = useState(false)
  const [conversationId, setConversationId] = useState(null)
  const bottom = useRef()
  useEffect(() => { setTurns([]); setConversationId(null) }, [active?.id])
  useEffect(() => { bottom.current?.scrollIntoView({ behavior: 'smooth' }) }, [turns])

  const ask = async (q) => {
    const text = (q ?? question).trim()
    if (!text || !active || running) return
    setQuestion(''); setRunning(true)
    const idx = turns.length
    setTurns((t) => [...t, { question: text, steps: [], result: null, error: null }])
    const update = (fn) => setTurns((t) => t.map((x, i) => (i === idx ? fn(x) : x)))
    try {
      await streamAgent({ dataset_id: active.id, question: text, conversation_id: conversationId }, (e) => {
        if (e.event === 'start') setConversationId(e.conversation_id)
        if (e.event === 'step') update((x) => ({ ...x, steps: [...x.steps, e] }))
        if (e.event === 'result') update((x) => ({ ...x, result: e }))
      })
    } catch (err) {
      update((x) => ({ ...x, error: err }))
    } finally {
      setRunning(false)
    }
  }

  if (!active) return <Empty title="Load a dataset first" action={<Link to="/datasets" className="btn-primary">Go to Datasets</Link>}>The AI Analyst answers questions about your active dataset.</Empty>

  return (
    <div>
      <PageHeader title="Quick answers" icon={MessageSquareText}
        subtitle={`Ask anything about ${active.file_name} — the agents plan, query, model and explain`} />
      {turns.length === 0 && (
        <div className="card mb-6 p-6">
          <div className="mb-3 flex items-center gap-2 font-semibold text-slate-800"><Sparkles size={18} className="text-indigo-500" />Try one of these</div>
          <div className="flex flex-wrap gap-2">
            {suggestions(active).map((s) => <button key={s} className="btn-ghost text-left" onClick={() => ask(s)}>{s}</button>)}
          </div>
        </div>
      )}
      <div className="space-y-8 pb-32">
        {turns.map((t, i) => (
          <div key={i} className="space-y-3">
            <div className="flex justify-end"><div className="max-w-2xl rounded-2xl rounded-br-sm bg-slate-900 px-4 py-2.5 text-sm text-white">{t.question}</div></div>
            <div className="grid gap-4 lg:grid-cols-[280px_1fr]">
              <div className="card h-fit p-4">
                <div className="label mb-3">Agent execution</div>
                <AgentTimeline steps={t.steps} running={running && i === turns.length - 1 && !t.result} />
              </div>
              <div>{t.error ? <ErrorBox error={t.error} /> : t.result ? <AnswerCard result={t.result} /> : null}</div>
            </div>
          </div>
        ))}
        <div ref={bottom} />
      </div>
      <div className="fixed inset-x-0 bottom-0 border-t border-slate-200 bg-white/90 p-4 backdrop-blur md:left-64">
        <div className="mx-auto flex max-w-5xl gap-2">
          <input className="input py-3" placeholder="Ask your data scientist… e.g. Which customer segment generates the most revenue?"
            value={question} onChange={(e) => setQuestion(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && ask()} disabled={running} />
          <button className="btn-primary px-5" onClick={() => ask()} disabled={running || !question.trim()}><Send size={16} />Ask</button>
        </div>
      </div>
    </div>
  )
}
