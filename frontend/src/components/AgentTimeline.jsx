import { CheckCircle2, CircleDashed, Loader2, RotateCcw, SkipForward, XCircle } from 'lucide-react'

const ICON = {
  completed: <CheckCircle2 size={16} className="text-emerald-500" />,
  retrying: <RotateCcw size={16} className="text-amber-500" />,
  failed: <XCircle size={16} className="text-red-500" />,
  skipped: <SkipForward size={16} className="text-slate-400" />,
}

export default function AgentTimeline({ steps, running }) {
  return (
    <ol className="relative space-y-2">
      {steps.map((s, i) => (
        <li key={i} className="flex items-start gap-3">
          <div className="mt-0.5">{ICON[s.status] || <CircleDashed size={16} />}</div>
          <div className="min-w-0 flex-1">
            <div className="flex items-baseline gap-2">
              <span className="text-sm font-semibold text-slate-800">{s.agent}</span>
              <span className="text-xs text-slate-400">{s.ms >= 1000 ? `${(s.ms / 1000).toFixed(1)}s` : `${Math.round(s.ms)}ms`}</span>
            </div>
            <div className="text-xs text-slate-600">{s.summary}</div>
          </div>
        </li>
      ))}
      {running && (
        <li className="flex items-center gap-3 text-sm text-indigo-600"><Loader2 size={16} className="animate-spin" />Agents working…</li>
      )}
    </ol>
  )
}
