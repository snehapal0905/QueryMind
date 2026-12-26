import { AlertTriangle, Loader2 } from 'lucide-react'

export const TYPE_STYLES = {
  numeric: 'bg-blue-50 text-blue-700', categorical: 'bg-amber-50 text-amber-700',
  datetime: 'bg-emerald-50 text-emerald-700', boolean: 'bg-pink-50 text-pink-700',
  identifier: 'bg-slate-100 text-slate-600', text: 'bg-violet-50 text-violet-700',
}

export function TypeBadge({ type }) {
  return <span className={`badge ${TYPE_STYLES[type] || 'bg-slate-100 text-slate-600'}`}>{type}</span>
}

export function PageHeader({ title, subtitle, icon: Icon, actions }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div className="flex items-center gap-3">
        {Icon && <div className="rounded-xl bg-indigo-50 p-2.5 text-indigo-600"><Icon size={22} /></div>}
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">{title}</h1>
          {subtitle && <p className="text-sm text-slate-500">{subtitle}</p>}
        </div>
      </div>
      {actions}
    </div>
  )
}

export function Stat({ label, value, hint, icon: Icon }) {
  return (
    <div className="card p-4">
      <div className="flex items-center justify-between">
        <span className="label">{label}</span>
        {Icon && <Icon size={16} className="text-slate-400" />}
      </div>
      <div className="mt-2 text-2xl font-bold text-slate-900">{value}</div>
      {hint && <div className="mt-1 text-xs text-slate-500">{hint}</div>}
    </div>
  )
}

export function Spinner({ label }) {
  return <div className="flex items-center gap-2 text-sm text-slate-500"><Loader2 size={16} className="animate-spin" />{label}</div>
}

export function ErrorBox({ error }) {
  if (!error) return null
  return (
    <div className="flex items-start gap-2 rounded-xl border border-red-200 bg-red-50 p-3 text-sm text-red-700">
      <AlertTriangle size={16} className="mt-0.5 shrink-0" />{String(error.message || error)}
    </div>
  )
}

export function Empty({ title, children, action }) {
  return (
    <div className="card flex flex-col items-center gap-2 p-10 text-center">
      <div className="text-lg font-semibold text-slate-800">{title}</div>
      <div className="max-w-md text-sm text-slate-500">{children}</div>
      {action && <div className="mt-2">{action}</div>}
    </div>
  )
}

export function DataTable({ columns, rows, max = 50 }) {
  return (
    <div className="overflow-auto rounded-xl border border-slate-200">
      <table className="min-w-full text-sm">
        <thead className="bg-slate-50 text-left text-xs uppercase tracking-wide text-slate-500">
          <tr>{columns.map((c) => <th key={c} className="whitespace-nowrap px-3 py-2 font-semibold">{c}</th>)}</tr>
        </thead>
        <tbody className="divide-y divide-slate-100">
          {rows.slice(0, max).map((r, i) => (
            <tr key={i} className="hover:bg-slate-50">
              {r.map((v, j) => (
                <td key={j} className="whitespace-nowrap px-3 py-1.5 font-mono text-xs text-slate-700">
                  {v === null ? <span className="text-slate-300">null</span>
                    : typeof v === 'number' ? v.toLocaleString(undefined, { maximumFractionDigits: 4 }) : String(v).slice(0, 40)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function Tabs({ tabs, value, onChange }) {
  return (
    <div className="mb-4 inline-flex max-w-full flex-wrap rounded-xl border border-slate-200 bg-white p-1">
      {tabs.map((t) => (
        <button key={t.id} onClick={() => onChange(t.id)}
          className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition ${value === t.id ? 'bg-indigo-600 text-white' : 'text-slate-600 hover:bg-slate-50'}`}>
          {t.icon && <t.icon size={15} />}{t.label}
        </button>
      ))}
    </div>
  )
}
