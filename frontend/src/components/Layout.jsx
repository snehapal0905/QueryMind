import { Activity, BookOpen, Brain, Database, FlaskConical, LayoutDashboard, MessageSquareText } from 'lucide-react'
import { useEffect, useState } from 'react'
import { NavLink, Outlet } from 'react-router-dom'
import { useDatasets } from '../hooks/useDatasets'
import { api } from '../services/api'

const NAV = [
  { to: '/', label: 'Overview', icon: LayoutDashboard },
  { to: '/datasets', label: 'Datasets', icon: Database },
  { to: '/analyst', label: 'AI Analyst', icon: MessageSquareText },
  { to: '/ml', label: 'ML Lab', icon: FlaskConical },
  { to: '/activity', label: 'Agent Activity', icon: Activity },
  { to: '/how-it-works', label: 'How it works', icon: BookOpen },
]

function DatasetPicker() {
  const { datasets, activeId, setActiveId } = useDatasets()
  if (!datasets.length) return <div className="text-xs text-slate-400">No dataset loaded</div>
  return (
    <select className="input py-1.5 text-xs" value={activeId ?? ''} onChange={(e) => setActiveId(Number(e.target.value))}>
      {datasets.map((d) => <option key={d.id} value={d.id}>{d.file_name} · {d.rows.toLocaleString()} rows</option>)}
    </select>
  )
}

export default function Layout() {
  const [health, setHealth] = useState(null)
  useEffect(() => { api.health().then(setHealth).catch(() => setHealth({ status: 'down' })) }, [])
  return (
    <div className="flex min-h-screen">
      <aside className="fixed inset-y-0 left-0 hidden w-64 flex-col border-r border-slate-200 bg-white md:flex">
        <div className="flex items-center gap-2.5 px-5 py-5">
          <img src="/logo.svg" alt="" className="h-9 w-9" />
          <div>
            <div className="font-bold leading-tight text-slate-900">QueryMind AI</div>
            <div className="text-xs text-slate-500">Autonomous data scientist</div>
          </div>
        </div>
        <nav className="flex-1 space-y-1 px-3">
          {NAV.map(({ to, label, icon: Icon }) => (
            <NavLink key={to} to={to} end={to === '/'}
              className={({ isActive }) => `flex items-center gap-3 rounded-xl px-3 py-2 text-sm font-medium transition ${isActive ? 'bg-indigo-50 text-indigo-700' : 'text-slate-600 hover:bg-slate-50'}`}>
              <Icon size={18} />{label}
            </NavLink>
          ))}
        </nav>
        <div className="space-y-3 border-t border-slate-100 p-4">
          <div>
            <div className="label mb-1">Active dataset</div>
            <DatasetPicker />
          </div>
          <div className="flex items-center gap-2 text-xs text-slate-500">
            <span className={`h-2 w-2 rounded-full ${health?.status === 'ok' ? 'bg-emerald-500' : 'bg-red-400'}`} />
            {health?.status === 'ok' ? <span className="flex items-center gap-1"><Brain size={12} />{health.llm}</span> : 'Backend offline'}
          </div>
        </div>
      </aside>
      <main className="flex-1 md:ml-64">
        <div className="border-b border-slate-200 bg-white px-4 py-3 md:hidden">
          <div className="mb-2 font-bold">QueryMind AI</div>
          <div className="flex gap-2 overflow-x-auto">
            {NAV.map(({ to, label }) => <NavLink key={to} to={to} className="whitespace-nowrap text-sm text-indigo-600">{label}</NavLink>)}
          </div>
          <div className="mt-2"><DatasetPicker /></div>
        </div>
        <div className="mx-auto max-w-7xl p-4 md:p-8"><Outlet /></div>
      </main>
    </div>
  )
}
