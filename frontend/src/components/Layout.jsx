import { Activity, BookOpen, Bot, Boxes, Brain, Database, FlaskConical, GraduationCap, LayoutDashboard, LayoutGrid, MessageSquareText, Plug, UserRound } from 'lucide-react'
import { useEffect, useState } from 'react'
import { NavLink, Outlet } from 'react-router-dom'
import { ConfirmBanner } from './ConfirmEmail'
import { useAccount } from '../hooks/useAccount'
import { useDatasets } from '../hooks/useDatasets'
import { api } from '../services/api'

const NAV = [
  [null, [
    { to: '/', label: 'Home', icon: LayoutDashboard },
    { to: '/agent', label: 'Ask', icon: Bot },
    { to: '/dashboards', label: 'Dashboards', icon: LayoutGrid },
    { to: '/datasets', label: 'Datasets', icon: Database },
    { to: '/practice', label: 'Practice', icon: GraduationCap },
  ]],
  ['More tools', [
    { to: '/analyst', label: 'Quick answers', icon: MessageSquareText },
    { to: '/ml', label: 'ML Lab', icon: FlaskConical },
    { to: '/models', label: 'Saved models', icon: Boxes },
    { to: '/connect', label: 'Connect apps', icon: Plug, local: true },
    { to: '/activity', label: 'Activity', icon: Activity },
    { to: '/how-it-works', label: 'How it works', icon: BookOpen },
  ]],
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
  const { me, prefs } = useAccount()
  const nav = NAV.map(([title, items]) => [title, items.filter((x) => !x.local || !me.accounts)])
  const flat = [...nav.flatMap(([, items]) => items), { to: '/account', label: me.user ? 'Account' : 'Preferences' }]
  const [health, setHealth] = useState(null)
  useEffect(() => { api.health().then(setHealth).catch(() => setHealth({ status: 'down' })) }, [])
  return (
    <div className="flex min-h-screen">
      <aside className="fixed inset-y-0 left-0 hidden w-64 flex-col border-r border-slate-200 bg-white md:flex">
        <div className="flex items-center gap-2.5 px-5 py-5">
          <img src="/logo.svg" alt="" className="h-9 w-9" />
          <div>
            <div className="font-bold leading-tight text-slate-900">QueryMind AI</div>
            <div className="text-xs text-slate-500">Your data scientist</div>
          </div>
        </div>
        <nav className="flex-1 overflow-y-auto px-3">
          {nav.map(([title, items]) => (
            <div key={title ?? 'main'} className={title ? 'pt-5' : ''}>
              {title && <div className="px-3 pb-1 text-xs font-medium text-slate-500">{title}</div>}
              {items.map(({ to, label, icon: Icon }) => (
                <NavLink key={to} to={to} end={to === '/'}
                  className={({ isActive }) => `flex items-center gap-3 rounded-xl px-3 py-2 text-sm font-medium transition ${isActive ? 'bg-indigo-50 text-indigo-700' : 'text-slate-600 hover:bg-slate-50'}`}>
                  <Icon size={18} />{label}
                </NavLink>))}
            </div>
          ))}
        </nav>
        <div className="space-y-3 border-t border-slate-100 p-4">
          <NavLink to="/account" className={({ isActive }) => `flex items-center gap-2.5 text-sm font-medium ${isActive ? 'text-indigo-700' : 'text-slate-700 hover:text-indigo-700'}`}><UserRound size={18} className="shrink-0" /><span className="truncate">{prefs?.name || (me.user ? 'Account' : 'Preferences')}</span></NavLink>
          <div>
            <div className="label mb-1">Dataset in use</div>
            <DatasetPicker />
          </div>
          <div className="flex items-center gap-2 text-xs text-slate-500">
            <span className={`h-2 w-2 rounded-full ${health?.status === 'ok' ? 'bg-emerald-500' : health ? 'bg-red-400' : 'bg-slate-300'}`} />
            {health?.status === 'ok' ? <span className="flex items-center gap-1"><Brain size={12} />{health.agent_model || 'Built-in rules'}</span> : health ? 'Not connected' : 'Connecting…'}
          </div>
        </div>
      </aside>
      <main className="min-w-0 flex-1 md:ml-64">
        <div className="border-b border-slate-200 bg-white px-4 py-3 md:hidden">
          <div className="mb-2 font-bold">QueryMind AI</div>
          <div className="-mx-2 flex gap-1 overflow-x-auto">
            {flat.map(({ to, label }) => <NavLink key={to} to={to} end={to === '/'} className={({ isActive }) => `whitespace-nowrap rounded-lg px-2.5 py-1.5 text-sm font-medium ${isActive ? 'bg-indigo-50 text-indigo-700' : 'text-slate-600'}`}>{label}</NavLink>)}
          </div>
          <div className="mt-2"><DatasetPicker /></div>
        </div>
        <div className="mx-auto max-w-7xl p-4 md:p-8"><ConfirmBanner /><Outlet /></div>
      </main>
    </div>
  )
}
