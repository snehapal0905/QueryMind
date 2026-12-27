import { Check, FileDown, LogOut, Trash2, UserRound } from 'lucide-react'
import { useEffect, useState } from 'react'
import { ErrorBox, PageHeader } from '../components/ui'
import { useAccount } from '../hooks/useAccount'
import { api } from '../services/api'
import { PreferencesForm } from './Welcome'

const size = (b) => (b > 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1e3))} KB`)

function Meter({ label, used, limit }) {
  const share = Math.min(1, used / limit)
  return (
    <div>
      <div className="flex justify-between text-sm"><span className="text-slate-700">{label}</span><span className="tabular-nums text-slate-500">{used.toLocaleString()} of {limit.toLocaleString()}{share >= 1 ? ' · used up' : ''}</span></div>
      <div className="mt-1.5 h-2 rounded-full bg-indigo-100"><div className="h-2 rounded-full bg-indigo-600" style={{ width: `${share * 100}%` }} /></div>
    </div>
  )
}

function Plans({ me }) {
  const { user, plans } = me
  const rows = [['datasets', 'datasets'], ['upload_mb', 'MB per file'], ['messages', 'questions a day'], ['trainings', 'model trainings a day']]
  return (
    <section className="card p-6">
      <h2 className="font-semibold text-slate-900">Your plan: {user.limits.label}</h2>
      <div className="mt-4 grid grid-cols-1 gap-5 sm:grid-cols-3">
        <Meter label="Datasets" used={user.used.datasets} limit={user.limits.datasets} />
        <Meter label="Questions today" used={user.used.messages} limit={user.limits.messages} />
        <Meter label="Trainings today" used={user.used.trainings} limit={user.limits.trainings} />
      </div>
      <div className="mt-6 grid grid-cols-1 gap-3 sm:grid-cols-3">
        {Object.entries(plans).map(([id, p]) => (
          <div key={id} className={`rounded-xl border p-4 ${id === user.plan ? 'border-indigo-500 bg-indigo-50' : 'border-slate-200'}`}>
            <div className="flex items-center justify-between font-semibold text-slate-900">{p.label}{id === user.plan && <span className="flex items-center gap-1 text-xs font-medium text-indigo-700"><Check size={13} />Current</span>}</div>
            <ul className="mt-2 space-y-1 text-sm text-slate-600">{rows.map(([k, t]) => <li key={k}>{p[k].toLocaleString()} {t}</li>)}</ul>
          </div>))}
      </div>
    </section>
  )
}

function Files() {
  const [files, setFiles] = useState([])
  const [error, setError] = useState(null)
  useEffect(() => { api.files().then(setFiles).catch(setError) }, [])
  const remove = (path) => api.deleteFile(path).then(() => setFiles((x) => x.filter((f) => f.path !== path))).catch(setError)
  return (
    <section className="card p-6">
      <h2 className="font-semibold text-slate-900">Files made for you</h2>
      <ErrorBox error={error} />
      {!files.length ? <p className="mt-2 text-sm text-slate-500">Reports, projects and exports you ask for appear here.</p> : (
        <ul className="mt-3 divide-y divide-slate-100">{files.map((f) => (
          <li key={f.path} className="flex items-center gap-3 py-2 text-sm"><a className="flex min-w-0 flex-1 items-center gap-2 text-slate-700 hover:text-indigo-600" href={api.fileUrl(f.path)}><FileDown size={15} className="shrink-0" /><span className="truncate">{f.path}</span></a>
            <span className="tabular-nums text-slate-500">{size(f.bytes)}</span><button className="p-1 text-slate-400 hover:text-red-600" aria-label={`Delete ${f.path}`} onClick={() => remove(f.path)}><Trash2 size={14} /></button></li>))}</ul>)}
    </section>
  )
}

function Security({ me, refresh }) {
  const [p, setP] = useState({ current: '', new: '' })
  const [state, setState] = useState({})
  const [closing, setClosing] = useState(null)
  const change = async (e) => { e.preventDefault(); try { await api.changePassword(p); setP({ current: '', new: '' }); setState({ note: 'Password changed. Other devices are signed out.' }) } catch (error) { setState({ error }) } }
  const close = async (e) => { e.preventDefault(); try { await api.deleteAccount(closing); await refresh() } catch (error) { setState({ error }) } }
  return (
    <section className="card space-y-5 p-6">
      <div className="flex flex-wrap items-center justify-between gap-3"><div><h2 className="font-semibold text-slate-900">Sign-in</h2><p className="text-sm text-slate-500">{me.user.email}</p></div>
        <button className="btn-ghost" onClick={() => api.signOut().then(refresh)}><LogOut size={15} />Sign out</button></div>
      <form className="grid grid-cols-1 items-end gap-3 sm:grid-cols-[1fr_1fr_auto]" onSubmit={change}>
        <label className="text-sm font-medium text-slate-700">Current password<input type="password" className="input mt-1" autoComplete="current-password" required value={p.current} onChange={(e) => setP({ ...p, current: e.target.value })} /></label>
        <label className="text-sm font-medium text-slate-700">New password<input type="password" className="input mt-1" autoComplete="new-password" required minLength={10} value={p.new} onChange={(e) => setP({ ...p, new: e.target.value })} /></label>
        <button className="btn-ghost">Change password</button>
      </form>
      <ErrorBox error={state.error} />{state.note && <p role="status" className="text-sm text-slate-600">{state.note}</p>}
      <div className="border-t border-slate-100 pt-4">
        {closing === null ? <button className="text-sm text-red-600 hover:underline" onClick={() => setClosing('')}>Delete my account and all my data</button> : (
          <form className="flex flex-wrap items-end gap-3" onSubmit={close}>
            <label className="text-sm font-medium text-slate-700">This cannot be undone. Your password:<input type="password" className="input mt-1" autoComplete="current-password" required value={closing} onChange={(e) => setClosing(e.target.value)} /></label>
            <button className="btn bg-red-600 text-white hover:bg-red-700">Delete everything</button><button type="button" className="btn-ghost" onClick={() => setClosing(null)}>Keep my account</button>
          </form>)}
      </div>
    </section>
  )
}

export default function Account() {
  const { me, refresh } = useAccount()
  useEffect(() => { refresh() }, [refresh])
  return (
    <div className="max-w-4xl space-y-6">
      <PageHeader title={me.user ? 'Account' : 'Preferences and files'} subtitle="How QueryMind works for you" icon={UserRound} />
      {me.user && <Plans me={me} />}
      <section className="card p-6"><h2 className="mb-4 font-semibold text-slate-900">Your preferences</h2><PreferencesForm /></section>
      <Files />
      {me.user && <Security me={me} refresh={refresh} />}
    </div>
  )
}
