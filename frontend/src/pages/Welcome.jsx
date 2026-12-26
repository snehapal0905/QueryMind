import { ArrowRight, BriefcaseBusiness, GraduationCap } from 'lucide-react'
import { useState } from 'react'
import { ErrorBox } from '../components/ui'
import { useAccount } from '../hooks/useAccount'

const LEVELS = [['beginner', 'New to data', 'Explain every term'], ['intermediate', 'Some experience', 'I know averages and spreadsheets'], ['advanced', 'Experienced', 'Be brief and technical']]
const LANGUAGES = ['English', 'Hinglish', 'Hindi']

function Options({ name, value, options, onChange }) {
  return (
    <div className="grid grid-cols-1 gap-2 sm:grid-cols-3" role="radiogroup" aria-label={name}>
      {options.map(([id, title, text]) => (
        <button type="button" key={id} role="radio" aria-checked={value === id} onClick={() => onChange(id)}
          className={`rounded-xl border p-3 text-left transition ${value === id ? 'border-indigo-500 bg-indigo-50' : 'border-slate-200 bg-white hover:border-slate-300'}`}>
          <div className="text-sm font-semibold text-slate-800">{title}</div>{text && <div className="mt-0.5 text-xs text-slate-500">{text}</div>}
        </button>))}
    </div>
  )
}

// The same form is the first-run welcome and the "Your preferences" part of the Account page.
export function PreferencesForm({ first, onDone }) {
  const { prefs, savePrefs } = useAccount()
  const [p, setP] = useState(first ? { ...prefs, role: 'student', teach: true, level: 'beginner' } : prefs)
  const [state, setState] = useState({})
  const set = (change) => { setP({ ...p, ...change }); setState({}) }
  const save = async (e) => {
    e.preventDefault(); setState({ busy: true })
    try { await savePrefs({ ...p, ready: true }); setState({ saved: true }); onDone?.(p) } catch (error) { setState({ error }) }
  }
  const student = p.role === 'student'
  return (
    <form className="space-y-6" onSubmit={save}>
      <div className="grid grid-cols-2 gap-2" role="radiogroup" aria-label="How will you use QueryMind?">
        {[['student', 'I am learning', GraduationCap], ['professional', 'I use it for work', BriefcaseBusiness]].map(([id, title, Icon]) => (
          <button type="button" key={id} role="radio" aria-checked={p.role === id} onClick={() => set({ role: id, teach: id === 'student' })}
            className={`flex items-center gap-3 rounded-xl border p-4 text-left font-semibold ${p.role === id ? 'border-indigo-500 bg-indigo-50 text-indigo-800' : 'border-slate-200 bg-white text-slate-700 hover:border-slate-300'}`}><Icon size={20} className="shrink-0" />{title}</button>))}
      </div>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <label className="text-sm font-medium text-slate-700">Your name<input className="input mt-1" maxLength={80} value={p.name} onChange={(e) => set({ name: e.target.value })} autoComplete="name" /></label>
        <label className="text-sm font-medium text-slate-700">{student ? 'Course or subject' : 'Field of work'}<input className="input mt-1" maxLength={120} value={p.subject} placeholder={student ? 'B.Tech CSE, statistics…' : 'Retail, finance…'} onChange={(e) => set({ subject: e.target.value })} /></label>
      </div>
      <div><div className="mb-2 text-sm font-medium text-slate-700">Your level</div><Options name="Your level" value={p.level} options={LEVELS} onChange={(level) => set({ level })} /></div>
      <div><div className="mb-2 text-sm font-medium text-slate-700">Answer me in</div><Options name="Language" value={p.language} options={LANGUAGES.map((l) => [l, l])} onChange={(language) => set({ language })} />
        <p className="mt-1.5 text-xs text-slate-500">Answers in Hinglish and Hindi need an AI model. You can always ask in Hinglish.</p></div>
      <label className="flex items-start gap-2 text-sm text-slate-700"><input type="checkbox" className="mt-1" checked={p.teach} onChange={(e) => set({ teach: e.target.checked })} /><span>Teach me while you work: explain the method after each answer</span></label>
      <ErrorBox error={state.error} />
      <div className="flex items-center gap-3">
        <button className="btn-primary" disabled={state.busy}>{first ? <>Start<ArrowRight size={16} /></> : 'Save'}</button>
        {first && <button type="button" className="text-sm text-slate-500 hover:text-slate-800" onClick={() => savePrefs({ ...prefs, ready: true }).then(() => onDone?.())}>Skip</button>}
        {state.saved && !first && <span role="status" className="text-sm text-slate-500">Saved</span>}
      </div>
    </form>
  )
}

export default function Welcome() {
  return (
    <main className="mx-auto max-w-2xl px-4 py-12">
      <img src="/logo.svg" alt="" className="h-11 w-11" />
      <h1 className="mt-5 text-3xl font-bold tracking-tight text-slate-900">How should QueryMind work for you?</h1>
      <p className="mb-8 mt-2 text-slate-600">This changes how answers are explained, not the numbers. You can change it later.</p>
      <PreferencesForm first />
    </main>
  )
}
