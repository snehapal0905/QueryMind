import { useState } from 'react'
import { ErrorBox } from '../components/ui'
import { useAccount } from '../hooks/useAccount'
import { api } from '../services/api'

const TEXT = {
  in: ['Sign in', 'Sign in'], up: ['Create your account', 'Create account'],
  forgot: ['Reset your password', 'Send the link'], reset: ['Choose a new password', 'Save password'],
}
const POINTS = ['Ask in English or Hinglish, and get the answer with the query behind it', 'Turn a file into a report, slides and a notebook', 'Practise SQL and statistics on your own data']

export default function SignIn() {
  const { me, refresh } = useAccount()
  const token = new URLSearchParams(location.search).get('token')
  const [mode, setMode] = useState(location.pathname === '/reset' && token ? 'reset' : 'in')
  const [f, setF] = useState({ email: '', password: '', name: '' })
  const [state, setState] = useState({})
  const go = (m) => { setMode(m); setState({}) }
  const input = (key, label, props) => (
    <label className="block text-sm font-medium text-slate-700">{label}
      <input className="input mt-1" value={f[key]} onChange={(e) => setF({ ...f, [key]: e.target.value })} required {...props} /></label>)
  const submit = async (e) => {
    e.preventDefault(); setState({ busy: true })
    try {
      if (mode === 'in') await api.signIn(f)
      else if (mode === 'up') await api.signUp(f)
      else if (mode === 'forgot') { await api.forgot(f.email); return setState({ note: 'If there is an account with this address, a link is on its way. It works for one hour.' }) }
      else { await api.resetPassword(token, f.password); history.replaceState(null, '', '/'); setMode('in'); setF({ ...f, password: '' }); return setState({ note: 'Password saved. Sign in with it now.' }) }
      await refresh()
    } catch (error) { setState({ error }) }
  }
  const link = (m, text) => <button type="button" className="font-medium text-indigo-600 hover:underline" onClick={() => go(m)}>{text}</button>
  return (
    <div className="grid min-h-screen lg:grid-cols-2">
      <div className="hidden flex-col justify-between bg-slate-900 p-12 text-white lg:flex">
        <div className="flex items-center gap-3 font-bold"><img src="/logo.svg" alt="" className="h-9 w-9" />QueryMind</div>
        <div><p className="max-w-md text-4xl font-bold leading-tight tracking-tight">Ask your data. Get answers you can check.</p>
          <ul className="mt-8 max-w-md space-y-3 text-slate-300">{POINTS.map((p) => <li key={p}>{p}</li>)}</ul></div>
        <p className="text-sm text-slate-400">Your files are visible only to your account.</p>
      </div>
      <main className="flex items-center justify-center px-4 py-12">
        <form className="w-full max-w-sm space-y-4" onSubmit={submit}>
          <img src="/logo.svg" alt="QueryMind" className="h-11 w-11 lg:hidden" />
          <h1 className="text-2xl font-bold text-slate-900">{TEXT[mode][0]}</h1>
          {mode === 'up' && input('name', 'Name', { autoComplete: 'name', maxLength: 80 })}
          {mode !== 'reset' && input('email', 'Email', { type: 'email', autoComplete: 'email' })}
          {mode !== 'forgot' && input('password', mode === 'reset' ? 'New password' : 'Password', { type: 'password', autoComplete: mode === 'in' ? 'current-password' : 'new-password', minLength: mode === 'in' ? undefined : 10 })}
          {(mode === 'up' || mode === 'reset') && <p className="text-xs text-slate-500">At least 10 characters.</p>}
          <ErrorBox error={state.error} />
          {state.note && <p role="status" className="rounded-xl bg-slate-100 p-3 text-sm text-slate-700">{state.note}</p>}
          <button className="btn-primary w-full justify-center" disabled={state.busy}>{TEXT[mode][1]}</button>
          <div className="flex justify-between text-sm text-slate-600">
            {mode === 'in' ? <>{link('up', 'Create an account')}{me.can_reset && link('forgot', 'Forgot password?')}</> : link('in', 'Back to sign in')}
          </div>
        </form>
      </main>
    </div>
  )
}
