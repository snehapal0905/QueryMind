import { MailCheck } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useAccount } from '../hooks/useAccount'
import { api } from '../services/api'
import { ErrorBox, Spinner } from './ui'

export const confirmToken = () => (location.pathname === '/confirm' ? new URLSearchParams(location.search).get('token') : null)

/** The page behind the link in the mail. */
export function ConfirmPage({ token }) {
  const { refresh } = useAccount()
  const [state, setState] = useState({})
  const sent = useRef(false)
  useEffect(() => {
    if (sent.current) return
    sent.current = true
    api.confirmEmail(token).then(() => setState({ done: true })).catch((error) => setState({ error }))
  }, [token])
  const open = () => { history.replaceState(null, '', '/'); refresh() }
  return (
    <main className="mx-auto max-w-md space-y-4 p-10">
      <img src="/logo.svg" alt="QueryMind" className="h-11 w-11" />
      {!state.done && !state.error && <Spinner label="Confirming your address…" />}
      {state.done && <><h1 className="text-2xl font-bold text-slate-900">Your email is confirmed</h1><p className="text-slate-600">Your full allowance is ready.</p></>}
      <ErrorBox error={state.error} />
      {(state.done || state.error) && <button className="btn-primary" onClick={open}>Open QueryMind</button>}
    </main>
  )
}

/** Shown until the address is confirmed. */
export function ConfirmBanner() {
  const { me } = useAccount()
  const [state, setState] = useState({})
  if (!me?.user || me.user.confirmed) return null
  const again = async () => {
    setState({ busy: true })
    try { await api.resendConfirmation(); setState({ note: 'Sent. Look in your spam folder too.' }) } catch (error) { setState({ note: error.message }) }
  }
  return (
    <div role="status" className="mb-6 flex flex-wrap items-center gap-x-3 gap-y-2 rounded-xl border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-900">
      <MailCheck size={17} className="shrink-0" />
      <span className="min-w-0 flex-1">Confirm your email to get your full allowance. We sent a link to <strong className="font-semibold">{me.user.email}</strong>.</span>
      {state.note ? <span>{state.note}</span> : <button className="font-semibold underline" disabled={state.busy} onClick={again}>Send it again</button>}
    </div>
  )
}
