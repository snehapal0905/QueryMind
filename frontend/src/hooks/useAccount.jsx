import { createContext, useCallback, useContext, useEffect, useState } from 'react'
import { api } from '../services/api'

const AccountContext = createContext(null)

// Who is signed in (when accounts are on) and how they want to be answered.
export function AccountProvider({ children }) {
  const [me, setMe] = useState(null)
  const [prefs, setPrefs] = useState(null)
  const [error, setError] = useState(null)
  const refresh = useCallback(async () => {
    try {
      const m = await api.me()
      if (!m.accounts || m.user) setPrefs(await api.preferences())
      setMe(m); setError(null)
    } catch (e) { setError(e) }
  }, [])
  useEffect(() => {
    refresh()
    const signedOut = () => setMe((m) => (m?.accounts ? { ...m, user: null } : m))
    window.addEventListener('qm:signed-out', signedOut)
    return () => window.removeEventListener('qm:signed-out', signedOut)
  }, [refresh])
  const savePrefs = async (p) => setPrefs(await api.savePreferences(p))
  return <AccountContext.Provider value={{ me, prefs, error, refresh, savePrefs }}>{children}</AccountContext.Provider>
}

export const useAccount = () => useContext(AccountContext)
