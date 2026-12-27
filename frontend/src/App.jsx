import { BrowserRouter, Route, Routes } from 'react-router-dom'
import Layout from './components/Layout'
import { ConfirmPage, confirmToken } from './components/ConfirmEmail'
import { ErrorBox, Spinner } from './components/ui'
import { AccountProvider, useAccount } from './hooks/useAccount'
import { DatasetProvider } from './hooks/useDatasets'
import Account from './pages/Account'
import Practice from './pages/Practice'
import SignIn from './pages/SignIn'
import Welcome from './pages/Welcome'
import Agent from './pages/Agent'
import Activity from './pages/Activity'
import Analyst from './pages/Analyst'
import Connect from './pages/Connect'
import Dashboards from './pages/Dashboards'
import Datasets from './pages/Datasets'
import HowItWorks from './pages/HowItWorks'
import MLLab from './pages/MLLab'
import Models from './pages/Models'
import Overview from './pages/Overview'

export default function App() {
  return <AccountProvider><Gate /></AccountProvider>
}

function Gate() {
  const { me, prefs, error, refresh } = useAccount()
  if (!me) return (
    <div className="mx-auto max-w-md space-y-4 p-10">{error ? <><ErrorBox error="QueryMind is not answering. Check that it is running, then try again." /><button className="btn-primary" onClick={refresh}>Try again</button></> : <Spinner label="Opening QueryMind…" />}</div>)
  if (me.accounts && confirmToken()) return <ConfirmPage token={confirmToken()} />
  if (me.accounts && !me.user) return <SignIn />
  if (!prefs?.ready) return <Welcome />
  return (
    <DatasetProvider key={me.user?.email ?? 'local'}>
      <BrowserRouter>
        <Routes>
          <Route element={<Layout />}>
            <Route index element={<Overview />} />
            <Route path="agent" element={<Agent />} />
            <Route path="practice" element={<Practice />} />
            <Route path="account" element={<Account />} />
            <Route path="dashboards/:id?" element={<Dashboards />} />
            <Route path="models" element={<Models />} />
            <Route path="connect" element={<Connect />} />
            <Route path="datasets" element={<Datasets />} />
            <Route path="analyst" element={<Analyst />} />
            <Route path="ml" element={<MLLab />} />
            <Route path="activity" element={<Activity />} />
            <Route path="how-it-works" element={<HowItWorks />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </DatasetProvider>
  )
}
