import { BrowserRouter, Route, Routes } from 'react-router-dom'
import Layout from './components/Layout'
import { DatasetProvider } from './hooks/useDatasets'
import Activity from './pages/Activity'
import Analyst from './pages/Analyst'
import Datasets from './pages/Datasets'
import HowItWorks from './pages/HowItWorks'
import MLLab from './pages/MLLab'
import Overview from './pages/Overview'

export default function App() {
  return (
    <DatasetProvider>
      <BrowserRouter>
        <Routes>
          <Route element={<Layout />}>
            <Route index element={<Overview />} />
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
