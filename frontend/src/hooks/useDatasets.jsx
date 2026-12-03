import { createContext, useCallback, useContext, useEffect, useState } from 'react'
import { api } from '../services/api'

const DatasetContext = createContext(null)

// Global "active dataset" shared by every page, remembered across reloads.
export function DatasetProvider({ children }) {
  const [datasets, setDatasets] = useState([])
  const [activeId, setActiveId] = useState(() => Number(localStorage.getItem('qm.dataset')) || null)
  const [loading, setLoading] = useState(true)

  const refresh = useCallback(async () => {
    try {
      const list = await api.datasets()
      setDatasets(list)
      setActiveId((cur) => (list.some((d) => d.id === cur) ? cur : list[0]?.id ?? null))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { refresh() }, [refresh])
  useEffect(() => { if (activeId) localStorage.setItem('qm.dataset', activeId) }, [activeId])

  const active = datasets.find((d) => d.id === activeId) || null
  return (
    <DatasetContext.Provider value={{ datasets, active, activeId, setActiveId, refresh, loading }}>
      {children}
    </DatasetContext.Provider>
  )
}

export const useDatasets = () => useContext(DatasetContext)
