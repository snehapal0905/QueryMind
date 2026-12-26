import { ArrowDown, ArrowUp, Code2, LayoutGrid, Plus, RefreshCw, Table2, Trash2, X } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { ChartFromSpec } from '../components/Charts'
import { DataTable, Empty, ErrorBox, PageHeader, Spinner } from '../components/ui'
import { useDatasets } from '../hooks/useDatasets'
import { api } from '../services/api'

const show = (v, percent) => v == null ? '–' : percent ? `${(v * 100).toFixed(1)}%`
  : v.toLocaleString(undefined, { maximumFractionDigits: Math.abs(v) >= 1000 ? 0 : 2 })
const label = (name) => name.replaceAll('_', ' ')

function FilterBar({ options, value, onChange }) {
  if (!options.length) return null
  const set = (column, v) => { const next = { ...value }; if (v.length) next[column] = v; else delete next[column]; onChange(next) }
  return (
    <div className="mb-5 flex flex-wrap items-end gap-3" role="group" aria-label="Filters">
      {options.map((f) => {
        if (f.type === 'values') return (
          <label key={f.column} className="text-xs font-medium text-slate-600">{label(f.column)}
            <select className="input mt-1 block w-auto py-1.5" value={value[f.column]?.[0] ?? ''} onChange={(e) => set(f.column, e.target.value ? [e.target.value] : [])}>
              <option value="">All</option>{f.values.map((v) => <option key={v}>{v}</option>)}
            </select>
          </label>)
        const [from = '', to = ''] = (value[f.column]?.[0] ?? '..').split('..')
        const change = (a, b) => set(f.column, a || b ? [`${a}..${b}`] : [])
        return (
          <fieldset key={f.column} className="text-xs font-medium text-slate-600"><legend>{label(f.column)}</legend>
            <div className="mt-1 flex items-center gap-1.5">
              <input type="date" aria-label={`${label(f.column)} from`} className="input w-auto py-1.5" min={f.min} max={f.max} value={from} onChange={(e) => change(e.target.value, to)} />
              <span aria-hidden>–</span>
              <input type="date" aria-label={`${label(f.column)} to`} className="input w-auto py-1.5" min={f.min} max={f.max} value={to} onChange={(e) => change(from, e.target.value)} />
            </div>
          </fieldset>)
      })}
      {Object.keys(value).length > 0 && <button className="btn-ghost py-1.5" onClick={() => onChange({})}><X size={14} />Clear</button>}
    </div>
  )
}

function Tile({ tile, first, last, onMove, onRemove }) {
  const [view, setView] = useState('chart')
  const Tool = ({ icon: Icon, name, on, ...p }) => <button aria-label={`${name}: ${tile.title}`} title={name} className={`rounded-md p-1.5 hover:bg-slate-100 disabled:opacity-30 ${on ? 'text-indigo-600' : 'text-slate-400'}`} {...p}><Icon size={14} /></button>
  const tools = (
    <div className="flex shrink-0 opacity-100 transition md:opacity-0 md:focus-within:opacity-100 md:group-hover:opacity-100">
      {tile.kind !== 'number' && <Tool icon={Table2} name="Table" on={view === 'table'} onClick={() => setView(view === 'table' ? 'chart' : 'table')} />}
      <Tool icon={Code2} name="Query" on={view === 'sql'} onClick={() => setView(view === 'sql' ? 'chart' : 'sql')} />
      <Tool icon={ArrowUp} name="Move earlier" disabled={first} onClick={() => onMove(-1)} />
      <Tool icon={ArrowDown} name="Move later" disabled={last} onClick={() => onMove(1)} />
      <Tool icon={Trash2} name="Remove" onClick={onRemove} />
    </div>)
  const sql = <pre className="max-h-64 overflow-auto whitespace-pre-wrap rounded-lg bg-slate-900 p-3 font-mono text-xs text-slate-100">{tile.sql}</pre>
  if (tile.kind === 'number') return (
    <div className="card group min-w-0 p-4">
      <div className="flex items-start justify-between gap-2"><span className="text-sm text-slate-500">{tile.title}</span>{tools}</div>
      {tile.error ? <ErrorBox error={tile.error} /> : view === 'sql' ? sql : <div className="mt-1 text-3xl font-semibold text-slate-900">{show(tile.value, tile.percent)}</div>}
    </div>)
  return (
    <div className={`card group min-w-0 p-4 ${tile.kind === 'line' ? 'lg:col-span-2' : ''}`}>
      <div className="mb-3 flex items-start justify-between gap-2"><h2 className="text-sm font-semibold text-slate-700">{tile.title}</h2>{tools}</div>
      {tile.error ? <ErrorBox error={tile.error} />
        : view === 'sql' ? sql
          : view === 'table' || tile.kind === 'table' ? <div className="max-h-80 overflow-auto"><DataTable columns={tile.columns} rows={tile.rows} max={200} /></div>
            : tile.data?.length ? <ChartFromSpec bare spec={{ ...tile, title: '', type: tile.kind }} />
              : <p className="py-10 text-center text-sm text-slate-500">No rows match these filters.</p>}
    </div>
  )
}

function View({ id, onChanged }) {
  const [data, setData] = useState(null)
  const [filters, setFilters] = useState({})
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const latest = useRef(0)
  const load = useCallback(async (f) => {
    const n = ++latest.current
    setBusy(true); setError(null)
    try { const d = await api.dashboardData(id, f); if (n === latest.current) setData(d) }
    catch (e) { if (n === latest.current) setError(e) } finally { if (n === latest.current) setBusy(false) }
  }, [id])
  useEffect(() => { load(filters) }, [load, filters])
  const keep = async (positions) => { try { await api.editDashboard(id, { keep: positions }); await load(filters); onChanged() } catch (e) { setError(e) } }
  const rename = async (name) => { if (name.trim() && name !== data.name) { try { await api.editDashboard(id, { name }); setData({ ...data, name }); onChanged() } catch (e) { setError(e) } } }
  if (!data) return error ? <ErrorBox error={error} /> : <Spinner label="Running the queries…" />
  const all = data.tiles.map((_, i) => i)
  const move = (i, by) => { const p = [...all];[p[i], p[i + by]] = [p[i + by], p[i]]; keep(p) }
  const props = (i) => ({ tile: data.tiles[i], first: i === 0, last: i === all.length - 1, onMove: (by) => move(i, by), onRemove: () => keep(all.filter((x) => x !== i)) })
  const numbers = all.filter((i) => data.tiles[i].kind === 'number'), rest = all.filter((i) => data.tiles[i].kind !== 'number')
  return (
    <div>
      <div className="mb-4 flex items-center gap-2">
        <input key={data.name} aria-label="Dashboard name" className="min-w-0 flex-1 rounded-lg bg-transparent px-1 text-xl font-bold text-slate-900 outline-none focus:bg-white focus:ring-2 focus:ring-indigo-100" defaultValue={data.name}
          onBlur={(e) => rename(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && e.target.blur()} />
        <button className="btn-ghost" onClick={() => load(filters)} disabled={busy}><RefreshCw size={14} className={busy ? 'animate-spin' : ''} />Refresh</button>
      </div>
      <FilterBar options={data.filters} value={filters} onChange={setFilters} />
      <ErrorBox error={error} />
      <div className={busy ? 'opacity-60 transition' : 'transition'}>
        {!data.tiles.length && <Empty title="This dashboard is empty">Ask the agent for a chart, then use “Pin” under it.</Empty>}
        {numbers.length > 0 && <div className="mb-4 grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">{numbers.map((i) => <Tile key={`${i}-${data.tiles[i].title}`} {...props(i)} />)}</div>}
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">{rest.map((i) => <Tile key={`${i}-${data.tiles[i].title}`} {...props(i)} />)}</div>
      </div>
    </div>
  )
}

export default function Dashboards() {
  const { id } = useParams()
  const go = useNavigate()
  const { datasets, active } = useDatasets()
  const [list, setList] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const refresh = useCallback(() => api.dashboards().then(setList).catch(setError), [])
  useEffect(() => { refresh() }, [refresh])
  const current = Number(id) || list?.[0]?.id
  const create = async () => {
    setBusy(true); setError(null)
    try { const d = await api.newDashboard({ name: `${active.file_name.replace(/\.\w+$/, '').replaceAll('_', ' ')} overview`, dataset: String(active.id) }); await refresh(); go(`/dashboards/${d.id}`) }
    catch (e) { setError(e) } finally { setBusy(false) }
  }
  const remove = async () => { try { await api.deleteDashboard(current); go('/dashboards'); await refresh() } catch (e) { setError(e) } }
  return (
    <div>
      <PageHeader title="Dashboards" subtitle="Every tile runs its query again when you open it" icon={LayoutGrid} actions={
        <div className="flex flex-wrap gap-2">
          {list?.length > 1 && <select aria-label="Open dashboard" className="input w-auto" value={current} onChange={(e) => go(`/dashboards/${e.target.value}`)}>{list.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</select>}
          {list?.length > 0 && <button className="btn-ghost" onClick={remove}><Trash2 size={15} />Delete</button>}
          {active && <button className="btn-primary" onClick={create} disabled={busy}>{busy ? <RefreshCw size={15} className="animate-spin" /> : <Plus size={15} />}Build from {active.file_name}</button>}
        </div>} />
      <div className="mb-4 empty:hidden"><ErrorBox error={error} /></div>
      {!list ? !error && <Spinner label="Loading…" /> : current ? <View key={current} id={current} onChanged={refresh} />
        : <Empty title="No dashboards yet">{datasets.length ? 'Build one from your active dataset, or ask the agent for one.' : 'Load a dataset first, then build a dashboard from it.'}</Empty>}
    </div>
  )
}
