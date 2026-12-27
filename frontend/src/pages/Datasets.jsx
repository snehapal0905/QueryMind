import { BookMarked, Database, Play, Search, Table2, Trash2, Upload, FileDown } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useDatasets } from '../hooks/useDatasets'
import { api } from '../services/api'
import { DataTable, Empty, ErrorBox, PageHeader, Spinner, Stat, Tabs, TypeBadge } from '../components/ui'

function UploadPanel() {
  const { refresh, setActiveId } = useDatasets()
  const [samples, setSamples] = useState([])
  const [busy, setBusy] = useState(null)
  const [error, setError] = useState(null)
  const [drag, setDrag] = useState(false)
  const input = useRef()
  useEffect(() => { api.samples().then(setSamples).catch(() => {}) }, [])

  const done = async (promise, label) => {
    setBusy(label); setError(null)
    try { const ds = await promise; await refresh(); setActiveId(ds.id) } catch (e) { setError(e) } finally { setBusy(null) }
  }
  const onFiles = (files) => files?.[0] && done(api.upload(files[0]), files[0].name)

  return (
    <div className="card p-5">
      <div
        onDragOver={(e) => { e.preventDefault(); setDrag(true) }} onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); onFiles(e.dataTransfer.files) }}
        onClick={() => input.current.click()}
        className={`flex cursor-pointer flex-col items-center gap-2 rounded-2xl border-2 border-dashed p-8 text-center transition ${drag ? 'border-indigo-400 bg-indigo-50' : 'border-slate-200 hover:border-indigo-300 hover:bg-slate-50'}`}>
        <Upload className="text-indigo-500" />
        <div className="font-medium text-slate-800">Drop a CSV, Excel or Parquet file, or click to browse</div>
        <div className="text-xs text-slate-500">Checked and ready to ask about in a few seconds</div>
        <input ref={input} type="file" accept=".csv,.tsv,.json,.jsonl,.xlsx,.xls,.parquet" hidden onChange={(e) => onFiles(e.target.files)} />
      </div>
      <div className="mt-4 flex flex-wrap items-center gap-2">
        <span className="text-xs text-slate-500">Or try a sample:</span>
        {samples.map((s) => (
          <button key={s} className="btn-ghost py-1.5 text-xs" disabled={!!busy} onClick={() => done(api.loadSample(s), s)}>
            <Database size={14} />{s}
          </button>
        ))}
      </div>
      {busy && <div className="mt-3"><Spinner label={`Profiling and indexing ${busy}…`} /></div>}
      <div className="mt-3"><ErrorBox error={error} /></div>
    </div>
  )
}

function ProfileView({ profile }) {
  return (
    <div className="space-y-4">
      <div className="grid gap-3 sm:grid-cols-4">
        <Stat label="Rows" value={profile.rows.toLocaleString()} />
        <Stat label="Columns" value={profile.columns} />
        <Stat label="Missing cells" value={`${profile.missing_cells_pct}%`} />
        <Stat label="Duplicate rows" value={profile.duplicate_rows.toLocaleString()} />
      </div>
      {profile.read_notes?.length > 0 && (
        <div className="rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
          <div className="font-semibold">Changed while reading your file</div>
          <ul className="mt-1 list-disc space-y-1 pl-5">{profile.read_notes.map((n) => <li key={n}>{n}</li>)}</ul>
          <p className="mt-2 text-xs">Your original file is kept as you uploaded it. If something here is wrong, correct the file and upload it again.</p>
        </div>
      )}
      <div className="card overflow-x-auto">
        <table className="min-w-full text-sm">
          <thead className="bg-slate-50 text-left text-xs uppercase tracking-wide text-slate-500">
            <tr><th className="px-4 py-2">Column</th><th className="px-4 py-2">Type</th><th className="px-4 py-2">Missing</th><th className="px-4 py-2">Unique</th><th className="px-4 py-2">Summary</th></tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {profile.column_profiles.map((c) => (
              <tr key={c.name} className="align-top">
                <td className="px-4 py-2 font-mono text-xs font-semibold text-slate-800">{c.name}</td>
                <td className="px-4 py-2"><TypeBadge type={c.semantic_type} /></td>
                <td className="px-4 py-2">
                  <div className="flex items-center gap-2">
                    <div className="h-1.5 w-16 rounded-full bg-slate-100"><div className="h-1.5 rounded-full bg-amber-400" style={{ width: `${Math.min(100, c.missing_pct)}%` }} /></div>
                    <span className="text-xs text-slate-500">{c.missing_pct}%</span>
                  </div>
                </td>
                <td className="px-4 py-2 text-xs text-slate-600">{c.unique.toLocaleString()}</td>
                <td className="px-4 py-2 text-xs text-slate-600">
                  {c.histogram ? <Sparkbars bins={c.histogram} /> : null}
                  {c.description}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {profile.correlations?.length > 0 && (
        <div className="card p-4">
          <div className="mb-2 text-sm font-semibold">Strongest correlations</div>
          <div className="flex flex-wrap gap-2">
            {profile.correlations.slice(0, 8).map((c) => (
              <span key={c.a + c.b} className="badge bg-slate-100 font-mono text-slate-700">{c.a} ↔ {c.b}: {c.r}</span>
            ))}
          </div>
        </div>
      )}
      <div>
        <div className="mb-2 text-sm font-semibold">Preview</div>
        <DataTable columns={profile.column_profiles.map((c) => c.name)} rows={profile.preview} />
      </div>
    </div>
  )
}

function Sparkbars({ bins }) {
  const max = Math.max(...bins.map((b) => b.count), 1)
  return (
    <div className="mb-1 flex h-6 items-end gap-px" title="distribution">
      {bins.map((b, i) => <div key={i} className="w-1.5 rounded-t-sm bg-blue-400" style={{ height: `${Math.max(4, (b.count / max) * 100)}%` }} />)}
    </div>
  )
}

function SqlExplorer({ dataset }) {
  const [sql, setSql] = useState(`SELECT *\nFROM ${dataset.table_name}\nLIMIT 20`)
  const [out, setOut] = useState(null)
  const [busy, setBusy] = useState(false)
  const run = async () => { setBusy(true); try { setOut(await api.runSql(dataset.id, sql)) } catch (e) { setOut({ errors: [e.message] }) } finally { setBusy(false) } }
  return (
    <div className="space-y-3">
      <p className="text-sm text-slate-500">Hand-written SQL goes through the <b>same SQLGlot safety validator</b> the agents use: read-only, this table only, no file/network functions. Try <code className="rounded bg-slate-100 px-1">DROP TABLE {dataset.table_name}</code> to see it blocked.</p>
      <textarea className="input h-36 font-mono text-xs" value={sql} onChange={(e) => setSql(e.target.value)}
        onKeyDown={(e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) run() }} />
      <button className="btn-primary" onClick={run} disabled={busy}><Play size={15} />Run query <span className="text-xs opacity-70">Ctrl+Enter</span></button>
      {out?.errors?.length > 0 && <ErrorBox error={out.errors.join(' · ')} />}
      {out?.result && (
        <div>
          <div className="mb-2 text-xs text-slate-500">{out.result.row_count} rows · {out.result.execution_ms} ms{out.result.truncated && ' · truncated'}</div>
          <DataTable columns={out.result.columns} rows={out.result.rows} max={200} />
        </div>
      )}
    </div>
  )
}

function Knowledge({ dataset }) {
  const [chunks, setChunks] = useState(null)
  const [q, setQ] = useState('which region makes the most money')
  const [mode, setMode] = useState('hybrid')
  const [hits, setHits] = useState(null)
  useEffect(() => { api.knowledge(dataset.id).then(setChunks) }, [dataset.id])
  const search = async () => setHits(await api.searchKnowledge(dataset.id, q, mode))
  const COLORS = { table: 'bg-indigo-50 text-indigo-700', column: 'bg-blue-50 text-blue-700', metric: 'bg-emerald-50 text-emerald-700', example: 'bg-amber-50 text-amber-700' }
  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
      <div className="card p-4">
        <div className="mb-1 text-sm font-semibold">Try retrieval</div>
        <p className="mb-3 text-xs text-slate-500">Compare dense (embeddings), sparse (BM25) and hybrid (RRF fusion) search over this dataset's knowledge base.</p>
        <div className="flex gap-2">
          <input className="input" value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && search()} />
          <select className="input w-32" value={mode} onChange={(e) => setMode(e.target.value)}>
            <option value="hybrid">hybrid</option><option value="dense">dense</option><option value="sparse">sparse</option>
          </select>
          <button className="btn-primary" onClick={search}><Search size={15} /></button>
        </div>
        <ol className="mt-3 space-y-2">
          {hits?.map((h, i) => (
            <li key={i} className="rounded-xl border border-slate-100 p-2 text-xs">
              <div className="mb-1 flex items-center gap-2"><span className="font-semibold text-slate-400">#{i + 1}</span><span className={`badge ${COLORS[h.content_type]}`}>{h.content_type}</span><span className="ml-auto font-mono text-slate-400">{h.score}</span></div>
              <div className="text-slate-700">{h.text}</div>
            </li>
          ))}
        </ol>
      </div>
      <div className="card p-4">
        <div className="mb-3 text-sm font-semibold">Knowledge base ({chunks?.length ?? '…'} chunks in Qdrant)</div>
        <div className="max-h-[520px] space-y-2 overflow-auto">
          {chunks?.map((c) => (
            <div key={c.id} className="rounded-xl border border-slate-100 p-2 text-xs">
              <span className={`badge mb-1 ${COLORS[c.content_type]}`}>{c.content_type}</span>
              <div className="whitespace-pre-wrap text-slate-700">{c.text}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}

export default function Datasets() {
  const { active, refresh, datasets } = useDatasets()
  const [detail, setDetail] = useState(null)
  const [tab, setTab] = useState('profile')
  useEffect(() => { setDetail(null); if (active) api.dataset(active.id).then(setDetail) }, [active?.id])

  const remove = async () => {
    if (!active) return
    await api.deleteDataset(active.id); await refresh()
  }
  return (
    <div>
      <PageHeader title="Datasets" subtitle="Add data, see what is in it and query it with SQL" icon={Database}
        actions={active && <div className="flex flex-wrap gap-2"><a className="btn-ghost" href={api.datasetReportUrl(active.id)}><FileDown size={15} />Report</a>
          <a className="btn-ghost" href={api.projectUrl(active.id)} title="Notebook, Word report, slides, viva questions and data"><FileDown size={15} />Project pack</a>
          <button className="btn-ghost text-red-600" onClick={remove}><Trash2 size={15} />Remove {active.file_name}</button></div>} />
      <UploadPanel />
      <div className="mt-6">
        {!datasets.length ? <Empty title="No datasets yet">Upload a file or load a sample above to get started.</Empty>
          : !detail ? <Spinner label="Loading profile…" /> : (
            <>
              <div className="mb-3 flex flex-wrap items-baseline gap-x-3">
                <h2 className="text-lg font-semibold">{detail.file_name}</h2>
                <span className="font-mono text-xs text-slate-500">table: {detail.table_name}</span>
              </div>
              <Tabs value={tab} onChange={setTab} tabs={[
                { id: 'profile', label: 'Profile', icon: Table2 },
                { id: 'sql', label: 'SQL Explorer', icon: Play },
                { id: 'knowledge', label: 'What the AI knows', icon: BookMarked },
              ]} />
              {tab === 'profile' && <ProfileView profile={detail.profile} />}
              {tab === 'sql' && <SqlExplorer dataset={detail} />}
              {tab === 'knowledge' && <Knowledge dataset={detail} />}
            </>
          )}
      </div>
    </div>
  )
}
