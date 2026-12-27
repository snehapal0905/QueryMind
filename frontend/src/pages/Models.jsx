import { Boxes, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { SimpleBar } from '../components/Charts'
import { DataTable, Empty, ErrorBox, PageHeader, Spinner, Stat } from '../components/ui'
import { useDatasets } from '../hooks/useDatasets'
import { api } from '../services/api'

const show = (v) => (typeof v === 'number' ? v.toLocaleString(undefined, { maximumFractionDigits: 3 }) : String(v ?? '–'))
const LABELS = { accuracy: 'Accuracy', precision: 'Precision', recall: 'Recall', f1: 'F1', roc_auc: 'ROC AUC', mae: 'Average error', rmse: 'RMSE', r2: 'R²' }

function Train({ datasets, onDone }) {
  const [dataset, setDataset] = useState(datasets[0]?.id)
  const [columns, setColumns] = useState([])
  const [target, setTarget] = useState('')
  const [excluded, setExcluded] = useState([])
  const [thorough, setThorough] = useState(false)
  const [state, setState] = useState({})
  useEffect(() => {
    if (!dataset) return
    let current = true
    api.dataset(dataset).then((d) => {
      if (!current) return
      const cols = d.profile.column_profiles.filter((c) => ['numeric', 'boolean', 'categorical'].includes(c.semantic_type))
      setColumns(cols); setExcluded([])
      setTarget((cols.find((c) => /churn|fraud|default|target/i.test(c.name)) || cols.at(-1))?.name || '')
    }).catch((error) => setState({ error }))
    return () => { current = false }
  }, [dataset])
  const inputs = columns.filter((c) => c.name !== target)
  const run = async () => {
    setState({ busy: true })
    try {
      const r = await api.trainModel({ dataset: String(dataset), target, thorough, features: inputs.map((c) => c.name).filter((n) => !excluded.includes(n)) })
      setState({}); onDone(r.model_id)
    } catch (error) { setState({ error }) }
  }
  return (
    <div className="card mb-6 space-y-4 p-5">
      <div className="flex flex-wrap items-end gap-4">
        <label><div className="label mb-1">Dataset</div><select className="input" value={dataset} onChange={(e) => setDataset(Number(e.target.value))}>{datasets.map((d) => <option key={d.id} value={d.id}>{d.file_name}</option>)}</select></label>
        <label><div className="label mb-1">Predict</div><select className="input" value={target} onChange={(e) => setTarget(e.target.value)}>{columns.map((c) => <option key={c.name}>{c.name}</option>)}</select></label>
        <label className="flex items-center gap-2 pb-2 text-sm text-slate-600"><input type="checkbox" checked={thorough} onChange={(e) => setThorough(e.target.checked)} />Thorough (more algorithms, slower)</label>
        <button className="btn-primary" disabled={state.busy || !target || excluded.length >= inputs.length} onClick={run}>Train and save</button>
        {state.busy && <Spinner label="Comparing models…" />}
      </div>
      <fieldset>
        <legend className="label mb-2">Inputs. Untick anything you would not know at prediction time</legend>
        <div className="flex flex-wrap gap-x-4 gap-y-1.5">{inputs.map((c) => (
          <label key={c.name} className="flex items-center gap-1.5 text-sm text-slate-700"><input type="checkbox" checked={!excluded.includes(c.name)}
            onChange={(e) => setExcluded((x) => (e.target.checked ? x.filter((n) => n !== c.name) : [...x, c.name]))} />{c.name}</label>))}</div>
      </fieldset>
      <ErrorBox error={state.error} />
    </div>
  )
}

function Detail({ model, datasets, onDelete }) {
  const [values, setValues] = useState({})
  const [answer, setAnswer] = useState({})
  const [score, setScore] = useState({})
  const [confirm, setConfirm] = useState(false)
  const [fields, setFields] = useState({})
  const { refresh } = useDatasets()
  useEffect(() => { // input choices come from the training dataset when it still exists
    if (datasets.some((d) => d.id === model.dataset_id)) {
      api.dataset(model.dataset_id).then((d) => setFields(Object.fromEntries(d.profile.column_profiles.map((c) => [c.name, c])))).catch(() => {})
    }
  }, [model.dataset_id, datasets])
  const c = model.card
  const run = (setter, fn) => { setter({ busy: true }); fn().then((r) => setter({ r })).catch((error) => setter({ error })) }
  const filled = Object.fromEntries(Object.entries(values).filter(([, v]) => v !== '').map(([k, v]) => [k, fields[k]?.semantic_type === 'numeric' ? Number(v) : v]))
  return (
    <div className="space-y-4">
      <div className="card p-5">
        <div className="flex items-start justify-between gap-3">
          <div><h2 className="text-lg font-semibold text-slate-900">{model.name}</h2><p className="mt-1 text-sm text-slate-600">{c.why}</p></div>
          {confirm ? <div className="flex gap-2"><button className="btn bg-red-600 text-white" onClick={() => onDelete(model.id)}>Delete model</button><button className="btn-ghost" onClick={() => setConfirm(false)}>Keep</button></div>
            : <button aria-label="Delete model" className="btn-ghost" onClick={() => setConfirm(true)}><Trash2 size={15} /></button>}
        </div>
      </div>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        {Object.entries(LABELS).filter(([k]) => model.metrics[k] != null).slice(0, 4).map(([k, l]) => <Stat key={k} label={l} value={show(model.metrics[k])} hint="on held-out rows" />)}
      </div>
      <div className="grid gap-4 xl:grid-cols-2">
        <SimpleBar title={`What drives ${model.target}`} horizontal xLabel="feature" yLabel="importance" data={c.top_features.map((f) => ({ x: f.feature, y: f.importance }))} />
        <div className="card p-4">
          <div className="mb-3 text-sm font-semibold text-slate-700">Try one example</div>
          <div className="grid gap-2 sm:grid-cols-2">
            {c.features.map((f) => (
              <label key={f} className="text-xs text-slate-500">{f}
                {fields[f]?.top_values
                  ? <select className="input mt-0.5" value={values[f] ?? ''} onChange={(e) => setValues({ ...values, [f]: e.target.value })}><option value="">typical</option>{fields[f].top_values.map((v) => <option key={String(v.value)}>{String(v.value)}</option>)}</select>
                  : <input className="input mt-0.5" type={fields[f]?.semantic_type === 'numeric' ? 'number' : 'text'} step="any" placeholder={fields[f]?.median != null ? `typical: ${fields[f].median}` : 'typical'} value={values[f] ?? ''} onChange={(e) => setValues({ ...values, [f]: e.target.value })} />}
              </label>))}
          </div>
          <button className="btn-primary mt-3" disabled={answer.busy || !Object.keys(filled).length} onClick={() => run(setAnswer, () => api.predictOne(model.id, filled))}>Predict</button>
          {answer.r && <dl className="mt-3 space-y-1 rounded-xl bg-indigo-50 p-3 text-sm">{Object.entries(answer.r).filter(([k, v]) => !['charts', 'assumed_typical_values_for'].includes(k) && v != null).map(([k, v]) => <div key={k} className="flex justify-between gap-3"><dt className="text-slate-600">{k.replaceAll('_', ' ')}</dt><dd className="font-semibold text-slate-900">{show(v)}</dd></div>)}</dl>}
          <div className="mt-2"><ErrorBox error={answer.error} /></div>
        </div>
      </div>
      <div className="card p-4">
        <div className="mb-3 text-sm font-semibold text-slate-700">Score a whole dataset</div>
        <div className="flex flex-wrap items-center gap-2">{datasets.map((d) => <button key={d.id} className="btn-ghost" disabled={score.busy} onClick={() => run(setScore, () => api.scoreDataset(model.id, String(d.id)).then((r) => { refresh(); return r }))}>{d.file_name}</button>)}{score.busy && <Spinner label="Scoring…" />}</div>
        {score.r && <p className="mt-3 text-sm text-slate-700">Saved {show(score.r.rows)} scored rows as <b>{score.r.new_dataset.table}</b>. {score.r.drift.length
          ? `This data differs from the training data in ${score.r.drift.map((d) => d.feature).join(', ')}, so expect lower accuracy.` : 'The data looks like the training data.'}</p>}
        <div className="mt-2"><ErrorBox error={score.error} /></div>
      </div>
      <div className="card p-4"><div className="mb-2 text-sm font-semibold text-slate-700">All models compared</div>
        <DataTable columns={['model', `CV ${c.cv_metric}`, ...Object.keys(LABELS).filter((k) => k in c.leaderboard[0])]} rows={c.leaderboard.map((m) => [m.model, m.cv_score, ...Object.keys(LABELS).filter((k) => k in m).map((k) => m[k])])} /></div>
    </div>
  )
}

export default function Models() {
  const { datasets } = useDatasets()
  const [models, setModels] = useState(null)
  const [selected, setSelected] = useState(null)
  const [error, setError] = useState(null)
  const load = (pick) => api.models().then((m) => { setModels(m); setSelected((s) => pick ?? (m.some((x) => x.id === s) ? s : m[0]?.id)) }).catch((e) => { setError(e); setModels([]) })
  useEffect(() => { load() }, [])
  const model = models?.find((m) => m.id === selected)
  return (
    <div>
      <PageHeader title="Saved models" icon={Boxes} subtitle="Train once, then predict for new rows whenever you need to" />
      <ErrorBox error={error} />
      {datasets.length > 0 && <Train datasets={datasets} onDone={load} />}
      {!models ? <Spinner label="Loading models…" /> : !models.length
        ? <Empty title="No saved models yet">{datasets.length ? 'Choose what to predict above. The best model is saved here.' : 'Load a dataset first, then train a model on it.'}</Empty>
        : <div className="grid grid-cols-1 gap-6 lg:grid-cols-[240px_minmax(0,1fr)]">
          <ul className="space-y-1">{models.map((m) => <li key={m.id}><button onClick={() => setSelected(m.id)} className={`w-full rounded-xl px-3 py-2 text-left ${m.id === selected ? 'bg-indigo-50' : 'hover:bg-slate-100'}`}><div className="truncate text-sm font-medium text-slate-800">{m.name}</div><div className="truncate text-xs text-slate-500">{m.algorithm}</div></button></li>)}</ul>
          {model && <div className="min-w-0"><Detail key={model.id} model={model} datasets={datasets} onDelete={(id) => api.deleteModel(id).then(() => load()).catch(setError)} /></div>}
        </div>}
    </div>
  )
}
