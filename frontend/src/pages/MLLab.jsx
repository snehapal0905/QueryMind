import { Boxes, FlaskConical, Radar, Target, TrendingUp, Trophy } from 'lucide-react'
import { useEffect, useState } from 'react'
import { ClusterScatter, ForecastChart, SimpleBar } from '../components/Charts'
import { DataTable, Empty, ErrorBox, PageHeader, Spinner, Stat, Tabs } from '../components/ui'
import { useDatasets } from '../hooks/useDatasets'
import { api } from '../services/api'

function useRunner() {
  const [state, setState] = useState({ busy: false, error: null, result: null })
  const run = async (fn) => {
    setState({ busy: true, error: null, result: null })
    try { setState({ busy: false, error: null, result: await fn() }) } catch (e) { setState({ busy: false, error: e, result: null }) }
  }
  return [state, run]
}

function Reason({ text }) {
  return <div className="flex items-start gap-2 rounded-xl bg-emerald-50 p-3 text-sm text-emerald-800"><Trophy size={16} className="mt-0.5 shrink-0" />{text}</div>
}

function Prediction({ dataset, profile }) {
  const targets = profile.column_profiles.filter((c) => ['numeric', 'boolean', 'categorical'].includes(c.semantic_type))
  const [target, setTarget] = useState(targets.find((c) => c.semantic_type === 'boolean' && /churn|fraud|default/i.test(c.name))?.name || targets[0]?.name)
  const [{ busy, error, result: r }, run] = useRunner()
  const metricKeys = r ? Object.keys(r.best_metrics) : []
  return (
    <div className="space-y-4">
      <div className="card flex flex-wrap items-end gap-3 p-4">
        <div className="min-w-56"><div className="label mb-1">Target column to predict</div>
          <select className="input" value={target} onChange={(e) => setTarget(e.target.value)}>
            {targets.map((c) => <option key={c.name} value={c.name}>{c.name} ({c.semantic_type})</option>)}
          </select></div>
        <button className="btn-primary" disabled={busy} onClick={() => run(() => api.predict(dataset.id, target))}><Target size={15} />Train & compare models</button>
        {busy && <Spinner label="5-fold cross-validating every model…" />}
      </div>
      <ErrorBox error={error} />
      {r && (
        <>
          <Reason text={r.selection_reason} />
          {r.giveaway && <div className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900"><b>Check this first:</b> {r.giveaway.text}</div>}
          <div className="grid gap-3 sm:grid-cols-4">
            <Stat label="Problem type" value={r.task} hint={`${r.rows_used.toLocaleString()} rows · ${r.features.length} features`} />
            <Stat label="Best model" value={r.best_model.split(' (')[0]} />
            {metricKeys.slice(0, 2).map((k) => <Stat key={k} label={`Test ${k}`} value={r.best_metrics[k]} />)}
          </div>
          <div className="card p-4">
            <div className="mb-2 text-sm font-semibold">Model leaderboard</div>
            <DataTable columns={['model', `CV ${r.cv_metric}`, '± std', ...metricKeys, 'seconds']}
              rows={r.models.map((m) => [m.model + (m.model === r.best_model ? ' ★' : ''), m.cv_score, m.cv_std, ...metricKeys.map((k) => m.test_metrics[k]), m.train_seconds])} />
          </div>
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <SimpleBar title="Feature importance (permutation)" horizontal xLabel="feature" yLabel="importance"
              data={r.feature_importance.slice(0, 10).map((f) => ({ x: f.feature, y: f.importance }))} />
            {r.confusion_matrix && (
              <div className="card p-4">
                <div className="mb-3 text-sm font-semibold">Confusion matrix (test set)</div>
                <table className="mx-auto text-sm">
                  <thead><tr><th /><th colSpan={r.classes.length} className="pb-1 text-xs text-slate-500">predicted</th></tr>
                    <tr><th /> {r.classes.map((c) => <th key={c} className="px-3 text-xs text-slate-500">{c}</th>)}</tr></thead>
                  <tbody>{r.confusion_matrix.map((row, i) => {
                    const total = row.reduce((a, b) => a + b, 0) || 1
                    return (
                      <tr key={i}><th className="pr-3 text-right text-xs text-slate-500">actual {r.classes[i]}</th>
                        {row.map((v, j) => <td key={j} className="h-14 w-20 border border-white text-center font-semibold"
                          style={{ background: `rgba(37,125,224,${0.08 + 0.8 * (v / total)})`, color: v / total > 0.5 ? '#fff' : '#1e293b' }}>{v}</td>)}</tr>
                    )
                  })}</tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  )
}

function Anomalies({ dataset }) {
  const [pct, setPct] = useState(1)
  const [{ busy, error, result: r }, run] = useRunner()
  return (
    <div className="space-y-4">
      <div className="card flex flex-wrap items-end gap-3 p-4">
        <div><div className="label mb-1">Expected anomaly rate: {pct}%</div>
          <input type="range" min="0.5" max="5" step="0.5" value={pct} onChange={(e) => setPct(Number(e.target.value))} /></div>
        <button className="btn-primary" disabled={busy} onClick={() => run(() => api.anomalies(dataset.id, pct / 100))}><Radar size={15} />Detect anomalies</button>
        {busy && <Spinner label="Isolation Forest + LOF…" />}
      </div>
      <ErrorBox error={error} />
      {r && (
        <>
          <div className="grid gap-3 sm:grid-cols-4">
            <Stat label="Rows scanned" value={r.rows_scanned.toLocaleString()} />
            <Stat label="Isolation Forest" value={r.isolation_forest_count} hint={`${r.anomaly_pct}% of rows`} />
            <Stat label="LOF" value={r.lof_count} />
            <Stat label="Both agree" value={r.high_confidence_count} hint="high confidence" />
          </div>
          <div className="card p-4">
            <div className="mb-2 text-sm font-semibold">Most anomalous rows — and why</div>
            <DataTable columns={['row', 'score', 'LOF agrees', 'why it is unusual']}
              rows={r.anomalies.map((a) => [a.row, a.score, a.confirmed_by_lof ? 'yes' : '—', a.reasons.join('; ') || 'combination of values'])} />
          </div>
        </>
      )}
    </div>
  )
}

function Clusters({ dataset }) {
  const [{ busy, error, result: r }, run] = useRunner()
  return (
    <div className="space-y-4">
      <div className="card flex items-center gap-3 p-4">
        <button className="btn-primary" disabled={busy} onClick={() => run(() => api.clusters(dataset.id))}><Boxes size={15} />Find segments</button>
        {busy ? <Spinner label="Testing k = 2…8…" /> : <span className="text-sm text-slate-500">K-Means; k chosen automatically by silhouette score</span>}
      </div>
      <ErrorBox error={error} />
      {r && (
        <>
          <Reason text={r.selection_reason} />
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <SimpleBar title="Silhouette score by k (higher is better)" xLabel="k" yLabel="silhouette" data={r.k_scores.map((s) => ({ x: `k=${s.k}`, y: s.silhouette }))} />
            <ClusterScatter title="Segments (2-D PCA projection)" data={r.projection} />
          </div>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
            {r.clusters.map((c) => (
              <div key={c.cluster} className="card p-4">
                <div className="flex items-baseline justify-between"><span className="font-semibold">Segment {c.cluster}</span><span className="text-xs text-slate-500">{c.size.toLocaleString()} rows · {c.share_pct}%</span></div>
                <div className="mt-1 text-sm text-indigo-700">{c.label}</div>
                <div className="mt-2 flex flex-wrap gap-1">{Object.entries(c.means).slice(0, 6).map(([k, v]) => <span key={k} className="badge bg-slate-100 font-mono text-slate-600">{k}: {v}</span>)}</div>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  )
}

function Forecast({ dataset }) {
  const [q, setQ] = useState('forecast revenue')
  const [h, setH] = useState(3)
  const [{ busy, error, result: r }, run] = useRunner()
  return (
    <div className="space-y-4">
      <div className="card flex flex-wrap items-end gap-3 p-4">
        <div className="min-w-64 flex-1"><div className="label mb-1">What to forecast</div><input className="input" value={q} onChange={(e) => setQ(e.target.value)} /></div>
        <div><div className="label mb-1">Periods ahead</div><input type="number" min="1" max="12" className="input w-24" value={h} onChange={(e) => setH(Number(e.target.value))} /></div>
        <button className="btn-primary" disabled={busy} onClick={() => run(() => api.forecast(dataset.id, q, h))}><TrendingUp size={15} />Forecast</button>
        {busy && <Spinner label="Back-testing models…" />}
      </div>
      <ErrorBox error={error} />
      {r && (
        <>
          <Reason text={r.selection_reason} />
          <ForecastChart title={`${r.measure_text} by ${r.grain}`} yLabel={r.measure}
            data={[...r.history.map((p) => ({ x: p.period, actual: p.value })), ...r.forecast.map((p) => ({ x: p.period, forecast: p.value, lower: p.lower, upper: p.upper }))]} />
          {r.notes.length > 0 && <ul className="list-disc space-y-1 rounded-xl border border-amber-200 bg-amber-50 p-3 pl-8 text-sm text-amber-900">{r.notes.map((n) => <li key={n}>{n}</li>)}</ul>}
          {r.groups.length > 0 && (
            <div className="card p-4"><div className="mb-2 text-sm font-semibold">Forecast by {r.group}</div>
              <DataTable columns={[r.group, ...r.forecast.map((p) => p.period), 'usual error']} rows={r.groups.map((g) => [g.name, ...g.forecast.map((p) => p.value), `${g.error_pct}%`])} /></div>
          )}
          <div className="card p-4"><div className="mb-2 text-sm font-semibold">Average error in {r.tests} tests on the past, {r.tested_ahead} {r.grain}s ahead</div>
            <DataTable columns={['model', 'MAE', 'RMSE']} rows={r.models.map((m) => [m.model + (m.model === r.best_model ? ' ★' : ''), m.mae, m.rmse])} /></div>
        </>
      )}
    </div>
  )
}

export default function MLLab() {
  const { active } = useDatasets()
  const [profile, setProfile] = useState(null)
  const [tab, setTab] = useState('predict')
  const [history, setHistory] = useState([])
  useEffect(() => { if (active) { api.dataset(active.id).then((d) => setProfile(d.profile)); api.experiments(active.id).then(setHistory) } }, [active?.id, tab])
  if (!active) return <Empty title="Load a dataset first">ML Lab trains real scikit-learn models on your active dataset.</Empty>
  if (!profile) return <Spinner label="Loading…" />
  return (
    <div>
      <PageHeader title="ML Lab" icon={FlaskConical} subtitle="Deterministic, measurable ML: models are trained and compared — the LLM never guesses predictions" />
      <Tabs value={tab} onChange={setTab} tabs={[
        { id: 'predict', label: 'Prediction', icon: Target }, { id: 'anomaly', label: 'Anomalies', icon: Radar },
        { id: 'cluster', label: 'Clustering', icon: Boxes }, { id: 'forecast', label: 'Forecasting', icon: TrendingUp },
      ]} />
      {tab === 'predict' && <Prediction dataset={active} profile={profile} />}
      {tab === 'anomaly' && <Anomalies dataset={active} />}
      {tab === 'cluster' && <Clusters dataset={active} />}
      {tab === 'forecast' && <Forecast dataset={active} />}
      {history.length > 0 && (
        <div className="card mt-8 p-4"><div className="mb-2 text-sm font-semibold">Experiment history</div>
          <DataTable columns={['when', 'task', 'target', 'model', 'metrics']}
            rows={history.map((e) => [e.created_at.slice(0, 16).replace('T', ' '), e.task, e.target || '—', e.model, Object.entries(e.metrics).map(([k, v]) => `${k}=${v}`).join(', ')])} /></div>
      )}
    </div>
  )
}
