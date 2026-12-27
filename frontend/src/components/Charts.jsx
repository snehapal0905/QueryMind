import {
  Area, Bar, BarChart, CartesianGrid, Cell, ComposedChart, Legend, Line, Pie, PieChart, ReferenceLine, ResponsiveContainer,
  Scatter, ScatterChart, Tooltip, XAxis, YAxis,
} from 'recharts'

// Validated categorical palette (fixed order, never cycled) — see docs/architecture.md#ui.
export const SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
const AXIS = { stroke: '#94a3b8', fontSize: 11, tickLine: false, axisLine: { stroke: '#e2e8f0' } }
const GRID = <CartesianGrid stroke="#f1f5f9" vertical={false} />

const compact = (v) =>
  typeof v === 'number'
    ? Math.abs(v) >= 1e6 ? `${(v / 1e6).toFixed(1)}M` : Math.abs(v) >= 1e3 ? `${(v / 1e3).toFixed(1)}k` : +v.toFixed(3)
    : v
const full = (v) => (typeof v === 'number' ? v.toLocaleString(undefined, { maximumFractionDigits: 4 }) : v)

function Frame({ title, children, height = 260, bare }) {
  if (bare) return <div style={{ height }}><ResponsiveContainer width="100%" height="100%">{children}</ResponsiveContainer></div>
  return (
    <div className="card p-4">
      {title && <div className="mb-3 text-sm font-semibold text-slate-700">{title}</div>}
      <div style={{ height }}>
        <ResponsiveContainer width="100%" height="100%">{children}</ResponsiveContainer>
      </div>
    </div>
  )
}

// Axis steps people can read (0, 10%, 20% ...). The library's own steps give 9.5%, 19% ...
function steps(data) {
  const ys = data.map((d) => d.y).filter((v) => typeof v === 'number')
  const top = Math.max(0, ...ys), low = Math.min(0, ...ys), span = top - low
  if (!span) return {}
  const raw = span / 4, unit = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 2.5, 5, 10].map((k) => k * unit).find((s) => s >= raw * 0.999)
  const ticks = []
  for (let i = Math.floor(low / step + 1e-9); i <= Math.ceil(top / step - 1e-9); i++) ticks.push(+(i * step).toPrecision(12))
  return { ticks, domain: [ticks[0], ticks[ticks.length - 1]] }
}

const pct = (v) => (typeof v === 'number' ? `${+(v * 100).toFixed(1)}%` : v)

export function SimpleBar({ title, data, xLabel, yLabel, horizontal = false, height, percent, bare }) {
  const tick = percent ? pct : compact, value = percent ? pct : full
  if (horizontal) {
    return (
      <Frame title={title} bare={bare} height={height ?? Math.max(180, data.length * 30)}>
        <BarChart data={data} layout="vertical" margin={{ left: 20, right: 24 }}>
          <CartesianGrid stroke="#f1f5f9" horizontal={false} />
          <XAxis type="number" {...AXIS} {...steps(data)} tickFormatter={tick} />
          <YAxis type="category" dataKey="x" {...AXIS} width={130} />
          <Tooltip formatter={(v) => [value(v), yLabel || xLabel]} cursor={{ fill: '#f8fafc' }} />
          <Bar dataKey="y" fill={SERIES[0]} radius={[0, 4, 4, 0]} maxBarSize={22} />
        </BarChart>
      </Frame>
    )
  }
  return (
    <Frame title={title} bare={bare} height={height}>
      <BarChart data={data} margin={{ left: 4, right: 8 }} barCategoryGap="20%">
        {GRID}
        <XAxis dataKey="x" {...AXIS} interval={data.length > 12 ? 'preserveStartEnd' : 0} />
        <YAxis {...AXIS} {...steps(data)} tickFormatter={tick} width={56} />
        <Tooltip formatter={(v) => [value(v), yLabel]} labelFormatter={(l) => `${xLabel}: ${l}`} cursor={{ fill: '#f8fafc' }} />
        <Bar dataKey="y" fill={SERIES[0]} radius={[4, 4, 0, 0]} maxBarSize={48} />
      </BarChart>
    </Frame>
  )
}

export function SimpleLine({ title, data, yLabel, percent, bare }) {
  return (
    <Frame title={title} bare={bare}>
      <ComposedChart data={data} margin={{ left: 4, right: 8 }}>
        {GRID}
        <XAxis dataKey="x" {...AXIS} minTickGap={24} />
        <YAxis {...AXIS} {...steps(data)} tickFormatter={percent ? pct : compact} width={56} />
        <Tooltip formatter={(v) => [percent ? pct(v) : full(v), yLabel]} />
        <Line dataKey="y" stroke={SERIES[0]} strokeWidth={2} dot={false} activeDot={{ r: 4 }} />
      </ComposedChart>
    </Frame>
  )
}

// One line, or one bar colour, per series. Rows look like {x, "2023": 5, "2024": 7}.
export function MultiSeries({ title, data, series, xLabel, yLabel, percent, bare, lines }) {
  const all = data.flatMap((d) => series.map((s) => ({ y: d[s] })))
  const tick = percent ? pct : compact, value = percent ? pct : full
  return (
    <Frame title={title} bare={bare} height={300}>
      <ComposedChart data={data} margin={{ left: 4, right: 8 }} barCategoryGap="20%" barGap={2}>
        {GRID}
        <XAxis dataKey="x" {...AXIS} {...(lines ? { minTickGap: 24 } : { interval: data.length > 10 ? 'preserveStartEnd' : 0 })} />
        <YAxis {...AXIS} {...steps(all)} tickFormatter={tick} width={56} />
        <Tooltip formatter={(v, n) => [value(v), n]} labelFormatter={(l) => `${xLabel}: ${l} (${String(yLabel).replaceAll('_', ' ')})`} cursor={lines ? undefined : { fill: '#f8fafc' }} />
        <Legend itemSorter={null} iconType={lines ? 'plainline' : 'square'} wrapperStyle={{ fontSize: 12 }} formatter={(v) => <span className="text-slate-600">{v}</span>} />
        {series.map((s, i) => lines
          ? <Line key={s} dataKey={(d) => d[s]} name={s} stroke={SERIES[i]} strokeWidth={2} dot={false} activeDot={{ r: 4 }} />
          : <Bar key={s} dataKey={(d) => d[s]} name={s} fill={SERIES[i]} radius={[4, 4, 0, 0]} maxBarSize={36} />)}
      </ComposedChart>
    </Frame>
  )
}

export function ForecastChart({ title, data, yLabel }) {
  // Join history and forecast so the dashed line starts at the last actual point.
  const lastActual = [...data].reverse().find((d) => d.actual != null)
  const rows = data.map((d) => ({
    ...d, band: d.lower != null ? [d.lower, d.upper] : undefined,
    forecast: d.forecast ?? (d === lastActual ? d.actual : undefined),
  }))
  return (
    <Frame title={title} height={280}>
      <ComposedChart data={rows} margin={{ left: 4, right: 8 }}>
        {GRID}
        <XAxis dataKey="x" {...AXIS} minTickGap={24} />
        <YAxis {...AXIS} tickFormatter={compact} width={56} />
        <Tooltip formatter={(v, n) => [Array.isArray(v) ? `${full(v[0])} – ${full(v[1])}` : full(v), n]} />
        <Legend iconType="plainline" wrapperStyle={{ fontSize: 12 }} />
        <Area dataKey="band" name="Likely range" fill={SERIES[1]} fillOpacity={0.12} stroke="none" />
        <Line dataKey="actual" name={`Actual ${yLabel}`} stroke={SERIES[0]} strokeWidth={2} dot={false} />
        <Line dataKey="forecast" name="Forecast" stroke={SERIES[1]} strokeWidth={2} strokeDasharray="6 4" dot={{ r: 4 }} />
      </ComposedChart>
    </Frame>
  )
}

export function ClusterScatter({ title, data }) {
  const groups = [...new Set(data.map((d) => d.cluster))].sort((a, b) => a - b)
  return (
    <Frame title={title} height={300}>
      <ScatterChart margin={{ left: 4, right: 8 }}>
        <CartesianGrid stroke="#f1f5f9" />
        <XAxis type="number" dataKey="x" name="PC1" {...AXIS} />
        <YAxis type="number" dataKey="y" name="PC2" {...AXIS} width={40} />
        <Tooltip cursor={{ strokeDasharray: '3 3' }} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        {groups.map((g) => (
          <Scatter key={g} name={`Segment ${g}`} data={data.filter((d) => d.cluster === g)}
            fill={SERIES[g % SERIES.length]} fillOpacity={0.7} stroke="#fff" strokeWidth={1} />
        ))}
      </ScatterChart>
    </Frame>
  )
}

export function Histogram({ title, data, xLabel }) {
  return (
    <Frame title={title}>
      <BarChart data={data} margin={{ left: 4, right: 8 }} barCategoryGap={1}>
        {GRID}
        <XAxis dataKey="x" {...AXIS} interval="preserveStartEnd" minTickGap={16} tickFormatter={(l) => String(l).split(' to ')[0]} />
        <YAxis {...AXIS} {...steps(data)} tickFormatter={compact} width={56} />
        <Tooltip formatter={(v) => [full(v), 'rows']} labelFormatter={(l) => `${xLabel}: ${l}`} cursor={{ fill: '#f8fafc' }} />
        <Bar dataKey="y" fill={SERIES[0]} radius={[3, 3, 0, 0]} />
      </BarChart>
    </Frame>
  )
}

export function PieShares({ title, data, yLabel }) {
  const total = data.reduce((a, d) => a + d.y, 0)
  return (
    <Frame title={title} height={280}>
      <PieChart>
        <Pie data={data} dataKey="y" nameKey="x" outerRadius={90} stroke="#fff" strokeWidth={2} isAnimationActive={false}
          label={({ percent, x, y, textAnchor }) => <text x={x} y={y} textAnchor={textAnchor} fontSize={12} fill="#334155">{pct(percent)}</text>}>
          {data.map((d, i) => <Cell key={d.x} fill={SERIES[i]} />)}
        </Pie>
        <Tooltip formatter={(v, n) => [`${full(v)} (${pct(v / total)})`, `${n}, ${yLabel}`]} />
        <Legend wrapperStyle={{ fontSize: 12 }} formatter={(v) => <span className="text-slate-600">{v}</span>} />
      </PieChart>
    </Frame>
  )
}

export function PointsPlot({ title, data, trend, xLabel, yLabel }) {
  return (
    <Frame title={title} height={300}>
      <ScatterChart margin={{ left: 4, right: 12, bottom: 16 }}>
        <CartesianGrid stroke="#f1f5f9" />
        <XAxis type="number" dataKey="x" name={xLabel} {...AXIS} tickFormatter={compact} domain={['auto', 'auto']} label={{ value: xLabel, position: 'insideBottom', offset: -8, fontSize: 11, fill: '#64748b' }} />
        <YAxis type="number" dataKey="y" name={yLabel} {...AXIS} tickFormatter={compact} width={56} domain={['auto', 'auto']} />
        <Tooltip formatter={(v, n) => [full(v), n]} cursor={{ strokeDasharray: '3 3' }} />
        <Scatter data={data} fill={SERIES[0]} fillOpacity={0.45} isAnimationActive={false} />
        {trend && <ReferenceLine segment={trend} stroke={SERIES[1]} strokeWidth={2} ifOverflow="hidden" />}
      </ScatterChart>
    </Frame>
  )
}

// One row per group: whiskers, box, median, and a dot for each value outside the fences.
export function BoxPlot({ title, data, yLabel }) {
  const all = data.flatMap((b) => [b.low, b.high, ...b.outliers])
  const low = Math.min(...all), span = Math.max(...all) - low || 1
  const at = (v) => `${((v - low) / span) * 100}%`
  return (
    <div className="card p-4">
      <div className="mb-3 text-sm font-semibold text-slate-700">{title}</div>
      <div className="space-y-2">
        {data.map((b) => (
          <div key={b.x} className="flex items-center gap-3 rounded hover:bg-slate-50"
            title={`${b.x}: median ${full(b.median)}, middle half ${full(b.q1)} to ${full(b.q3)}, whiskers ${full(b.low)} to ${full(b.high)}, ${full(b.outside)} outside, ${full(b.rows)} rows`}>
            <div className="w-28 shrink-0 truncate text-right text-xs text-slate-600">{b.x}</div>
            <div className="relative mx-2 h-8 flex-1">
              <div className="absolute top-1/2 h-px bg-slate-400" style={{ left: at(b.low), width: `${((b.high - b.low) / span) * 100}%` }} />
              {[b.low, b.high].map((v, i) => <div key={i} className="absolute top-2.5 h-3 w-px bg-slate-400" style={{ left: at(v) }} />)}
              <div className="absolute top-1.5 h-5 rounded border" style={{ left: at(b.q1), width: `${((b.q3 - b.q1) / span) * 100}%`, background: '#d3e5fa', borderColor: SERIES[0] }} />
              <div className="absolute top-1.5 h-5 w-0.5 -translate-x-1/2" style={{ left: at(b.median), background: SERIES[0] }} />
              {b.outliers.map((v, i) => <div key={i} className="absolute top-1/2 h-2 w-2 -translate-x-1/2 -translate-y-1/2 rounded-full border border-white" style={{ left: at(v), background: SERIES[1] }} />)}
            </div>
            <div className="w-16 shrink-0 text-xs tabular-nums text-slate-600">{compact(b.median)}</div>
          </div>
        ))}
      </div>
      <div className="mt-1 flex gap-3 text-xs text-slate-500">
        <div className="w-28 shrink-0" /><div className="mx-2 flex flex-1 justify-between tabular-nums"><span>{compact(low)}</span><span>{yLabel}</span><span>{compact(low + span)}</span></div><div className="w-16 shrink-0">median</div>
      </div>
    </div>
  )
}

const mix = (from, to, t) => `rgb(${from.map((v, i) => Math.round(v + (to[i] - v) * t)).join(',')})`
const diverging = (v) => (v == null ? '#fff' : mix([241, 245, 249], v < 0 ? [244, 114, 48] : [37, 125, 224], Math.min(1, Math.abs(v)) * 0.75))

export function Heatmap({ title, labels, data }) {
  const value = new Map(data.map((d) => [`${d.y}|${d.x}`, d.v]))
  return (
    <div className="card p-4">
      <div className="mb-3 text-sm font-semibold text-slate-700">{title}</div>
      <div className="overflow-x-auto">
        <table className="border-separate text-xs" style={{ borderSpacing: 2 }}>
          <thead><tr><th />{labels.map((l) => <th key={l} scope="col" className="max-w-20 break-words px-1 pb-1 align-bottom font-medium text-slate-600">{l.replaceAll('_', ' ')}</th>)}</tr></thead>
          <tbody>{labels.map((a) => (
            <tr key={a}><th scope="row" className="whitespace-nowrap pr-2 text-right font-medium text-slate-600">{a.replaceAll('_', ' ')}</th>
              {labels.map((b) => { const v = value.get(`${a}|${b}`); return <td key={b} title={`${a} and ${b}: ${v ?? 'not enough rows'}`} className="h-9 min-w-14 rounded text-center tabular-nums text-slate-900" style={{ background: diverging(v) }}>{v == null ? '–' : v.toFixed(2)}</td> })}</tr>
          ))}</tbody>
        </table>
      </div>
    </div>
  )
}

// Renders an agent chart spec ({type, title, data, x_label, y_label}).
export function ChartFromSpec({ spec, bare }) {
  if (!spec?.data?.length) return null
  // A rate stored as a share (0.36) is shown as a percentage.
  const share = /(^|[_ ])(rate|share|percentage)$/i.test(spec.y_label || '') && spec.data.every((d) => d.y == null || Math.abs(d.y) <= 1)
  const extra = { percent: spec.percent ?? share, bare }
  switch (spec.type) {
    case 'line': return <SimpleLine {...extra} title={spec.title} data={spec.data} yLabel={spec.y_label} />
    case 'lines':
    case 'bars': return <MultiSeries {...extra} percent={/_rate$/.test(spec.y_label)} title={spec.title} data={spec.data} series={spec.series} xLabel={spec.x_label} yLabel={spec.y_label} lines={spec.type === 'lines'} />
    case 'forecast': return <ForecastChart title={spec.title} data={spec.data} yLabel={spec.y_label} />
    case 'scatter': return <ClusterScatter title={spec.title} data={spec.data} />
    case 'histogram': return <Histogram title={spec.title} data={spec.data} xLabel={spec.x_label} />
    case 'pie': return <PieShares title={spec.title} data={spec.data} yLabel={spec.y_label} />
    case 'points': return <PointsPlot title={spec.title} data={spec.data} trend={spec.trend} xLabel={spec.x_label} yLabel={spec.y_label} />
    case 'box': return <BoxPlot title={spec.title} data={spec.data} yLabel={spec.y_label} />
    case 'heatmap': return <Heatmap title={spec.title} labels={spec.labels} data={spec.data} />
    case 'hbar': return <SimpleBar {...extra} title={spec.title} data={spec.data} xLabel={spec.x_label} yLabel={spec.y_label} horizontal />
    default: return <SimpleBar {...extra} title={spec.title} data={spec.data} xLabel={spec.x_label} yLabel={spec.y_label} />
  }
}
