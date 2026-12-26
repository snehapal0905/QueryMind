import {
  Area, Bar, BarChart, CartesianGrid, ComposedChart, Legend, Line, ResponsiveContainer,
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
        <Area dataKey="band" name="95% range" fill={SERIES[1]} fillOpacity={0.12} stroke="none" />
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

// Renders an agent chart spec ({type, title, data, x_label, y_label}).
export function ChartFromSpec({ spec, bare }) {
  if (!spec?.data?.length) return null
  // A rate stored as a share (0.36) is shown as a percentage.
  const share = /(^|[_ ])(rate|share|percentage)$/i.test(spec.y_label || '') && spec.data.every((d) => d.y == null || Math.abs(d.y) <= 1)
  const extra = { percent: spec.percent ?? share, bare }
  switch (spec.type) {
    case 'line': return <SimpleLine {...extra} title={spec.title} data={spec.data} yLabel={spec.y_label} />
    case 'forecast': return <ForecastChart title={spec.title} data={spec.data} yLabel={spec.y_label} />
    case 'scatter': return <ClusterScatter title={spec.title} data={spec.data} />
    case 'hbar': return <SimpleBar {...extra} title={spec.title} data={spec.data} xLabel={spec.x_label} yLabel={spec.y_label} horizontal />
    default: return <SimpleBar {...extra} title={spec.title} data={spec.data} xLabel={spec.x_label} yLabel={spec.y_label} />
  }
}
