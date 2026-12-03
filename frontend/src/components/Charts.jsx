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

function Frame({ title, children, height = 260 }) {
  return (
    <div className="card p-4">
      {title && <div className="mb-3 text-sm font-semibold text-slate-700">{title}</div>}
      <div style={{ height }}>
        <ResponsiveContainer width="100%" height="100%">{children}</ResponsiveContainer>
      </div>
    </div>
  )
}

export function SimpleBar({ title, data, xLabel, yLabel, horizontal = false, height }) {
  if (horizontal) {
    return (
      <Frame title={title} height={height ?? Math.max(180, data.length * 30)}>
        <BarChart data={data} layout="vertical" margin={{ left: 20, right: 24 }}>
          <CartesianGrid stroke="#f1f5f9" horizontal={false} />
          <XAxis type="number" {...AXIS} tickFormatter={compact} />
          <YAxis type="category" dataKey="x" {...AXIS} width={130} />
          <Tooltip formatter={(v) => [full(v), yLabel || xLabel]} cursor={{ fill: '#f8fafc' }} />
          <Bar dataKey="y" fill={SERIES[0]} radius={[0, 4, 4, 0]} maxBarSize={22} />
        </BarChart>
      </Frame>
    )
  }
  return (
    <Frame title={title} height={height}>
      <BarChart data={data} margin={{ left: 4, right: 8 }} barCategoryGap="20%">
        {GRID}
        <XAxis dataKey="x" {...AXIS} interval={data.length > 12 ? 'preserveStartEnd' : 0} />
        <YAxis {...AXIS} tickFormatter={compact} width={56} />
        <Tooltip formatter={(v) => [full(v), yLabel]} labelFormatter={(l) => `${xLabel}: ${l}`} cursor={{ fill: '#f8fafc' }} />
        <Bar dataKey="y" fill={SERIES[0]} radius={[4, 4, 0, 0]} maxBarSize={48} />
      </BarChart>
    </Frame>
  )
}

export function SimpleLine({ title, data, yLabel }) {
  return (
    <Frame title={title}>
      <ComposedChart data={data} margin={{ left: 4, right: 8 }}>
        {GRID}
        <XAxis dataKey="x" {...AXIS} minTickGap={24} />
        <YAxis {...AXIS} tickFormatter={compact} width={56} />
        <Tooltip formatter={(v) => [full(v), yLabel]} />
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
export function ChartFromSpec({ spec }) {
  if (!spec?.data?.length) return null
  switch (spec.type) {
    case 'line': return <SimpleLine title={spec.title} data={spec.data} yLabel={spec.y_label} />
    case 'forecast': return <ForecastChart title={spec.title} data={spec.data} yLabel={spec.y_label} />
    case 'scatter': return <ClusterScatter title={spec.title} data={spec.data} />
    case 'hbar': return <SimpleBar title={spec.title} data={spec.data} xLabel={spec.x_label} yLabel={spec.y_label} horizontal />
    default: return <SimpleBar title={spec.title} data={spec.data} xLabel={spec.x_label} yLabel={spec.y_label} />
  }
}
