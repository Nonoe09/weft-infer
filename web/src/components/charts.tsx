// Hand-rolled SVG sparkline/line chart. No chart library, no canvas: the data is a
// short array of server-measured numbers and a path is cheap to build.

export interface SparklineProps {
  values: number[]
  width?: number
  height?: number
  stroke?: string
  fill?: string
  className?: string
  showBaseline?: boolean
}

export function Sparkline({
  values,
  width = 96,
  height = 20,
  stroke = 'var(--chart-1)',
  fill = 'none',
  className = '',
  showBaseline = false,
}: SparklineProps) {
  const finite = values.filter((value) => Number.isFinite(value))
  if (finite.length < 2) {
    return (
      <svg width={width} height={height} className={className} aria-hidden="true">
        {showBaseline ? (
          <line x1={0} y1={height - 0.5} x2={width} y2={height - 0.5} stroke="var(--border-subtle)" />
        ) : null}
      </svg>
    )
  }
  const min = Math.min(...finite)
  const max = Math.max(...finite)
  const span = max - min || 1
  const step = width / (finite.length - 1)
  const points = finite.map((value, index) => {
    const x = index * step
    const y = height - 2 - ((value - min) / span) * (height - 4)
    return `${x.toFixed(1)},${y.toFixed(1)}`
  })
  const line = `M${points.join(' L')}`
  const area = `${line} L${width.toFixed(1)},${height} L0,${height} Z`
  return (
    <svg width={width} height={height} className={className} aria-hidden="true">
      {showBaseline ? (
        <line x1={0} y1={height - 0.5} x2={width} y2={height - 0.5} stroke="var(--border-subtle)" />
      ) : null}
      {fill !== 'none' ? <path d={area} fill={fill} stroke="none" /> : null}
      <path d={line} fill="none" stroke={stroke} strokeWidth={1.25} strokeLinejoin="round" />
    </svg>
  )
}

export interface LineChartProps {
  series: Array<{ label: string; values: number[] }>
  height?: number
  emptyLabel?: string
}

/** Two-series line chart over `perf_history`; renders an empty baseline when idle. */
export function LineChart({ series, height = 140, emptyLabel = 'no samples yet' }: LineChartProps) {
  const width = 720
  const hasData = series.some((s) => s.values.length >= 2)
  const all = series.flatMap((s) => s.values).filter((v) => Number.isFinite(v))
  const max = all.length > 0 ? Math.max(...all) : 1
  const min = 0
  const span = max - min || 1
  const pad = 6
  const colors = ['var(--chart-1)', 'var(--chart-2)']

  return (
    <div className="relative w-full">
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full" style={{ height }}>
        {[0.25, 0.5, 0.75].map((fraction) => (
          <line
            key={fraction}
            x1={0}
            x2={width}
            y1={height - fraction * height}
            y2={height - fraction * height}
            stroke="var(--border-subtle)"
            strokeDasharray="2 4"
          />
        ))}
        {series.map((entry, seriesIndex) => {
          if (entry.values.length < 2) return null
          const step = width / (entry.values.length - 1)
          const path = entry.values
            .map((value, index) => {
              const x = index * step
              const y = height - pad - ((value - min) / span) * (height - pad * 2)
              return `${x.toFixed(1)},${y.toFixed(1)}`
            })
            .join(' L')
          return (
            <path
              key={entry.label}
              d={`M${path}`}
              fill="none"
              stroke={colors[seriesIndex % colors.length]}
              strokeWidth={1.5}
              strokeLinejoin="round"
            />
          )
        })}
        {!hasData ? (
          <text x={width / 2} y={height / 2} textAnchor="middle" fill="var(--text-tertiary)" fontSize={11}>
            {emptyLabel}
          </text>
        ) : null}
      </svg>
      <div className="mt-1 flex items-center gap-4">
        {series.map((entry, index) => (
          <span key={entry.label} className="flex items-center gap-1.5 text-[10px] text-[var(--text-tertiary)]">
            <span
              className="inline-block h-[2px] w-3"
              style={{ background: colors[index % colors.length] }}
            />
            {entry.label}
          </span>
        ))}
      </div>
    </div>
  )
}
