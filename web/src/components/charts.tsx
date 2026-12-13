// Hand-rolled SVG sparkline/line chart. No chart library, no canvas: the data is a
// short array of server-measured numbers and a path is cheap to build. Every colour is
// a CSS token so both themes keep the same contrast contract.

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
          <line x1={0} y1={height - 0.5} x2={width} y2={height - 0.5} stroke="var(--grid-line)" />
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
        <line x1={0} y1={height - 0.5} x2={width} y2={height - 0.5} stroke="var(--grid-line)" />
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

function fmtAxis(value: number): string {
  if (!Number.isFinite(value)) return '—'
  if (Math.abs(value) >= 1000) return `${(value / 1000).toFixed(value >= 10000 ? 0 : 1)}k`
  if (Math.abs(value) >= 10) return value.toFixed(0)
  return value.toFixed(1)
}

/** Multi-series line chart over `perf_history`; renders an empty baseline when idle. */
export function LineChart({ series, height = 140, emptyLabel = 'no samples yet' }: LineChartProps) {
  const width = 720
  const padL = 38
  const padR = 8
  const padT = 8
  const padB = 18
  const plotW = width - padL - padR
  const plotH = height - padT - padB
  const hasData = series.some((s) => s.values.filter(Number.isFinite).length >= 2)
  const all = series.flatMap((s) => s.values).filter((v) => Number.isFinite(v))
  const max = all.length > 0 ? Math.max(...all) : 1
  const span = max || 1
  const colors = ['var(--chart-1)', 'var(--chart-2)']
  const y = (value: number): number => padT + plotH - (value / span) * plotH
  const ticks = [0, 0.25, 0.5, 0.75, 1]
  const summary = hasData
    ? series
        .map((entry) => `${entry.label}: last ${fmtAxis(entry.values[entry.values.length - 1] ?? 0)}`)
        .join(', ')
    : emptyLabel

  return (
    <div className="relative w-full min-w-0">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full"
        style={{ height }}
        role="img"
        aria-label={`Performance chart. ${summary}`}
      >
        {ticks.map((fraction) => {
          const lineY = padT + plotH - fraction * plotH
          return (
            <g key={fraction}>
              <line
                x1={padL}
                x2={width - padR}
                y1={lineY}
                y2={lineY}
                stroke={fraction === 0 ? 'var(--axis-line)' : 'var(--grid-line)'}
                strokeDasharray={fraction === 0 ? undefined : '2 4'}
              />
              <text
                x={padL - 6}
                y={lineY + 3}
                textAnchor="end"
                fill="var(--text-tertiary)"
                fontSize={9}
                style={{ fontFamily: 'var(--font-mono)' }}
              >
                {fmtAxis(fraction * max)}
              </text>
            </g>
          )
        })}
        {series.map((entry, seriesIndex) => {
          const points = entry.values.filter(Number.isFinite)
          if (points.length < 2) return null
          const step = plotW / (points.length - 1)
          const path = points
            .map((value, index) => `${(padL + index * step).toFixed(1)},${y(value).toFixed(1)}`)
            .join(' L')
          return (
            <path
              key={entry.label}
              d={`M${path}`}
              fill="none"
              stroke={colors[seriesIndex % colors.length]}
              strokeWidth={1.5}
              strokeLinejoin="round"
              strokeLinecap="round"
            />
          )
        })}
        {!hasData ? (
          <text
            x={padL + plotW / 2}
            y={padT + plotH / 2}
            textAnchor="middle"
            fill="var(--text-tertiary)"
            fontSize={11}
          >
            {emptyLabel}
          </text>
        ) : null}
      </svg>
      <div className="mt-1 flex flex-wrap items-center gap-x-4 gap-y-1">
        {series.map((entry, index) => (
          <span
            key={entry.label}
            className="flex items-center gap-1.5 text-[10px] text-[var(--text-tertiary)]"
          >
            <span
              className="inline-block h-[2px] w-3 rounded-full"
              style={{ background: colors[index % colors.length] }}
            />
            {entry.label}
          </span>
        ))}
      </div>
    </div>
  )
}
