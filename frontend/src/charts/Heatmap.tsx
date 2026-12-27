import { useState } from 'react'

export interface HeatmapPoint {
  row: number
  col: number
  value: number
}

export function BatchDimHeatmap({
  data,
  rowLabel = 'Batch',
  colLabel = 'Dim',
}: {
  data: HeatmapPoint[]
  rowLabel?: string
  colLabel?: string
}) {
  const [hovered, setHovered] = useState<HeatmapPoint | null>(null)
  const rows = Array.from(new Set(data.map((d) => d.row))).sort((a, b) => a - b)
  const cols = Array.from(new Set(data.map((d) => d.col))).sort((a, b) => a - b)
  const map = new Map(data.map((d) => [`${d.row}:${d.col}`, d.value]))

  if (rows.length === 0 || cols.length === 0) return null

  const logs = data.map((d) => Math.log10(Math.max(d.value, 1e-6)))
  const minLog = Math.min(...logs)
  const maxLog = Math.max(...logs)
  const span = Math.max(maxLog - minLog, 1e-6)

  // Signature palette ramp: #F5EBEB (fast) -> #E4D0D0 -> #D5B4B4 -> #867070 (slow)
  const cellT = (val: number) => (Math.log10(Math.max(val, 1e-6)) - minLog) / span

  const cellColor = (val: number) => {
    const t = cellT(val)
    const stops = [
      [245, 235, 235], // #F5EBEB
      [228, 208, 208], // #E4D0D0
      [213, 180, 180], // #D5B4B4
      [134, 112, 112], // #867070
    ]
    const scaled = Math.min(stops.length - 1, Math.max(0, t * (stops.length - 1)))
    const i = Math.floor(scaled)
    const f = scaled - i
    const c0 = stops[i]
    const c1 = stops[Math.min(stops.length - 1, i + 1)]
    const r = Math.round(c0[0] + (c1[0] - c0[0]) * f)
    const g = Math.round(c0[1] + (c1[1] - c0[1]) * f)
    const b = Math.round(c0[2] + (c1[2] - c0[2]) * f)
    return `rgb(${r}, ${g}, ${b})`
  }

  const cellW = 54
  const cellH = 36
  const padL = 58
  const padB = 34
  const padT = 8
  const width = padL + cols.length * cellW + 12
  const height = padT + rows.length * cellH + padB

  return (
    <div className="w-full overflow-x-auto">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--text-muted)]">
        <span>
          {hovered ? (
            <>
              <strong className="text-[var(--heading)]">
                {rowLabel} {hovered.row} × {colLabel} {hovered.col}
              </strong>{' '}
              — <span className="font-mono font-semibold text-[var(--heading)]">{hovered.value.toFixed(4)} ms</span>
            </>
          ) : (
            'Hover a tile to inspect median latency (log₁₀ color scale).'
          )}
        </span>
        <span className="flex items-center gap-2 font-medium">
          <span>Fast</span>
          <span
            className="inline-block h-2.5 w-28 rounded-full border border-[#E4D0D0]"
            style={{ background: 'linear-gradient(90deg, #F5EBEB, #E4D0D0, #D5B4B4, #867070)' }}
          />
          <span>Slow</span>
        </span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full max-w-full" style={{ minWidth: Math.min(width, 520) }}>
        {rows.map((r, ri) => (
          <g key={r}>
            <text
              x={padL - 10}
              y={padT + ri * cellH + cellH / 2 + 4}
              textAnchor="end"
              fontSize="11"
              fill="var(--text-muted)"
              className="font-mono"
            >
              B={r}
            </text>
            {cols.map((c, ci) => {
              const v = map.get(`${r}:${c}`)
              const x = padL + ci * cellW
              const y = padT + ri * cellH
              const isActive = hovered?.row === r && hovered?.col === c
              const darkCell = v != null && cellT(v) > 0.65
              return (
                <g
                  key={c}
                  onMouseEnter={() => v != null && setHovered({ row: r, col: c, value: v })}
                  onMouseLeave={() => setHovered(null)}
                  style={{ cursor: v != null ? 'pointer' : 'default' }}
                >
                  <rect
                    x={x + 2}
                    y={y + 2}
                    width={cellW - 4}
                    height={cellH - 4}
                    rx={8}
                    fill={v != null ? cellColor(v) : 'var(--surface-subtle)'}
                    stroke={isActive ? '#867070' : 'transparent'}
                    strokeWidth={1.8}
                  />
                  {v != null && (
                    <text
                      x={x + cellW / 2}
                      y={y + cellH / 2 + 4}
                      textAnchor="middle"
                      fontSize="9.5"
                      fontWeight={500}
                      fill={darkCell ? '#FFFFFF' : '#3E3131'}
                      className="font-mono"
                    >
                      {v >= 1 ? v.toFixed(2) : v.toFixed(3)}
                    </text>
                  )}
                </g>
              )
            })}
          </g>
        ))}
        {cols.map((c, ci) => (
          <text
            key={c}
            x={padL + ci * cellW + cellW / 2}
            y={padT + rows.length * cellH + 18}
            textAnchor="middle"
            fontSize="10.5"
            fill={c % 64 === 0 ? 'var(--heading)' : 'var(--text-muted)'}
            fontWeight={c % 64 === 0 ? 700 : 400}
            className="font-mono"
          >
            {c}
          </text>
        ))}
      </svg>
    </div>
  )
}
