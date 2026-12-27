import React, { useRef } from 'react'
import { Card } from '../components/ui'

function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}

export function ChartCard({
  title,
  subtitle,
  filename = 'tensorfit_chart',
  controls,
  children,
}: {
  title: string
  subtitle?: string
  filename?: string
  controls?: React.ReactNode
  children: React.ReactNode
}) {
  const bodyRef = useRef<HTMLDivElement>(null)

  const handleExportSvg = () => {
    const svg = bodyRef.current?.querySelector('svg')
    if (!svg) return
    const clone = svg.cloneNode(true) as SVGSVGElement
    clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg')
    const serialized = new XMLSerializer().serializeToString(clone)
    downloadBlob(new Blob([serialized], { type: 'image/svg+xml;charset=utf-8' }), `${filename}.svg`)
  }

  const handleExportPng = () => {
    const svg = bodyRef.current?.querySelector('svg')
    if (!svg) return
    const rect = svg.getBoundingClientRect()
    const serialized = new XMLSerializer().serializeToString(svg)
    const img = new Image()
    const url = URL.createObjectURL(new Blob([serialized], { type: 'image/svg+xml;charset=utf-8' }))
    img.onload = () => {
      const canvas = document.createElement('canvas')
      const scale = 2
      canvas.width = Math.max(1, Math.floor(rect.width * scale))
      canvas.height = Math.max(1, Math.floor(rect.height * scale))
      const ctx = canvas.getContext('2d')
      if (ctx) {
        ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--surface').trim() || '#FFFFFF'
        ctx.fillRect(0, 0, canvas.width, canvas.height)
        ctx.scale(scale, scale)
        ctx.drawImage(img, 0, 0, rect.width, rect.height)
        canvas.toBlob((blob) => {
          if (blob) downloadBlob(blob, `${filename}.png`)
        }, 'image/png')
      }
      URL.revokeObjectURL(url)
    }
    img.src = url
  }

  return (
    <Card className="flex flex-col gap-4">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <h3 className="font-serif-display text-lg font-normal text-[var(--heading)]">{title}</h3>
          {subtitle && <p className="mt-0.5 text-xs text-[var(--text-muted)]">{subtitle}</p>}
        </div>
        <div className="flex shrink-0 items-center gap-1.5">
          {controls}
          <button
            onClick={handleExportSvg}
            title="Export SVG"
            className="rounded-md border border-[var(--border)] px-2 py-1 font-mono text-[10.5px] text-[var(--text-muted)] hover:bg-[#F5EBEB] hover:text-[#4E3E3E] dark:hover:bg-[#282020] cursor-pointer"
          >
            SVG
          </button>
          <button
            onClick={handleExportPng}
            title="Export PNG"
            className="rounded-md border border-[var(--border)] px-2 py-1 font-mono text-[10.5px] text-[var(--text-muted)] hover:bg-[#F5EBEB] hover:text-[#4E3E3E] dark:hover:bg-[#282020] cursor-pointer"
          >
            PNG
          </button>
        </div>
      </div>
      <div ref={bodyRef} className="mt-auto w-full min-h-[260px]">
        {children}
      </div>
    </Card>
  )
}
