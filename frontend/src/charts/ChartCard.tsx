import React, { useRef } from 'react'
import { Download } from 'lucide-react'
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
        ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--surface-solid').trim() || '#FFFFFF'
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
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-[15px] font-semibold tracking-tight text-[var(--heading)]">{title}</h3>
          {subtitle && <p className="mt-0.5 text-xs text-[var(--text-muted)]">{subtitle}</p>}
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          {controls}
          <button
            onClick={handleExportSvg}
            title="Export chart as SVG"
            className="inline-flex items-center gap-1 rounded-full border border-[#E4D0D0] bg-[#F5EBEB] dark:bg-[#2D2323] dark:border-[#E4D0D0]/20 px-2.5 py-1 text-[11px] font-medium text-[#5C4949] dark:text-[#F5EBEB] transition hover:bg-[#867070] hover:text-white hover:border-[#867070] active:scale-[0.96] cursor-pointer"
          >
            <Download className="h-3 w-3" /> SVG
          </button>
          <button
            onClick={handleExportPng}
            title="Export chart as PNG"
            className="inline-flex items-center gap-1 rounded-full border border-[#E4D0D0] bg-[#F5EBEB] dark:bg-[#2D2323] dark:border-[#E4D0D0]/20 px-2.5 py-1 text-[11px] font-medium text-[#5C4949] dark:text-[#F5EBEB] transition hover:bg-[#D5B4B4] hover:text-[#3E3131] hover:border-[#D5B4B4] active:scale-[0.96] cursor-pointer"
          >
            <Download className="h-3 w-3" /> PNG
          </button>
        </div>
      </div>
      <div ref={bodyRef} className="w-full min-h-[260px]">
        {children}
      </div>
    </Card>
  )
}
