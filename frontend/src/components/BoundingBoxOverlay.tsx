import React, { useEffect, useState } from 'react'

interface BoundingBoxOverlayProps {
  containerRef: React.RefObject<HTMLElement | null>
  boxXyxy: number[] | null | undefined
  mediaWidth: number
  mediaHeight: number
  label?: string | null
  confidence?: number | null
  mirrored?: boolean
  accentColor?: string
}

interface BoxLayout {
  left: number
  top: number
  width: number
  height: number
}

/**
 * Renders an aligned bounding box over an `object-contain` <img> or <video> element.
 * Always isolated in `dir="ltr"` so RTL pages do not flip pixel coordinates.
 */
export const BoundingBoxOverlay: React.FC<BoundingBoxOverlayProps> = ({
  containerRef,
  boxXyxy,
  mediaWidth,
  mediaHeight,
  label,
  confidence,
  mirrored = false,
  accentColor = '#2dd4bf',
}) => {
  const [layout, setLayout] = useState<BoxLayout | null>(null)

  useEffect(() => {
    const el = containerRef.current
    if (!el || !boxXyxy || boxXyxy.length !== 4 || mediaWidth <= 0 || mediaHeight <= 0) {
      setLayout(null)
      return
    }

    const compute = () => {
      const cw = el.clientWidth
      const ch = el.clientHeight
      if (cw <= 0 || ch <= 0) {
        setLayout(null)
        return
      }
      const scale = Math.min(cw / mediaWidth, ch / mediaHeight)
      const renderW = mediaWidth * scale
      const renderH = mediaHeight * scale
      const offsetX = (cw - renderW) / 2
      const offsetY = (ch - renderH) / 2

      const [rawX1, rawY1, rawX2, rawY2] = boxXyxy
      const x1 = Math.max(0, Math.min(mediaWidth, rawX1))
      const y1 = Math.max(0, Math.min(mediaHeight, rawY1))
      const x2 = Math.max(0, Math.min(mediaWidth, rawX2))
      const y2 = Math.max(0, Math.min(mediaHeight, rawY2))

      const boxW = (x2 - x1) * scale
      const boxH = (y2 - y1) * scale
      if (boxW <= 1 || boxH <= 1) {
        setLayout(null)
        return
      }

      const left = mirrored
        ? offsetX + (mediaWidth - x2) * scale
        : offsetX + x1 * scale
      const top = offsetY + y1 * scale

      setLayout({ left, top, width: boxW, height: boxH })
    }

    compute()
    const observer = new ResizeObserver(compute)
    observer.observe(el)
    return () => observer.disconnect()
  }, [containerRef, boxXyxy, mediaWidth, mediaHeight, mirrored])

  if (!layout) return null

  const badgeText = label
    ? confidence != null
      ? `${label} ${Math.round(confidence * 100)}%`
      : label
    : 'Egg'

  return (
    <div
      dir="ltr"
      data-testid="bbox-overlay"
      className="pointer-events-none absolute inset-0 overflow-hidden"
    >
      <div
        className="absolute rounded-lg transition-[left,top,width,height] duration-100 ease-out"
        style={{
          left: `${layout.left}px`,
          top: `${layout.top}px`,
          width: `${layout.width}px`,
          height: `${layout.height}px`,
          border: `2px solid ${accentColor}`,
          boxShadow: `0 0 0 1px rgba(8,13,20,0.45), inset 0 0 16px ${accentColor}22`,
        }}
      >
        {/* Corner brackets */}
        <span
          className="absolute -top-0.5 -left-0.5 h-3 w-3 rounded-tl-sm border-t-[3px] border-l-[3px]"
          style={{ borderColor: accentColor }}
        />
        <span
          className="absolute -top-0.5 -right-0.5 h-3 w-3 rounded-tr-sm border-t-[3px] border-r-[3px]"
          style={{ borderColor: accentColor }}
        />
        <span
          className="absolute -bottom-0.5 -left-0.5 h-3 w-3 rounded-bl-sm border-b-[3px] border-l-[3px]"
          style={{ borderColor: accentColor }}
        />
        <span
          className="absolute -bottom-0.5 -right-0.5 h-3 w-3 rounded-br-sm border-b-[3px] border-r-[3px]"
          style={{ borderColor: accentColor }}
        />

        {/* Label pill */}
        <div
          className="absolute -top-6 left-0 inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] font-semibold tracking-wide text-slate-950 shadow-sm whitespace-nowrap"
          style={{ backgroundColor: accentColor }}
        >
          <span>{badgeText}</span>
        </div>
      </div>
    </div>
  )
}
