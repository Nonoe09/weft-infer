// Thinking mode control with a capability hint when a local Weft model does not support
// native reasoning (e.g. Qwen2.5-VL-7B). External OpenAI-compatible profiles stay active.
import { Brain } from 'lucide-react'
import { useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'

import type { ThinkingMode } from '../../api/desktop'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { activeProfile, desktopStore, updateActiveSession } from '../../stores/desktop'
import { telemetryStore } from '../../stores/telemetry'

const LABEL: Record<ThinkingMode, 'Auto' | 'Think' | 'Direct'> = {
  auto: 'Auto',
  on: 'Think',
  off: 'Direct',
}
const ORDER: ThinkingMode[] = ['auto', 'on', 'off']

export function ThinkingControl() {
  const { t } = useI18n()
  const { session } = useStore(desktopStore)
  const telemetry = useStore(telemetryStore)
  const [hint, setHint] = useState(false)
  const buttonRef = useRef<HTMLButtonElement>(null)
  const [pos, setPos] = useState<{ left: number; bottom: number } | null>(null)
  const think = session?.thinking_mode ?? 'auto'
  const profile = activeProfile()
  const kind = profile?.kind ?? 'weft'
  const unsupported = kind === 'weft' && telemetry.data?.thinking === false
  const hintText = t(
    'The current model does not support thinking. Switch to Qwen3 / DeepSeek-R1 or an external reasoning model to enable it.',
  )

  useLayoutEffect(() => {
    if (!hint || !buttonRef.current) {
      setPos(null)
      return
    }
    const rect = buttonRef.current.getBoundingClientRect()
    const width = Math.min(300, window.innerWidth - 24)
    const left = Math.max(12, Math.min(window.innerWidth - width - 12, rect.left))
    setPos({ left, bottom: window.innerHeight - rect.top + 10 })
  }, [hint])

  const toggle = (): void => {
    if (unsupported) {
      setHint(true)
      return
    }
    const next = ORDER[(ORDER.indexOf(think) + 1) % ORDER.length]!
    void updateActiveSession({ thinking_mode: next })
  }

  return (
    <span
      className="loom-think-control"
      onMouseEnter={() => {
        if (unsupported) setHint(true)
      }}
      onMouseLeave={() => {
        if (unsupported) setHint(false)
      }}
    >
      <button
        ref={buttonRef}
        type="button"
        className={`loom-dock-tool${unsupported ? ' is-unsupported' : ''}`}
        aria-label={t('Thinking mode')}
        aria-disabled={unsupported}
        aria-describedby={hint ? 'weft-think-hint' : undefined}
        title={unsupported ? hintText : `${t('Thinking mode')} · ${t(LABEL[think])}`}
        onClick={toggle}
      >
        <Brain size={12} strokeWidth={1.7} />
        <span className="loom-tooltext">{t(LABEL[think])}</span>
      </button>
      {hint && unsupported && pos
        ? createPortal(
            <div
              id="weft-think-hint"
              role="tooltip"
              className="loom-think-hint"
              style={{ position: 'fixed', left: pos.left, bottom: pos.bottom }}
            >
              {hintText}
            </div>,
            document.body,
          )
        : null}
    </span>
  )
}
