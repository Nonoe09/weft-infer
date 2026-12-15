import { isImeComposing } from '../../lib/ime'
import { Send, Square } from 'lucide-react'
import { useState } from 'react'

import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { chat, chatStore } from '../../stores/chat'
import { telemetryStore } from '../../stores/telemetry'

export function Composer() {
  const { streamingId, sessions, activeId } = useStore(chatStore)
  const telemetry = useStore(telemetryStore)
  const { t } = useI18n()
  const [text, setText] = useState('')
  const streaming = streamingId.length > 0
  const loaded = telemetry.data?.state.loaded === true
  const model = telemetry.data?.model ?? ''
  const session = sessions.find((s) => s.id === activeId)
  const priority = session?.params.priority ?? 'agent'

  const submit = (): void => {
    if (streaming || !loaded) return
    const value = text
    setText('')
    void chat.send(value, model)
  }

  return (
    <div className="loom-dockwrap">
      <div className="loom-dock">
        <div className="loom-dock-input">
          <textarea
            value={text}
            rows={1}
            aria-label={t('Message the model')}
            placeholder={loaded ? t('Message, or drop images, PDFs and documents…') : t('No model loaded')}
            disabled={!loaded}
            onChange={(event) => setText(event.target.value)}
            onKeyDown={(event) => {
              if (isImeComposing(event)) return
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault()
                submit()
              }
            }}
          />
          {streaming ? (
            <button type="button" onClick={() => chat.stop()} aria-label={t('Stop')} className="loom-send stop">
              <Square size={12} strokeWidth={2.2} />
              <span className="hidden sm:inline">{t('Stop')}</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={submit}
              disabled={!loaded || text.trim().length === 0}
              aria-label={t('Send')}
              className="loom-send"
            >
              <Send size={12} strokeWidth={2.1} />
              <span className="hidden sm:inline">{t('Send')}</span>
            </button>
          )}
        </div>
        <div className="loom-dock-tools">
          <span className="tnum min-w-0 flex-1 truncate px-1 text-[10px] text-[var(--text-tertiary)]">
            {loaded ? model : t('engine idle')}
          </span>
          <span className="loom-dock-tool">
            <span>{t('priority')}</span>
            <span className="tnum">{t(priority)}</span>
          </span>
          <span className="flex-1" />
          <span className="hidden text-[10px] text-[var(--text-tertiary)] sm:block">{t('Enter to send · Shift+Enter for a newline')}</span>
        </div>
      </div>
    </div>
  )
}
