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
            aria-label="Message the model"
            placeholder={loaded ? t('dock.placeholderChat') : t('top.noModel')}
            disabled={!loaded}
            onChange={(event) => setText(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault()
                submit()
              }
            }}
          />
          {streaming ? (
            <button type="button" onClick={() => chat.stop()} aria-label={t('dock.stop')} className="loom-send stop">
              <Square size={12} strokeWidth={2.2} />
              <span className="hidden sm:inline">{t('dock.stop')}</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={submit}
              disabled={!loaded || text.trim().length === 0}
              aria-label={t('dock.send')}
              className="loom-send"
            >
              <Send size={12} strokeWidth={2.1} />
              <span className="hidden sm:inline">{t('dock.send')}</span>
            </button>
          )}
        </div>
        <div className="loom-dock-tools">
          <span className="tnum min-w-0 flex-1 truncate px-1 text-[9px] text-[var(--text-tertiary)]" data-no-i18n>
            {loaded ? model : 'engine idle'}
          </span>
          <span className="loom-dock-tool">
            <span>priority</span>
            <span className="tnum" data-no-i18n>{priority}</span>
          </span>
          <span className="flex-1" />
          <span className="hidden text-[9px] text-[var(--text-tertiary)] sm:block">{t('empty.hint')}</span>
        </div>
      </div>
    </div>
  )
}
