import { Field, Select, TextInput } from '../../components/controls'
import { useStore } from '../../stores/createStore'
import { chat, chatStore } from '../../stores/chat'
import type { Priority } from '../../api/types'

/** Per-session request parameters; every field maps to a real chat request value. */
export function SessionParams() {
  const { sessions, activeId } = useStore(chatStore)
  const session = sessions.find((s) => s.id === activeId)
  if (!session) return null
  const { params } = session
  return (
    <div className="flex flex-col gap-2 border-t border-[var(--border-subtle)] px-2 py-2">
      <Field label="System prompt">
        <textarea
          value={params.system}
          rows={2}
          aria-label="System prompt"
          onChange={(event) => chat.updateParams({ system: event.target.value })}
          className="scroll-y w-full resize-y rounded-[var(--radius-sm)] border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-2 py-1 text-[12px] outline-none transition-colors focus:border-[var(--border-strong)]"
        />
      </Field>
      <div className="grid grid-cols-2 gap-2">
        <Field label="temperature" hint={params.temperature.toFixed(2)}>
          <input
            type="range"
            min={0}
            max={1.5}
            step={0.05}
            value={params.temperature}
            aria-label="temperature"
            onChange={(event) => chat.updateParams({ temperature: Number(event.target.value) })}
          />
        </Field>
        <Field label="top_p" hint={params.top_p.toFixed(2)}>
          <input
            type="range"
            min={0.1}
            max={1}
            step={0.05}
            value={params.top_p}
            aria-label="top_p"
            onChange={(event) => chat.updateParams({ top_p: Number(event.target.value) })}
          />
        </Field>
      </div>
      <div className="grid grid-cols-2 gap-2">
        <Field label="max_tokens">
          <TextInput
            type="number"
            min={1}
            max={4096}
            value={params.max_tokens}
            onChange={(event) => chat.updateParams({ max_tokens: Number(event.target.value) || 1 })}
          />
        </Field>
        <Field label="X-Weft-Priority">
          <Select
            value={params.priority}
            onChange={(event) => chat.setPriority(event.target.value as Priority)}
          >
            <option value="interactive">interactive</option>
            <option value="agent">agent</option>
            <option value="background">background</option>
          </Select>
        </Field>
      </div>
      <p className="text-[10px] leading-relaxed text-[var(--text-tertiary)]">
        Priority is sent as a request field and echoed in{' '}
        <span className="font-mono">X-Weft-Priority</span>.
      </p>
    </div>
  )
}
