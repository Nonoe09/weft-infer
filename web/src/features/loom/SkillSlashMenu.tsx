// Slash-skill popover anchored to the Loom composer; FixedPopover clamps all four edges.
import type { RefObject } from 'react'

import type { SkillView } from '../../api/desktop'
import { FixedPopover } from '../../components/FixedPopover'
import { useI18n } from '../../i18n'

export function SkillSlashMenu({
  open,
  anchor,
  items,
  active,
  onHover,
  onPick,
  onClose,
}: {
  open: boolean
  anchor: RefObject<HTMLElement | null>
  items: SkillView[]
  active: number
  onHover: (index: number) => void
  onPick: (name: string) => void
  onClose: () => void
}) {
  const { t } = useI18n()
  return (
    <FixedPopover
      open={open}
      anchor={anchor}
      onClose={onClose}
      width={280}
      align="left"
      prefer="top"
      label={t('Skills')}
      className="p-1"
    >
      <div className="px-2 py-1 text-[10px] text-[var(--text-tertiary)]">
        {t('Skills')} · /
      </div>
      {items.map((skill, index) => (
        <button
          key={skill.name}
          type="button"
          onMouseDown={(event) => event.preventDefault()}
          onMouseEnter={() => onHover(index)}
          onClick={() => onPick(skill.name)}
          className={`flex w-full min-w-0 items-start gap-2 rounded-[10px] px-2 py-1.5 text-left transition-colors ${
            index === active ? 'bg-[var(--bg-hover)]' : ''
          }`}
        >
          <span className="min-w-0 flex-1">
            <span className="flex min-w-0 items-center gap-1.5">
              <span className="truncate font-mono text-[11px]">/{skill.name}</span>
              <span className="shrink-0 text-[9px] uppercase tracking-[0.06em] text-[var(--text-tertiary)]">
                {skill.scope === 'workspace' ? t('Workspace') : t('Global')}
              </span>
            </span>
            <span className="block truncate text-[10px] text-[var(--text-tertiary)]">
              {skill.description || '—'}
            </span>
          </span>
        </button>
      ))}
    </FixedPopover>
  )
}
