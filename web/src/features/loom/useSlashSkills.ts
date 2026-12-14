// Line-start `/skill-name` autocomplete state for the Loom dock.
import { useEffect, useMemo, useState, type KeyboardEvent } from 'react'

import { desktop, type SkillView } from '../../api/desktop'

export interface SlashSkills {
  items: SkillView[]
  open: boolean
  active: number
  setActive: (index: number) => void
  handleKey: (event: KeyboardEvent<HTMLTextAreaElement>) => boolean
  close: () => void
}

export function useSlashSkills(
  text: string,
  workspaceRoot: string,
  onPick: (name: string) => void,
): SlashSkills {
  const [skills, setSkills] = useState<SkillView[]>([])
  const [active, setActive] = useState(0)
  const [dismissed, setDismissed] = useState(false)
  const query = text.startsWith('/') && !/\s/.test(text) ? text.slice(1) : null

  useEffect(() => {
    let moved = false
    const load = (): void => {
      void desktop.skills.list(workspaceRoot).then(
        (rows) => {
          if (!moved) setSkills(rows)
        },
        () => {
          if (!moved) setSkills([])
        },
      )
    }
    load()
    window.addEventListener('weft:skills-changed', load)
    return () => {
      moved = true
      window.removeEventListener('weft:skills-changed', load)
    }
  }, [workspaceRoot])

  useEffect(() => {
    setActive(0)
    setDismissed(false)
  }, [query])

  const items = useMemo(() => {
    if (query === null) return []
    const needle = query.toLowerCase()
    return skills
      .filter((skill) => skill.enabled)
      .filter(
        (skill) =>
          !needle ||
          skill.name.toLowerCase().includes(needle) ||
          skill.description.toLowerCase().includes(needle),
      )
      .slice(0, 8)
  }, [skills, query])

  const open = query !== null && !dismissed && items.length > 0
  const handleKey = (event: KeyboardEvent<HTMLTextAreaElement>): boolean => {
    if (!open) return false
    if (event.key === 'ArrowDown') {
      event.preventDefault()
      setActive((active + 1) % items.length)
      return true
    }
    if (event.key === 'ArrowUp') {
      event.preventDefault()
      setActive((active - 1 + items.length) % items.length)
      return true
    }
    if (event.key === 'Enter' && !event.nativeEvent.isComposing) {
      event.preventDefault()
      const chosen = items[Math.min(active, items.length - 1)]
      if (chosen) onPick(chosen.name)
      return true
    }
    if (event.key === 'Escape') {
      event.preventDefault()
      setDismissed(true)
      return true
    }
    return false
  }

  return { items, open, active, setActive, handleKey, close: () => setDismissed(true) }
}
