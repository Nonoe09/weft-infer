// Sidebar session search with one-click clear and Escape-to-clear (IME safe).
import { Search } from 'lucide-react'

import { useI18n } from '../../i18n'
import { isImeComposing } from '../../lib/ime'

export function SidebarSearch({
  query,
  onChange,
}: {
  query: string
  onChange: (value: string) => void
}) {
  const { t } = useI18n()
  return (
    <div className="loom-search">
      <Search size={11} strokeWidth={1.7} />
      <input
        aria-label={t('Search sessions and messages')}
        placeholder={t('Search sessions')}
        value={query}
        style={query ? { paddingRight: 28 } : undefined}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={(event) => {
          if (isImeComposing(event)) return
          if (event.key === 'Escape' && query.length > 0) {
            event.preventDefault()
            event.stopPropagation()
            onChange('')
          }
        }}
      />
      {query.length > 0 ? (
        <button
          type="button"
          aria-label={t('Clear search')}
          title={t('Clear search')}
          data-testid="clear-search"
          onClick={() => onChange('')}
          className="loom-search-clear"
        >
          ×
        </button>
      ) : null}
    </div>
  )
}
