import { useI18n } from '../i18n'

export function LocaleButton({ compact = false }: { compact?: boolean }) {
  const { locale, toggle, t } = useI18n()
  return (
    <button
      type="button"
      onClick={toggle}
      className="loom-pill"
      aria-label="Toggle language"
      title={t('sidebar.language')}
    >
      {compact ? <span>{locale === 'zh-CN' ? '中' : 'EN'}</span> : <span>{locale === 'zh-CN' ? '中 / EN' : 'EN / 中'}</span>}
    </button>
  )
}
