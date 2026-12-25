// A considered zero state: mark, capability truth, and three useful starts.
import { ArrowUpRight, FolderOpen, ImagePlus, ScanSearch } from 'lucide-react'

import { WeftMark } from '../../components/WeftMark'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { bindWorkspace, desktopStore } from '../../stores/desktop'
import { telemetryStore } from '../../stores/telemetry'

export function LoomZeroState() {
  const { session } = useStore(desktopStore)
  const { data } = useStore(telemetryStore)
  const { t, locale } = useI18n()
  const bound = Boolean(session?.workspace_root)
  const fill = (value: string): void => {
    window.dispatchEvent(new CustomEvent('weft:compose', { detail: value }))
  }
  const model = (data?.model ?? session?.model ?? '').split('/').pop()?.replace(/\.gguf$/i, '')

  return (
    <div className="loom-empty">
      <div className="mb-5 grid h-16 w-16 place-items-center rounded-full bg-[var(--bg-surface)] text-[var(--accent)] shadow-[var(--shadow-card)]">
        <WeftMark size={38} />
      </div>
      <h1 className="text-[22px] font-semibold tracking-[-0.02em] text-[var(--text-primary)]">{t('Weft Loom')}</h1>
      <p className="mt-1 text-[11px] tracking-[0.16em] text-[var(--text-tertiary)] uppercase">
        {locale === 'zh-CN' ? '精工织纬 · v0.2.2' : 'woven with care · v0.2.2'}
      </p>
      <p className="mt-4 max-w-[470px] text-[12px] leading-relaxed text-[var(--text-secondary)]">
        {bound ? t('The agent reads the project, edits surgically, and verifies with real commands.') : t('Ask anything: this session is pure chat. Bind a folder to read, edit, and run code.')}
      </p>

      <div className="mt-4 flex flex-wrap items-center justify-center gap-2 text-[10px] text-[var(--text-tertiary)]">
        {model ? <span className="rounded-full bg-[var(--bg-wash)] px-2.5 py-1">{model}</span> : null}
        <span className="rounded-full bg-[var(--bg-wash)] px-2.5 py-1">
          {data?.vision ? t('This model can see images — attach one below.') : t('This model is text only.')}
        </span>
        <span className="rounded-full bg-[var(--bg-wash)] px-2.5 py-1">
          {bound ? t('Folder bound') : t('Pure chat')}
        </span>
      </div>

      <div className="mt-7 grid w-full max-w-[600px] gap-2 sm:grid-cols-3">
        <button
          type="button"
          className="loom-chip justify-center px-3 py-2.5"
          onClick={() => (bound ? fill('请分析当前目录里的 PDF 论文，并总结核心贡献。') : void bindWorkspace())}
        >
          <FolderOpen size={12} />
          <span className="truncate">{t('Bind a folder and analyse a PDF paper')}</span>
          <ArrowUpRight size={11} className="flex-none opacity-50" />
        </button>
        <button
          type="button"
          className="loom-chip justify-center px-3 py-2.5"
          onClick={() => fill('请审查这份代码，找出可维护性或正确性问题并直接修改。')}
        >
          <ScanSearch size={12} />
          <span className="truncate">{t('Review this codebase and improve it')}</span>
          <ArrowUpRight size={11} className="flex-none opacity-50" />
        </button>
        <button
          type="button"
          className="loom-chip justify-center px-3 py-2.5"
          onClick={() => {
            fill('请解析我上传的图片内容。')
            window.dispatchEvent(new CustomEvent('weft:pick-image'))
          }}
        >
          <ImagePlus size={12} />
          <span className="truncate">{t('Upload an image and describe what it shows')}</span>
          <ArrowUpRight size={11} className="flex-none opacity-50" />
        </button>
      </div>

      <p className="mt-5 text-[10px] text-[var(--text-tertiary)]">{t('Enter to send · Shift+Enter for a newline')}</p>
    </div>
  )
}
