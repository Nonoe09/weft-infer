// Pre-flight vision capability hint: warns before sending an image to a text-only model
// and offers a one-click hot switch to a local model that ships an mmproj encoder.
import { Eye } from 'lucide-react'
import { useState } from 'react'

import { Button } from '../../components/controls'
import { useI18n } from '../../i18n'
import { useStore } from '../../stores/createStore'
import { catalogStore, loadModel } from '../../stores/catalog'
import { activeProfile, updateActiveSession } from '../../stores/desktop'
import { telemetryStore } from '../../stores/telemetry'

export function VisionHint({ hasImage }: { hasImage: boolean }) {
  const { t } = useI18n()
  const telemetry = useStore(telemetryStore)
  const { models } = useStore(catalogStore)
  const [busy, setBusy] = useState(false)
  const profile = activeProfile()
  const kind = profile?.kind ?? 'weft'
  const unsupported = hasImage && kind === 'weft' && telemetry.data?.vision === false
  if (!unsupported) return null
  const visionModel = models.find((model) => model.has_mmproj === true || model.vision === true)
  const switchToVision = async (): Promise<void> => {
    if (!visionModel || busy) return
    setBusy(true)
    const ok = await loadModel(visionModel.path)
    if (ok) await updateActiveSession({ model: visionModel.id })
    setBusy(false)
  }
  return (
    <div
      data-testid="vision-hint"
      className="mt-1.5 flex flex-wrap items-center gap-2 rounded-[var(--radius-sm)] border border-[var(--border-strong)] bg-[var(--amber-wash)] px-2 py-1.5 text-[11px]"
    >
      <Eye size={12} strokeWidth={1.7} className="flex-none text-[var(--approx)]" />
      <span className="min-w-0 flex-1 text-[var(--text-primary)]">
        {t('This model does not support images')}
      </span>
      {visionModel ? (
        <Button
          variant="secondary"
          className="flex-none"
          disabled={busy}
          data-testid="switch-vision-model"
          title={visionModel.id}
          onClick={() => void switchToVision()}
        >
          {busy ? t('Loading…') : t('Switch to vision model')}
        </Button>
      ) : null}
    </div>
  )
}
