// Maps raw engine load failures to a short, actionable bilingual hint.
import { t } from '../i18n'

export function loadFailureAdvice(error: string): string {
  const text = error.toLowerCase()
  if (text.includes('weight exceeds vram budget') || text.includes('weights alone')) {
    return t(
      'The model weights alone exceed the VRAM budget. Raise the budget or free GPU memory, or choose a smaller/quantized checkpoint.',
    )
  }
  if (
    text.includes('vram') ||
    text.includes('budget') ||
    text.includes('exceeds') ||
    text.includes('out of memory') ||
    text.includes('insufficient')
  ) {
    return t(
      'Not enough VRAM for these weights. Enable tiered KV, lower max_seq_len, or choose a smaller/quantized model.',
    )
  }
  if (text.includes('not supported') || text.includes('unsupported') || text.includes('sparsemoe')) {
    return t(
      'This architecture or quantization is not supported by the current backend. Choose a supported GGUF or 4-bit AWQ/GPTQ checkpoint.',
    )
  }
  return t('Adjust the load options in Models (lower max_seq_len, enable tiered KV) or pick a smaller model, then retry.')
}
