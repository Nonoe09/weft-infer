// Quick-fill presets for the four media ecosystems Studio can drive.
//
// Each preset only sets the fields that actually differ; the user edits the rest. Keeping
// them out of the form file is what keeps both files inside the review budget.

import type { MediaAdapter, MediaCapability } from '../../api/desktop'

export interface MediaPreset {
  id: string
  label: string
  hint: string
  patch: {
    adapter: MediaAdapter
    capability: MediaCapability
    base_url?: string
    model?: string
    binary_path?: string
    extra_json?: string
    is_default_image: boolean
    is_default_video: boolean
  }
}

export const PRESETS: MediaPreset[] = [
  {
    id: 'openai',
    label: 'OpenAI Images',
    hint: 'Any /v1/images/generations gateway',
    patch: {
      adapter: 'openai_images',
      capability: 'image',
      base_url: 'https://api.openai.com',
      model: 'gpt-image-1',
      is_default_image: true,
      is_default_video: false,
    },
  },
  {
    id: 'comfy',
    label: 'ComfyUI',
    hint: 'FLUX / SD3.5 / Wan2.1 graphs',
    patch: {
      adapter: 'comfyui',
      capability: 'both',
      base_url: 'http://127.0.0.1:8188',
      model: 'sd_xl_base_1.0.safetensors',
      is_default_image: true,
      is_default_video: false,
    },
  },
  {
    id: 'async',
    label: 'Async Video',
    hint: 'submit → poll → download gateway',
    patch: {
      adapter: 'async_video_http',
      capability: 'video',
      base_url: '',
      extra_json: '{\n  "submit_url": "",\n  "status_url": "",\n  "id_path": "id",\n  "status_path": "status"\n}',
      is_default_image: false,
      is_default_video: true,
    },
  },
  {
    id: 'sd',
    label: 'Local sd.cpp',
    hint: 'stable-diffusion.cpp on this machine',
    patch: {
      adapter: 'local_sd_cli',
      capability: 'image',
      base_url: '',
      model: '',
      binary_path: 'sd',
      extra_json: '{\n  "model_path": "/path/to/model.gguf"\n}',
      is_default_image: true,
      is_default_video: false,
    },
  },
]

