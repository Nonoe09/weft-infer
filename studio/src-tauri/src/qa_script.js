// Real-webview end-to-end driver for Checkpoint 5A: multimodal input and media generation.
//
// Everything here goes through the shipped bridge (`window.__TAURI__.core.invoke` and
// `event.listen`) and the real UI: no stubbed IPC, no injected fake state. The only mocks
// are the HTTP servers on the other end of a provider URL.

(async () => {
  const tauri = window.__TAURI__
  const CFG = __CONFIG__
  const report = { ok: false, phases: {}, errors: [] }
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
  const record = (error) => report.errors.push(String((error && error.message) || error))
  // Phase boundaries are flushed to disk: if a step wedges, the report still says where.
  const save = async () => {
    try {
      report.saved_at = new Date().toISOString()
      await window.__TAURI__.core.invoke('qa_log', { payload: report })
    } catch (error) {
      record(error)
    }
  }
  const waitFor = async (fn, timeoutMs) => {
    const started = Date.now()
    while (Date.now() - started < timeoutMs) {
      try {
        const value = fn()
        if (value) return value
      } catch (error) {
        record(error)
      }
      await sleep(120)
    }
    return null
  }
  const typeInto = (element, value) => {
    const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set
    setter.call(element, value)
    element.dispatchEvent(new Event('input', { bubbles: true }))
  }
  const composer = () => document.querySelector('textarea[aria-label="Message the agent"]')
  const buttonByText = (text) =>
    Array.from(document.querySelectorAll('button')).find((b) => (b.textContent || '').trim() === text) || null

  const send = async (events, sessionId, prompt, index, timeoutMs) => {
    const field = await waitFor(composer, 20000)
    if (!field) throw new Error('composer missing')
    typeInto(field, prompt)
    await sleep(150)
    field.dispatchEvent(
      new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, bubbles: true, cancelable: true }),
    )
    const ends = () => events.filter((e) => e && e.type === 'turn_end' && e.session_id === sessionId)
    return await waitFor(() => (ends().length > index ? ends()[index] : null), timeoutMs)
  }
  const tools = (events, sessionId) =>
    events
      .filter((e) => e && e.type === 'tool' && e.session_id === sessionId)
      .map((e) => ({
        name: e.tool.name,
        status: e.tool.status,
        decision: e.tool.decision,
        media: e.tool.media || null,
        output: (e.tool.output || '').slice(0, 200),
      }))

  window.addEventListener('error', (event) => record(event.error || event.message))
  window.addEventListener('unhandledrejection', (event) => record(event.reason))

  try {
    if (!tauri || !tauri.core || !tauri.event) throw new Error('Tauri bridge missing')
    const events = []
    const jobs = []
    let turn = 0
    await tauri.event.listen('agent:event', (frame) => events.push(frame && frame.payload))
    await tauri.event.listen('media:job_update', (frame) => jobs.push(frame && frame.payload))

    report.host = await tauri.core.invoke('host_info')
    const sessions = await tauri.core.invoke('session_list', { query: null })
    const session = sessions[0]
    if (!session) throw new Error('no session at boot')
    const sessionId = session.id
    await tauri.core.invoke('session_update', {
      id: sessionId,
      patch: { workspace_root: CFG.workspace, permission_mode: 'auto_edit', model: '' },
    })
    await sleep(800)
    report.phases.session = { id: sessionId, mode: 'auto_edit' }

    // ---------------------------------------------------------------- 1. vision input
    const bytes = Uint8Array.from(atob(CFG.png_b64), (c) => c.charCodeAt(0))
    const file = new File([bytes], 'qa-shot.png', { type: 'image/png' })
    const picker = document.querySelector('input[type="file"]')
    report.phases.picker_present = Boolean(picker)
    if (!picker) throw new Error('image picker missing in the composer')
    const transfer = new DataTransfer()
    transfer.items.add(file)
    picker.files = transfer.files
    picker.dispatchEvent(new Event('change', { bubbles: true }))
    const strip = await waitFor(() => document.querySelector('img[alt="qa-shot.png"]'), 20000)
    report.phases.strip_thumbnail = Boolean(strip)
    report.phases.strip_size = strip ? `${strip.clientWidth}x${strip.clientHeight}` : ''
    await save()

    const endVision = await send(events, sessionId, '这张图里有什么？请直接描述。', turn++, 120000)
    report.phases.vision_turn = endVision ? { status: endVision.status, error: endVision.error } : { timeout: true }
    await sleep(1200)
    const detail = await tauri.core.invoke('session_get', { id: sessionId })
    const assistant = detail.messages.filter((m) => m.role === 'assistant')
    const reply = (assistant[assistant.length - 1] || {}).content || ''
    report.phases.vision_reply = reply.slice(0, 200)
    report.phases.mock_saw_image = reply.includes('[vision=yes]')
    const user = detail.messages.filter((m) => m.role === 'user').slice(-1)[0] || {}
    report.phases.user_attachments = (user.attachments || []).map((a) => ({
      kind: a.kind,
      mime: a.mime,
      rel_path: a.rel_path,
      width: a.width,
      height: a.height,
      bytes: a.bytes,
    }))
    report.phases.attachment_meta_ok =
      (user.attachments || []).length === 1 &&
      user.attachments[0].mime === 'image/png' &&
      user.attachments[0].width === 4 &&
      !JSON.stringify(user.attachments[0]).includes('base64')

    const bubble = await waitFor(() => document.querySelector('img[alt="qa-shot.png"]'), 15000)
    report.phases.bubble_thumbnail = Boolean(bubble)
    if (bubble) bubble.click()
    const lightbox = await waitFor(() => document.querySelector('[aria-label="Image preview"]'), 6000)
    report.phases.lightbox_open = Boolean(lightbox)
    report.phases.lightbox_src = lightbox ? ((lightbox.querySelector('img') || {}).src || '').slice(0, 22) : ''
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))
    await sleep(400)
    report.phases.lightbox_closed = !document.querySelector('[aria-label="Image preview"]')
    await save()

    // ---------------------------------------------------------------- 2a. generate_image
    const endImage = await send(events, sessionId, '请调用 generate_image 画一座灯塔。', turn++, 180000)
    report.phases.image_turn = endImage ? { status: endImage.status, error: endImage.error } : { timeout: true }
    await sleep(1500)
    const imageTool = tools(events, sessionId).find((t) => t.name === 'generate_image')
    report.phases.image_tool = imageTool || null
    const imageRel = imageTool && imageTool.media ? imageTool.media.rel_path : ''
    report.phases.image_rel = imageRel
    report.phases.image_data_url = imageRel
      ? await tauri.core
          .invoke('attachment_read_data_url', { path: imageRel, workspaceRoot: CFG.workspace })
          .then((url) => url.slice(0, 22))
          .catch((error) => `ERROR ${String(error)}`)
      : ''
    report.phases.image_mime = imageTool && imageTool.media ? imageTool.media.mime : ''
    await sleep(800)
    report.phases.image_cards = Array.from(document.querySelectorAll('img'))
      .filter((img) => (img.alt || '').includes('.png'))
      .map((img) => ({ alt: img.alt, w: img.clientWidth, h: img.clientHeight }))
      .slice(-4)

    // A reload must still render the artefact: it is attached to the assistant row.
    const afterImage = await tauri.core.invoke('session_get', { id: sessionId })
    report.phases.assistant_attachment_rows = afterImage.messages
      .filter((m) => (m.attachments || []).length > 0)
      .map((m) => ({ role: m.role, kind: m.attachments[0].kind, rel_path: m.attachments[0].rel_path }))
    await save()

    // ---------------------------------------------------------------- 2b. generate_video
    await tauri.core.invoke('session_update', { id: sessionId, patch: { permission_mode: 'ask' } })
    await sleep(600)
    const beforeTools = tools(events, sessionId).length
    const videoEnd = send(events, sessionId, '请调用 generate_video 生成一段海浪视频。', turn++, 240000)
    const approve = await waitFor(() => buttonByText('Approve'), 60000)
    report.phases.approval_shown = Boolean(approve)
    const dialog = document.querySelector('[role="dialog"]')
    report.phases.approval_text = ((dialog && dialog.innerText) || '').slice(0, 400)
    if (approve) approve.click()
    const endVideo = await videoEnd
    report.phases.video_turn = endVideo ? { status: endVideo.status, error: endVideo.error } : { timeout: true }
    await sleep(1500)
    const videoTool = tools(events, sessionId)
      .slice(beforeTools)
      .find((t) => t.name === 'generate_video')
    report.phases.video_tool = videoTool || null
    report.phases.video_decision = videoTool ? videoTool.decision : ''
    const videoRel = videoTool && videoTool.media ? videoTool.media.rel_path : ''
    report.phases.video_rel = videoRel
    report.phases.video_data_url = videoRel
      ? await tauri.core
          .invoke('media_read_data_url', { path: videoRel, workspaceRoot: CFG.workspace })
          .then((url) => url.slice(0, 24))
          .catch((error) => `ERROR ${String(error)}`)
      : ''
    const videoEl = await waitFor(() => document.querySelector('video[controls]'), 15000)
    report.phases.video_element = Boolean(videoEl)
    report.phases.video_src = videoEl ? (videoEl.currentSrc || videoEl.src || '').slice(0, 24) : ''
    report.phases.video_ready_state = videoEl ? videoEl.readyState : -1
    report.phases.job_updates = jobs.map((j) => ({ status: j.status, progress: j.progress, kind: j.kind })).slice(-8)
    report.phases.progress_seen = jobs.some((j) => j.status === 'running') && jobs.some((j) => j.status === 'done')

    // ---------------------------------------------------------------- 3. 102 regression
    if (CFG.text_profile_id) {
      await tauri.core.invoke('profile_activate', { id: CFG.text_profile_id })
      await tauri.core.invoke('session_update', {
        id: sessionId,
        patch: { profile_id: CFG.text_profile_id, model: '', workspace_root: '', permission_mode: 'ask' },
      })
      await sleep(2500)
      const before = tools(events, sessionId).length
      const endText = await send(events, sessionId, '你好，请用一句话介绍你自己。', turn++, 180000)
      report.phases.text_turn = endText ? { status: endText.status, error: endText.error } : { timeout: true }
      await sleep(1200)
      const textDetail = await tauri.core.invoke('session_get', { id: sessionId })
      const replies = textDetail.messages.filter((m) => m.role === 'assistant')
      report.phases.text_reply = ((replies[replies.length - 1] || {}).content || '').slice(0, 240)
      report.phases.text_tool_count = tools(events, sessionId).length - before
      const views = ['Workspace', 'Models', 'Cluster', 'Monitor', 'Connect']
      report.phases.views = {}
      for (const name of views) {
        const tab = buttonByText(name)
        if (!tab) {
          report.phases.views[name] = 'missing'
          continue
        }
        tab.click()
        await sleep(900)
        report.phases.views[name] = (document.body.innerText || '').trim().length > 40 ? 'ok' : 'empty'
      }
      const back = buttonByText('Workspace')
      if (back) back.click()
      await sleep(400)
    }

    report.phases.overflow = {
      page_overflows: document.body.scrollWidth > window.innerWidth + 1,
      viewport: window.innerWidth,
    }
    report.ok = true
  } catch (error) {
    record(error)
  } finally {
    try {
      report.done = true
      await window.__TAURI__.core.invoke('qa_log', { payload: report })
    } catch (error) {
      report.errors.push(`qa_log: ${String(error)}`)
    }
  }
})()
