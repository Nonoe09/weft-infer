// Real-webview end-to-end driver for Checkpoint 4B-1.
//
// Everything here goes through the shipped bridge (`window.__TAURI__.core.invoke` and
// `event.listen`) and the real UI: no stubbed IPC, no injected fake state.

(async () => {
  const tauri = window.__TAURI__
  const report = { ok: false, phases: {}, errors: [] }
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
  const record = (error) => report.errors.push(String((error && error.message) || error))
  const waitFor = async (fn, timeoutMs) => {
    const started = Date.now()
    while (Date.now() - started < timeoutMs) {
      try {
        const value = fn()
        if (value) return value
      } catch (error) {
        record(error)
      }
      await sleep(150)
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
  const buttonsText = () => Array.from(document.querySelectorAll('button')).map((b) => (b.textContent || '').trim())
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
  const toolEvents = (events, sessionId) =>
    events.filter((e) => e && e.type === 'tool' && e.session_id === sessionId).map((e) => ({
      name: e.tool.name,
      status: e.tool.status,
      decision: e.tool.decision,
      output: (e.tool.output || '').slice(0, 240),
    }))
  const approveIfAsked = async (events, sessionId) => {
    const approval = await waitFor(() => buttonByText('Approve'), 120000)
    report.phases.mcp_approval_modal = Boolean(approval)
    if (approval) {
      const dialog = document.querySelector('[role="dialog"]')
      report.phases.mcp_approval_text = ((dialog && dialog.innerText) || '').slice(0, 300)
      approval.click()
    }
  }
  const activateViaUi = async (name) => {
    const pill = Array.from(document.querySelectorAll('button')).find(
      (b) => typeof b.title === 'string' && b.title.includes(' · '),
    )
    if (!pill) throw new Error('profile pill missing')
    pill.click()
    await sleep(400)
    const rows = Array.from(document.querySelectorAll('button')).filter((b) =>
      (b.textContent || '').includes('http'),
    )
    const row = rows.find((b) => (b.textContent || '').includes(name))
    if (!row) {
      report.phases.pill_rows = rows.map((b) => (b.textContent || '').trim().slice(0, 60))
      pill.click()
      throw new Error(`profile row "${name}" missing`)
    }
    row.click()
    await sleep(1800)
  }

  const overflowCheck = () => {
    const scroller = document.querySelector('.scroll-y.min-h-0.flex-1')
    const bubbles = Array.from(document.querySelectorAll('.md'))
    const widest = bubbles.reduce((max, node) => Math.max(max, node.getBoundingClientRect().right), 0)
    return {
      page_overflows: document.body.scrollWidth > window.innerWidth + 1,
      bubble_right: Math.round(widest),
      viewport: window.innerWidth,
      pre_scrollable: Array.from(document.querySelectorAll('.md pre')).every(
        (pre) => pre.scrollWidth <= pre.clientWidth + 1 || getComputedStyle(pre).overflowX === 'auto',
      ),
      scroller_ok: Boolean(scroller),
    }
  }

  window.addEventListener('error', (event) => record(event.error || event.message))
  window.addEventListener('unhandledrejection', (event) => record(event.reason))

  try {
    if (!tauri || !tauri.core || !tauri.event) throw new Error('Tauri bridge missing')
    const events = []
    let turn = 0
    await tauri.event.listen('agent:event', (frame) => events.push(frame && frame.payload))

    report.host = await tauri.core.invoke('host_info')
    const profiles = await tauri.core.invoke('profile_list')
    report.phases.profiles = profiles.map((p) => ({ name: p.name, kind: p.kind, active: p.is_active }))

    const sessions = await tauri.core.invoke('session_list', { query: null })
    const session = sessions[0]
    if (!session) throw new Error('no session at boot')
    const sessionId = session.id
    await tauri.core.invoke('session_update', {
      id: sessionId,
      patch: {
        workspace_root: __WORKSPACE__,
        permission_mode: 'auto_edit',
        model: '',
        system_prompt:
          'You are a tool-using engineer. When the user names a tool or asks for an action, call the tool immediately; never ask for confirmation and never print a call as text.',
      },
    })
    await sleep(600)

    // ---- phase 1: absolute path inside the workspace, no false escape
    const absTarget = __WORKSPACE__ + '/abs.txt'
    const end1 = await send(
      events,
      sessionId,
      `请用绝对路径 ${absTarget} 在当前目录创建 abs.txt，写入三行内容`,
      turn++,
      240000,
    )
    report.phases.abs_turn = end1 ? { status: end1.status, error: end1.error } : { timeout: true }
    report.phases.abs_tools = toolEvents(events, sessionId)
    try {
      report.phases.abs_file = await tauri.core.invoke('qa_read_file', { path: 'abs.txt' })
    } catch (error) {
      report.phases.abs_file = `ERROR ${String(error)}`
    }
    report.phases.overflow = overflowCheck()

    // ---- phase 1b: a paper in the folder, and the prompt never names a file
    const entriesBadge = () => {
      const node = Array.from(document.querySelectorAll('span')).find((s) =>
        /^\d+ entries$/.test((s.textContent || '').trim()),
      )
      return node ? (node.textContent || '').trim() : ''
    }
    const toolsBefore = toolEvents(events, sessionId).length
    const endPdf = await send(
      events,
      sessionId,
      '工作区有一篇论文，读一下分析这个论文的核心是什么',
      turn++,
      240000,
    )
    report.phases.pdf_turn = endPdf ? { status: endPdf.status, error: endPdf.error } : { timeout: true }
    await sleep(1500)
    report.phases.pdf_tools = toolEvents(events, sessionId)
      .slice(toolsBefore)
      .map((t) => ({ name: t.name, status: t.status, output: (t.output || '').slice(0, 160) }))
    report.phases.pdf_entries_badge = entriesBadge()
    const detail = await tauri.core.invoke('session_get', { id: sessionId })
    const pdfReply = (detail.messages.filter((m) => m.role === 'assistant').slice(-1)[0] || {}).content || ''
    report.phases.pdf_reply = pdfReply.slice(0, 600)
    report.phases.pdf_asks_for_path = /(告诉我|提供|发给我|what is the).{0,8}(路径|path|文件名)/i.test(pdfReply)
    // The core claim is sparse prefix attention + KV memory reduction; numbers are bonus.
    report.phases.pdf_hits_conclusion =
      /WeftNet/i.test(pdfReply) && /(KV|缓存|cache)/i.test(pdfReply) && /(稀疏|sparse)/i.test(pdfReply)
    report.phases.pdf_numbers = (pdfReply.match(/(42\s*%|97\.8|0\.3)/g) || []).join(',')

    // ---- phase 2: real stdio MCP server
    const mcp = await tauri.core.invoke('mcp_save', {
      input: {
        name: 'qa mcp',
        transport: 'stdio',
        command: 'python3',
        args: [__MCP_SERVER__],
        env: { WEFT_QA_WORKSPACE: __WORKSPACE__ },
        enabled: true,
      },
    })
    report.phases.mcp_saved = { id: mcp.id, name: mcp.name }
    report.phases.mcp_test = await tauri.core.invoke('mcp_test', { id: mcp.id })

    // The manager dialog must list it and expose a working "Test".
    const mcpButton = await waitFor(() => buttonByText('MCP'), 5000)
    mcpButton?.click()
    const dialog = await waitFor(() => document.querySelector('[role="dialog"]'), 5000)
    report.phases.mcp_dialog_text = ((dialog && dialog.innerText) || '').slice(0, 320)
    const testButton = dialog ? Array.from(dialog.querySelectorAll('button')).find((b) => b.textContent.trim() === 'Test') : null
    testButton?.click()
    report.phases.mcp_dialog_after_test = await waitFor(
      () => {
        const text = (document.querySelector('[role="dialog"]') || {}).innerText || ''
        return text.includes('tools') || text.includes('connected') ? text.slice(0, 320) : null
      },
      30000,
    )
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))
    await sleep(400)

    // A read-only MCP tool runs without a dialog.
    const end2 = await send(events, sessionId, '用 echo 工具复述这句话：你好 MCP', turn++, 240000)
    report.phases.mcp_readonly_turn = end2 ? { status: end2.status, error: end2.error } : { timeout: true }

    // A writing MCP tool must raise the approval card.
    const end3Promise = send(
      events,
      sessionId,
      '用 bump 工具把一行 bump 追加到当前目录的 bumped.txt（path 传 bumped.txt）',
      turn++,
      240000,
    )
    await approveIfAsked(events, sessionId)
    const end3 = await end3Promise
    report.phases.mcp_write_turn = end3 ? { status: end3.status, error: end3.error } : { timeout: true }
    report.phases.mcp_tools = toolEvents(events, sessionId).filter((t) => t.name.startsWith('mcp__'))
    try {
      report.phases.mcp_bumped = await tauri.core.invoke('qa_read_file', { path: 'bumped.txt' })
    } catch (error) {
      report.phases.mcp_bumped = `ERROR ${String(error)}`
    }
    report.phases.audit = (await tauri.core.invoke('audit_list', { sessionId, limit: 25 })).map((row) => ({
      tool: row.tool_name,
      decision: row.decision,
    }))

    // ---- phase 2b: hardware recommendations and the local engine, through the real UI
    const modelsTab = await waitFor(() => buttonByText('Models'), 6000)
    modelsTab?.click()
    await sleep(1200)
    const modelsText = () => document.body.innerText || ''
    report.phases.models_recommended = await waitFor(
      () => (/recommended/i.test(modelsText()) ? true : null),
      8000,
    )
    report.phases.models_has_rows = /Download|Load/.test(modelsText())
    const machineTab = await waitFor(() => buttonByText('This machine'), 6000)
    machineTab?.click()
    report.phases.models_local = await waitFor(
      () => (/This Mac[^\n]*/.exec(modelsText()) || [])[0] || null,
      8000,
    )
    const workspaceTab = await waitFor(() => buttonByText('Workspace'), 6000)
    workspaceTab?.click()
    await sleep(600)

    const pill = await waitFor(
      () =>
        Array.from(document.querySelectorAll('button')).find(
          (b) => typeof b.title === 'string' && b.title.includes(' · '),
        ),
      6000,
    )
    pill?.click()
    await sleep(400)
    const startButton = await waitFor(() => buttonByText('Start'), 6000)
    startButton?.click()
    report.phases.sidecar_running = await waitFor(
      () => (/Local engine · :\d+/.exec(modelsText()) || [])[0] || null,
      90000,
    )
    const stopButton = await waitFor(() => buttonByText('Stop'), 8000)
    stopButton?.click()
    report.phases.sidecar_stopped = await waitFor(
      () => (/Local engine · stopped/.test(modelsText()) ? true : null),
      30000,
    )
    if (pill) pill.click()
    await sleep(300)

    // ---- phase 3: openai_compat profile, then back
    try {
    await tauri.core.invoke('profile_save', {
      input: {
        name: 'QA compat',
        base_url: 'http://127.0.0.1:8778',
        kind: 'openai_compat',
        default_model: 'mock-7b',
      },
    })
    // Saving through IPC is what an external editor would do; the store refreshes on the
    // documented event, and the actual activation goes through the real profile pill.
    window.dispatchEvent(new CustomEvent('weft:profiles-changed'))
    await sleep(1200)
    report.phases.profiles_after_save = (await tauri.core.invoke('profile_list')).map((p) => ({
      name: p.name,
      kind: p.kind,
      base: p.base_url,
    }))
    // The manager dialog is opened by a documented window event; it also proves the
    // refreshed profile list reached the shell.
    window.dispatchEvent(new Event('weft:open-profiles'))
    const manager = await waitFor(() => document.querySelector('[role="dialog"]'), 6000)
    report.phases.manager_from_event = Boolean(manager)
    report.phases.manager_has_compat = Boolean(
      manager && (manager.innerText || '').includes('QA compat'),
    )
    if (manager) {
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))
      await sleep(500)
    }
    await activateViaUi('QA compat')
    report.phases.compat_nav = buttonsText().filter((text) =>
      ['Models', 'Cluster', 'Monitor', 'Workspace', 'Connect'].includes(text),
    )
    report.phases.compat_topbar = (document.querySelector('header') || {}).innerText || ''
    report.phases.compat_has_offline = /offline/.test(report.phases.compat_topbar)
    report.phases.compat_model_label = await tauri.core.invoke('session_list', { query: null }).then(
      (rows) => rows.find((row) => row.id === sessionId)?.profile_id || '',
    )

    const before = events.filter((e) => e && e.type === 'turn_end' && e.session_id === sessionId).length
    const field = await waitFor(composer, 8000)
    typeInto(field, '你好')
    await sleep(150)
    field.dispatchEvent(
      new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, bubbles: true, cancelable: true }),
    )
    const compatEnd = await waitFor(
      () => {
        const endings = events.filter((e) => e && e.type === 'turn_end' && e.session_id === sessionId)
        return endings.length > before ? endings[endings.length - 1] : null
      },
      120000,
    )
    report.phases.compat_turn = compatEnd ? { status: compatEnd.status, error: compatEnd.error } : { timeout: true }
    const compatDetail = await tauri.core.invoke('session_get', { id: sessionId })
    report.phases.compat_reply = (compatDetail.messages.filter((m) => m.role === 'assistant').slice(-1)[0] || {}).content || ''

    // Back to the Weft engine: the console must come back in full.
    const weftName = (report.phases.profiles.find((p) => p.kind === 'weft') || {}).name
    if (weftName) await activateViaUi(weftName)
    report.phases.restored_nav = buttonsText().filter((text) =>
      ['Models', 'Cluster', 'Monitor', 'Workspace', 'Connect'].includes(text),
    )
    } catch (error) {
      report.phases.compat_error = String((error && error.message) || error)
    }

    report.ok = report.errors.length === 0 && report.phases.compat_nav.length <= 2
  } catch (error) {
    report.fatal = String((error && error.stack) || error)
  }

  try {
    await tauri.core.invoke('qa_log', { payload: report })
  } catch (error) {
    report.fatal = (report.fatal || '') + ' | qa_log failed: ' + String(error)
  }
})()
