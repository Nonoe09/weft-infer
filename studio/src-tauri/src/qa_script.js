// Real-webview end-to-end driver for the Chinese tool-calling path.
//
// Injected by `qa.rs` after the app boots. It talks to Rust through the same
// `window.__TAURI__` bridge the product uses, types natural Chinese instructions into the
// real composer (no English tool names, no guided wording), presses Enter, and asserts on
// the transcript, the event stream and the file on disk.

(async () => {
  const tauri = window.__TAURI__;
  const report = { ok: false, turns: [], errors: [], events: [] };
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const record = (error) => report.errors.push(String((error && error.message) || error));
  const note = (step, data) => report.turns.push(Object.assign({ step }, data || {}));
  const waitFor = async (fn, timeoutMs) => {
    const started = Date.now();
    while (Date.now() - started < timeoutMs) {
      try {
        const value = fn();
        if (value) return value;
      } catch (error) {
        record(error);
      }
      await sleep(150);
    }
    return null;
  };
  const type = (element, value) => {
    const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
    setter.call(element, value);
    element.dispatchEvent(new Event('input', { bubbles: true }));
  };
  const composer = () => document.querySelector('textarea[aria-label="Message the agent"]');
  const buttonByText = (text) =>
    Array.from(document.querySelectorAll('button')).find((b) => (b.textContent || '').trim() === text) || null;

  window.addEventListener('error', (event) => record(event.error || event.message));
  window.addEventListener('unhandledrejection', (event) => record(event.reason));

  const send = async (sessionId, prompt, events, index, timeoutMs) => {
    const field = await waitFor(composer, 20000);
    if (!field) throw new Error('the composer never rendered');
    type(field, prompt);
    await sleep(150);
    field.dispatchEvent(
      new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, bubbles: true, cancelable: true }),
    );
    const endings = () =>
      events.filter((e) => e && e.type === 'turn_end' && e.session_id === sessionId);
    const end = await waitFor(() => (endings().length > index ? endings()[index] : null), timeoutMs);
    return end;
  };

  const toolEvents = (events, sessionId, type) =>
    events.filter((e) => e && e.type === type && e.session_id === sessionId);

  try {
    if (!tauri || !tauri.core || !tauri.event) throw new Error('the Tauri bridge is missing');
    const events = [];
    await tauri.event.listen('agent:event', (frame) => events.push(frame && frame.payload));

    report.host = await tauri.core.invoke('host_info');
    report.profiles = (await tauri.core.invoke('profile_list')).map((p) => ({
      name: p.name,
      base_url: p.base_url,
      has_key: p.has_key,
      is_active: p.is_active,
    }));

    const sessions = await tauri.core.invoke('session_list', { query: null });
    const session = sessions[0];
    if (!session) throw new Error('no session was created at boot');
    const sessionId = session.id;
    report.session = { id: sessionId, title: session.title };

    // Bind the empty folder, auto-edit: writes must apply without any confirmation.
    await tauri.core.invoke('session_update', {
      id: sessionId,
      patch: { workspace_root: __WORKSPACE__, permission_mode: 'auto_edit', model: '' },
    });
    await sleep(600);
    report.tools = await tauri.core.invoke('tool_catalog', { mode: 'auto_edit' });

    // ---- turn 1: create a file with three lines, one instruction, no confirmation
    const end1 = await send(sessionId, '在当前目录创建 hello.txt 并写入三行内容', events, 0, 240000);
    report.events_1 = events.filter((e) => e && e.type && e.type !== 'delta').length;
    report.tool_1 = toolEvents(events, sessionId, 'tool').map((e) => ({
      name: e.tool.name,
      status: e.tool.status,
      decision: e.tool.decision,
      duration_ms: e.tool.duration_ms,
      has_diff: Boolean(e.tool.diff),
    }));
    const detail1 = await tauri.core.invoke('session_get', { id: sessionId });
    report.assistant_1 = detail1.messages
      .filter((m) => m.role === 'assistant')
      .map((m) => m.content)
      .join('\n');
    report.turn_1 = end1 ? { status: end1.status, error: end1.error, steps: end1.steps } : { timeout: true };
    await sleep(500);
    report.ui_1 = {
      tool_card: (document.body.innerText || '').includes('write_file'),
      revert: Boolean(buttonByText('Revert turn')),
      raw_json_leak: /"name"\s*:\s*"write_file"/.test(report.assistant_1),
    };
    try {
      report.disk_1 = await tauri.core.invoke('qa_read_file', { path: 'hello.txt' });
    } catch (error) {
      report.disk_1 = `ERROR ${String(error)}`;
    }

    // ---- turn 2: change the second line
    const end2 = await send(sessionId, '把 hello.txt 的第二行改成 Hello Weft', events, 1, 240000);
    report.tool_2 = toolEvents(events, sessionId, 'tool')
      .slice(report.tool_1.length)
      .map((e) => ({ name: e.tool.name, status: e.tool.status, decision: e.tool.decision }));
    const detail2 = await tauri.core.invoke('session_get', { id: sessionId });
    report.assistant_2 = detail2.messages
      .filter((m) => m.role === 'assistant')
      .map((m) => m.content)
      .join('\n');
    report.turn_2 = end2 ? { status: end2.status, error: end2.error } : { timeout: true };
    try {
      report.disk_2 = await tauri.core.invoke('qa_read_file', { path: 'hello.txt' });
    } catch (error) {
      report.disk_2 = `ERROR ${String(error)}`;
    }

    // ---- turn 3: ask mode, a shell command must raise the approval modal
    await tauri.core.invoke('session_update', { id: sessionId, patch: { permission_mode: 'ask' } });
    await sleep(400);

    const field = await waitFor(composer, 20000);
    type(field, '用命令行统计一下当前目录有几个文件');
    await sleep(150);
    field.dispatchEvent(
      new KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, bubbles: true, cancelable: true }),
    );

    const approve = await waitFor(() => buttonByText('Approve'), 180000);
    report.approval_modal = Boolean(approve);
    if (approve) {
      const modalText = (document.querySelector('[role="dialog"]') || document.body).innerText || '';
      report.approval_text = modalText.slice(0, 400);
      approve.click();
    }
    const endings = () => events.filter((e) => e && e.type === 'turn_end' && e.session_id === sessionId);
    const end3 = await waitFor(() => (endings().length > 2 ? endings()[2] : null), 240000);
    report.tool_3 = toolEvents(events, sessionId, 'tool')
      .slice(report.tool_1.length + report.tool_2.length)
      .map((e) => ({
        name: e.tool.name,
        status: e.tool.status,
        decision: e.tool.decision,
        output: (e.tool.output || '').slice(0, 400),
      }));
    report.turn_3 = end3 ? { status: end3.status, error: end3.error } : { timeout: true };

    report.ok = report.errors.length === 0 && report.ui_1.tool_card && !report.ui_1.raw_json_leak;
  } catch (error) {
    report.fatal = String((error && error.stack) || error);
  }

  try {
    await tauri.core.invoke('qa_log', { payload: report });
  } catch (error) {
    report.fatal = (report.fatal || '') + ' | qa_log failed: ' + String(error);
  }
})();
