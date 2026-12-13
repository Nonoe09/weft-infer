// Real-webview end-to-end driver for the desktop send chain.
//
// Injected by `qa.rs` after the app boots. It talks to the Rust side through the exact
// same `window.__TAURI__` bridge the product uses (no hand-written IPC mock), types into
// the real composer, presses Enter, and then reads the transcript back from SQLite.

(async () => {
  const tauri = window.__TAURI__;
  const report = { ok: false, steps: [], events: [], errors: [] };
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const note = (step, data) => report.steps.push(Object.assign({ step }, data || {}));
  const record = (error) => report.errors.push(String((error && error.message) || error));
  const waitFor = async (fn, timeoutMs) => {
    const started = Date.now();
    while (Date.now() - started < timeoutMs) {
      try {
        const value = fn();
        if (value) return value;
      } catch (error) {
        record(error);
      }
      await sleep(100);
    }
    return null;
  };
  const type = (element, value) => {
    const setter = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;
    setter.call(element, value);
    element.dispatchEvent(new Event('input', { bubbles: true }));
  };
  const composer = () =>
    document.querySelector('textarea[aria-label="Message the agent"]') ||
    document.querySelector('textarea[aria-label="Message the AI"]');
  const sendButton = () => document.querySelector('button[aria-label="Send prompt"]');

  window.addEventListener('error', (event) => record(event.error || event.message));
  window.addEventListener('unhandledrejection', (event) => record(event.reason));

  try {
    if (!tauri || !tauri.core || typeof tauri.core.invoke !== 'function') {
      throw new Error('window.__TAURI__.core.invoke is missing');
    }
    if (!tauri.event || typeof tauri.event.listen !== 'function') {
      throw new Error('window.__TAURI__.event.listen is missing');
    }
    note('bridge', { invoke: true, listen: true, internals: Boolean(window.__TAURI_INTERNALS__) });
    report.doc = {
      href: location.href,
      ready: document.readyState,
      htmlLength: document.documentElement.outerHTML.length,
      elements: document.querySelectorAll('*').length,
      head: document.documentElement.outerHTML.slice(0, 400),
      bootErrors: (window.__weftBootErrors || []).slice(-8),
    };

    const events = [];
    await tauri.event.listen('agent:event', (frame) => events.push(frame && frame.payload));
    report.host = await tauri.core.invoke('host_info');
    report.profiles = (await tauri.core.invoke('profile_list')).map((p) => ({
      name: p.name,
      base_url: p.base_url,
      has_key: p.has_key,
      is_active: p.is_active,
    }));
    note('profile', { active: report.profiles.find((p) => p.is_active) || null });

    const field = await waitFor(composer, 25000);
    if (!field) {
      report.dom = {
        text: (document.body && document.body.innerText || '').slice(0, 900),
        textareas: document.querySelectorAll('textarea').length,
        buttons: document.querySelectorAll('button').length,
        elements: document.querySelectorAll('*').length,
        htmlLength: document.documentElement.outerHTML.length,
        rootHtml: (document.getElementById('root') || {}).innerHTML ? String(document.getElementById('root').innerHTML).slice(0, 300) : null,
      };
      throw new Error('the composer never rendered');
    }
    note('composer', { disabled: Boolean(field.disabled), placeholder: field.placeholder });

    const sessions = await tauri.core.invoke('session_list', { query: null });
    const session = sessions[0];
    if (!session) throw new Error('no session was created at boot');
    report.session_before = {
      model: session.model,
      workspace_root: session.workspace_root,
      title: session.title,
    };
    const ends = () => events.filter((e) => e && e.type === 'turn_end' && e.session_id === session.id);
    const deltas = () =>
      events
        .filter((e) => e && e.type === 'delta' && e.session_id === session.id)
        .map((e) => e.text)
        .join('');

    // ---- turn 1: pure chat, through the real textarea and a real Enter keydown
    type(field, 'Reply with exactly one word: pong');
    await sleep(120);
    const firstButton = sendButton();
    note('send-1', { present: Boolean(firstButton), disabled: firstButton ? firstButton.disabled : null });
    field.dispatchEvent(
      new KeyboardEvent('keydown', {
        key: 'Enter',
        code: 'Enter',
        keyCode: 13,
        bubbles: true,
        cancelable: true,
      }),
    );
    await sleep(120);
    note('enter', { cleared: field.value.length === 0 });

    const firstEnd = await waitFor(() => ends()[0], 180000);
    note('turn-1', firstEnd ? { status: firstEnd.status, error: firstEnd.error } : { timeout: true });
    report.stream_1 = deltas();
    const after1 = await tauri.core.invoke('session_get', { id: session.id });
    report.turn_1_messages = after1.messages.map((m) => ({
      role: m.role,
      content: m.content.slice(0, 240),
      tool_calls: m.tool_calls.length,
    }));
    report.session_after_1 = {
      model: after1.session.model,
      workspace_root: after1.session.workspace_root,
    };

    await tauri.core.invoke('session_update', {
      id: session.id,
      patch: { workspace_root: __WORKSPACE__ },
    });
    await sleep(400);
    note('bind', { workspace_root: __WORKSPACE__ });

    const boundField = await waitFor(composer, 5000);
    type(boundField, 'Read hello.txt with the read_file tool, then tell me its contents.');
    await sleep(120);
    const secondButton = sendButton();
    if (!secondButton) throw new Error('the send button is missing after binding a folder');
    note('send-2', { disabled: secondButton.disabled });
    secondButton.click();

    const secondEnd = await waitFor(() => (ends().length >= 2 ? ends()[1] : null), 240000);
    note('turn-2', secondEnd ? { status: secondEnd.status, error: secondEnd.error } : { timeout: true });
    report.stream_2 = deltas().slice(-1200);
    const after2 = await tauri.core.invoke('session_get', { id: session.id });
    report.turn_2_messages = after2.messages.map((m) => ({
      role: m.role,
      content: m.content.slice(0, 400),
      tool_calls: m.tool_calls.length,
    }));
    report.tool_events = events
      .filter((e) => e && e.type === 'tool')
      .map((e) => ({ name: e.tool.name, status: e.tool.status, decision: e.tool.decision }));

    report.session_final = { model: after2.session.model, workspace_root: after2.session.workspace_root };
    report.event_counts = events.reduce((acc, e) => {
      if (!e || !e.type) return acc;
      acc[e.type] = (acc[e.type] || 0) + 1;
      return acc;
    }, {});
    report.ok = report.errors.length === 0 && Boolean(firstEnd) && Boolean(secondEnd);
  } catch (error) {
    report.fatal = String((error && error.message) || error) + ' | ' + String((error && error.stack) || '');
  }

  try {
    await tauri.core.invoke('qa_log', { payload: report });
  } catch (error) {
    report.fatal = (report.fatal || '') + ' | qa_log failed: ' + String(error);
  }
})();
