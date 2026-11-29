import { onActivity, request } from './api.js';
import { onSessionChange } from './auth.js';
import { busyViews, describeCall, elapsedText, pillText, readHealth } from './activity-data.js';
import { replay } from './motion.js';

/** Event every module listens to, to reload its data without restarting the app. */
export const REFRESH_EVENT = 'repwise:refresh';

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = String(text);
  if (className) node.className = className;
  return node;
}

/**
 * The API status pill in the header: what is running (on every tab), whether
 * the API and Ollama answer, and a button that reloads every view's data.
 * Long requests that end while you are on another tab show a small toast.
 */
export function initializeActivity() {
  const pill = document.getElementById('api-status');
  const dot = pill.querySelector('.api-dot');
  const text = document.getElementById('api-status-text');
  const health = document.getElementById('api-health');
  const healthDetails = document.getElementById('api-health-details');
  const list = document.getElementById('api-calls');
  const refresh = document.getElementById('api-refresh');
  const refreshStatus = document.getElementById('api-refresh-status');
  const toasts = document.getElementById('toasts');
  const links = [...document.querySelectorAll('#app-nav [data-nav]')];
  let calls = [];
  let state = null;
  let signedIn = false;
  let ticker;
  const seen = new Map();

  function render() {
    const now = Date.now();
    const working = calls.length > 0;
    pill.dataset.state = working ? 'busy' : state?.state || 'unknown';
    text.textContent = pillText(calls, state);
    list.replaceChildren();
    calls.forEach((call) => {
      const item = element('li', null, 'api-call');
      item.append(element('span', describeCall(call.method, call.path).label), element('time', elapsedText(call.started, now)));
      list.append(item);
    });
    if (!working) list.append(element('li', 'Nothing is running.', 'api-call idle'));
    const views = busyViews(calls);
    links.forEach((link) => link.classList.toggle('busy', views.has(link.dataset.nav)));
    if (working && !ticker) ticker = setInterval(render, 1000);
    if (!working && ticker) { clearInterval(ticker); ticker = undefined; }
  }

  function toast(message, view) {
    const item = element('div', null, 'toast');
    item.setAttribute('role', 'status');
    item.append(element('span', message));
    if (view) {
      const open = element('button', 'Open', 'text-button'); open.type = 'button';
      open.addEventListener('click', () => { document.dispatchEvent(new CustomEvent('repwise:navigate', { detail: view })); item.remove(); });
      item.append(open);
    }
    toasts.append(item);
    setTimeout(() => { item.classList.add('toast-out'); setTimeout(() => item.remove(), 300); }, 6000);
  }

  onActivity((current) => {
    // A long request that ends while another tab is open gets a toast.
    const ids = new Set(current.map((call) => call.id));
    seen.forEach((call, id) => {
      if (ids.has(id)) return;
      seen.delete(id);
      const { label, view } = describeCall(call.method, call.path);
      if (signedIn && view && Date.now() - call.started > 4000 && document.body.dataset.view !== view) toast(`${label}: finished.`, view);
    });
    current.forEach((call) => seen.set(call.id, call));
    const started = current.length > calls.length;
    calls = current;
    render();
    if (started) replay(dot, 'bump');
  });

  async function check() {
    health.textContent = 'Checking the API…'; healthDetails.replaceChildren();
    try {
      state = readHealth(await request('/health', { timeout: 8000 }));
      health.textContent = state.state === 'ok' ? 'The API, the knowledge base and the models answer.' : 'The API answers, but something is missing:';
      [...state.problems, ...state.details].forEach((line) => healthDetails.append(element('li', line)));
    } catch {
      state = { state: 'offline', label: 'API offline', problems: [], details: [] };
      health.textContent = 'The API doesn’t answer. Start Uvicorn, then use Refresh everything.';
    }
    render();
    return state;
  }

  refresh.addEventListener('click', async () => {
    refresh.disabled = true; refreshStatus.textContent = 'Checking the API, then reloading every view…';
    const result = await check();
    if (result.state !== 'offline') document.dispatchEvent(new CustomEvent(REFRESH_EVENT));
    refreshStatus.textContent = result.state === 'offline' ? 'Nothing was reloaded: the API is offline.' : 'Every view is reloading its data.';
    refresh.disabled = false;
    replay(refresh, 'pop');
  });
  pill.addEventListener('toggle', () => { if (pill.open) check(); });
  window.addEventListener('online', () => { if (signedIn) check(); });

  onSessionChange((session) => {
    signedIn = Boolean(session);
    pill.hidden = !signedIn; pill.open = false;
    toasts.replaceChildren(); refreshStatus.textContent = '';
    if (signedIn) check();
  });
  render();
}
