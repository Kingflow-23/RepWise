import { authenticatedRequest, onSessionChange } from './auth.js';
import { planHistory, planStatusLabel, savedDate } from './plan-data.js';

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = String(text);
  if (className) node.className = className;
  return node;
}

/** Explain a refused plan deletion from the HTTP status. */
export function deletePlanErrorMessage(status) {
  if (status === 404) return 'This program was already deleted. The list was refreshed.';
  if (status === 401) return 'Your session has expired. Please sign in again.';
  return 'This program couldn’t be deleted. Please try again in a moment.';
}

/**
 * "All your programs": every saved plan (active, drafts, archived), to open
 * read-only or delete after an explicit confirmation.
 */
export function initializePlanHistory(plans) {
  const section = document.getElementById('plan-history');
  const list = document.getElementById('plan-history-list');
  const status = document.getElementById('plan-history-status');
  const filters = [...section.querySelectorAll('[data-history-filter]')];
  let account = null;
  let records = [];
  let filter = 'all';
  let confirming = null;
  let busy = false;
  let revision = 0;
  let notice = '';

  function render() {
    list.replaceChildren();
    const shown = records.filter((record) => filter === 'all' || record.status === filter);
    shown.forEach((record) => {
      const item = element('li', null, `plan-history-item status-${record.status}`);
      item.append(element('span', planStatusLabel(record.status), 'draft-badge'), element('h3', record.plan.title));
      const date = savedDate(record.created_at);
      if (date) item.append(element('p', `Saved ${date}`, 'draft-date'));
      const actions = element('div', null, 'plan-history-actions');
      if (confirming === record.id) {
        const warning = record.status === 'active'
          ? 'This is your active program. After deleting it you will have no active program until you create or activate one. Its logged workouts are deleted too.'
          : 'Its logged workouts and feedback are deleted too. This cannot be undone.';
        item.append(element('p', `Delete “${record.plan.title}” permanently? ${warning}`, 'plan-history-warning'));
        const confirm = element('button', busy ? 'Deleting…' : 'Delete permanently', 'danger-button');
        const cancel = element('button', 'Cancel', 'text-button');
        [confirm, cancel].forEach((button) => { button.type = 'button'; button.disabled = busy; });
        confirm.addEventListener('click', () => remove(record));
        cancel.addEventListener('click', () => { confirming = null; render(); });
        actions.append(confirm, cancel);
      } else {
        const open = element('button', record.status === 'active' ? 'View program' : 'View (read-only)', 'plan-create-link');
        const ask = element('button', 'Delete…', 'text-button');
        [open, ask].forEach((button) => { button.type = 'button'; button.disabled = busy; });
        ask.setAttribute('aria-label', `Delete ${record.plan.title}`);
        open.addEventListener('click', () => plans.open(record));
        ask.addEventListener('click', () => { confirming = record.id; notice = ''; render(); list.querySelector('.danger-button')?.focus(); });
        actions.append(open, ask);
      }
      item.append(actions);
      list.append(item);
    });
    status.textContent = notice || (records.length
      ? (shown.length ? '' : 'No programs in this view.')
      : 'No saved programs yet.');
  }

  async function load() {
    if (!account) return;
    const current = ++revision;
    status.textContent = 'Loading your programs…';
    try {
      const payload = await authenticatedRequest(`/students/${encodeURIComponent(account.user_id)}/plans?limit=100`);
      if (current !== revision) return;
      records = planHistory(payload);
      if (!records.some((record) => record.id === confirming)) confirming = null;
      render();
    } catch {
      if (current === revision) status.textContent = 'Your programs couldn’t load. Use Refresh programs to try again.';
    }
  }

  async function remove(record) {
    if (!account || busy) return;
    busy = true; render();
    try {
      await authenticatedRequest(`/students/${encodeURIComponent(account.user_id)}/plans/${encodeURIComponent(record.id)}`, { method: 'DELETE' });
      notice = `“${record.plan.title}” was deleted.`;
    } catch (failure) {
      notice = deletePlanErrorMessage(failure.status);
    } finally {
      busy = false; confirming = null;
      // Refresh the active program and drafts too; this also reloads this list.
      await plans.refresh();
      await load();
    }
  }

  filters.forEach((button) => button.addEventListener('click', () => {
    filter = button.dataset.historyFilter; notice = '';
    filters.forEach((item) => item.setAttribute('aria-pressed', String(item === button)));
    render();
  }));
  document.addEventListener('repwise:plans-loaded', load);
  onSessionChange((session) => {
    revision += 1; account = session; records = []; confirming = null; busy = false; notice = '';
    list.replaceChildren(); status.textContent = '';
    section.hidden = !session;
    if (session) load();
  });
}
