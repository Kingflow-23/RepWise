import { authenticatedRequest, onSessionChange } from './auth.js';
import { calendarGuidance, readCalendarStatus } from './calendar-data.js';

/** The "Google Calendar" section: connection status and the next step. */
export function initializeCalendar() {
  const details = document.getElementById('assistant-calendar');
  const summary = document.getElementById('assistant-calendar-summary');
  const text = document.getElementById('assistant-calendar-text');
  const command = document.getElementById('assistant-calendar-command');
  const refresh = document.getElementById('assistant-calendar-refresh');
  let account = null;
  let revision = 0;

  async function load() {
    if (!account) return;
    const current = ++revision;
    refresh.disabled = true; summary.textContent = 'Checking…';
    try {
      const status = readCalendarStatus(await authenticatedRequest(`/students/${encodeURIComponent(account.user_id)}/calendar`));
      if (current !== revision) return;
      const guidance = calendarGuidance(status, account.full_name);
      summary.textContent = guidance.summary;
      text.textContent = guidance.text;
      command.hidden = !guidance.command;
      command.querySelector('code').textContent = guidance.command || '';
    } catch {
      if (current !== revision) return;
      summary.textContent = 'Unknown';
      text.textContent = 'The calendar status couldn’t load. Use Refresh to try again.';
      command.hidden = true;
    } finally {
      if (current === revision) refresh.disabled = false;
    }
  }

  refresh.addEventListener('click', load);
  onSessionChange((session) => {
    revision += 1; account = session;
    details.open = false; summary.textContent = ''; text.textContent = ''; command.hidden = true;
    if (session) load();
  });
}
