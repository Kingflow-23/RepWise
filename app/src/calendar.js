import { authenticatedRequest, onSessionChange } from './auth.js';
import { calendarGuidance, connectErrorMessage, readCalendarStatus } from './calendar-data.js';

/** The "Google Calendar" section: connection status, connect button and the next step. */
export function initializeCalendar() {
  const details = document.getElementById('assistant-calendar');
  const summary = document.getElementById('assistant-calendar-summary');
  const text = document.getElementById('assistant-calendar-text');
  const command = document.getElementById('assistant-calendar-command');
  const refresh = document.getElementById('assistant-calendar-refresh');
  const connect = document.getElementById('assistant-calendar-connect');
  const error = document.getElementById('assistant-calendar-error');
  let account = null;
  let revision = 0;
  let connecting = false;

  function showError(message) {
    error.textContent = message; error.hidden = !message;
    if (message) error.focus({ preventScroll: true });
  }
  function show(status) {
    const guidance = calendarGuidance(status, account.full_name);
    summary.textContent = guidance.summary;
    text.textContent = guidance.text;
    command.hidden = !guidance.command;
    command.querySelector('code').textContent = guidance.command || '';
    connect.hidden = !guidance.canConnect;
  }

  async function load() {
    if (!account) return;
    const current = ++revision;
    refresh.disabled = true; summary.textContent = 'Checking…';
    try {
      const status = readCalendarStatus(await authenticatedRequest(`/students/${encodeURIComponent(account.user_id)}/calendar`));
      if (current === revision) show(status);
    } catch {
      if (current !== revision) return;
      summary.textContent = 'Unknown';
      text.textContent = 'The calendar status couldn’t load. Use Refresh to try again.';
      command.hidden = true; connect.hidden = true;
    } finally {
      if (current === revision) refresh.disabled = false;
    }
  }

  connect.addEventListener('click', async () => {
    if (!account || connecting) return;
    const current = ++revision;
    connecting = true; connect.disabled = true; refresh.disabled = true; showError('');
    connect.textContent = 'Waiting for Google…';
    summary.textContent = 'Connecting…';
    text.textContent = 'Google’s consent page has opened in a browser on the computer that runs RepWise. Choose your account and allow access there; this page updates when you are done (up to 3 minutes).';
    try {
      // The server waits up to 180 s for consent; allow a little more here.
      const status = readCalendarStatus(await authenticatedRequest(`/students/${encodeURIComponent(account.user_id)}/calendar/connect`, { method: 'POST', timeout: 200000 }));
      if (current === revision) show(status);
    } catch (failure) {
      if (current !== revision) return;
      showError(connectErrorMessage(failure.status));
      await load();
    } finally {
      connecting = false; connect.disabled = false; connect.textContent = 'Connect Google Calendar';
      if (current === revision) refresh.disabled = false;
    }
  });
  refresh.addEventListener('click', () => { showError(''); load(); });
  onSessionChange((session) => {
    revision += 1; account = session;
    details.open = false; summary.textContent = ''; text.textContent = ''; command.hidden = true; connect.hidden = true;
    showError('');
    if (session) load();
  });
}
