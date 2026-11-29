import { authenticatedRequest, onSessionChange } from './auth.js';
import { calendarGuidance, connectErrorMessage, readCalendarStatus } from './calendar-data.js';
import { replay, showSaved } from './motion.js';
import { REFRESH_EVENT } from './activity.js';

/**
 * Google Calendar, shown in two places that share one state: the Settings
 * section (status, command, connect) and a short card in Coach, so the
 * student can connect right where the Schedule agent needs the calendar.
 */
export function initializeCalendar() {
  const details = document.getElementById('assistant-calendar');
  const summary = document.getElementById('assistant-calendar-summary');
  const text = document.getElementById('assistant-calendar-text');
  const command = document.getElementById('assistant-calendar-command');
  const refresh = document.getElementById('assistant-calendar-refresh');
  const connect = document.getElementById('assistant-calendar-connect');
  const error = document.getElementById('assistant-calendar-error');
  const coach = document.getElementById('coach-calendar');
  const coachState = document.getElementById('coach-calendar-state');
  const coachText = document.getElementById('coach-calendar-text');
  const coachConnect = document.getElementById('coach-calendar-connect');
  const coachError = document.getElementById('coach-calendar-error');
  const connectButtons = [connect, coachConnect];
  let account = null;
  let revision = 0;
  let connecting = false;

  function showError(message, origin = error) {
    [error, coachError].forEach((node) => { node.textContent = message; node.hidden = !message; });
    if (message) origin.focus({ preventScroll: true });
  }
  function show(status, { justConnected = false } = {}) {
    const guidance = calendarGuidance(status, account.full_name);
    summary.textContent = guidance.summary;
    text.textContent = guidance.text;
    command.hidden = !guidance.command;
    command.querySelector('code').textContent = guidance.command || '';
    connectButtons.forEach((button) => { button.hidden = !guidance.canConnect; });
    coach.dataset.connected = String(status.connected);
    coachState.textContent = guidance.summary;
    coachText.textContent = status.connected
      ? 'The Schedule agent can read your busy times and book workouts after your approval.'
      : guidance.canConnect
        ? 'Connect it so the assistant can find free slots and book your workouts.'
        : 'Not set up on this RepWise server yet. Details are in Settings.';
    if (justConnected && status.connected) { showSaved(coachText, 'Google Calendar is connected.'); replay(coach, 'pop'); }
  }

  async function load() {
    if (!account) return;
    const current = ++revision;
    refresh.disabled = true; summary.textContent = 'Checking…'; coachState.textContent = 'Checking…';
    try {
      const status = readCalendarStatus(await authenticatedRequest(`/students/${encodeURIComponent(account.user_id)}/calendar`));
      if (current === revision) show(status);
    } catch {
      if (current !== revision) return;
      summary.textContent = 'Unknown'; coachState.textContent = 'Unknown';
      text.textContent = 'The calendar status couldn’t load. Use Refresh to try again.';
      coachText.textContent = 'The calendar status couldn’t load. Use Refresh everything in the header to try again.';
      command.hidden = true; connectButtons.forEach((button) => { button.hidden = true; });
    } finally {
      if (current === revision) refresh.disabled = false;
    }
  }

  async function connectCalendar(origin) {
    if (!account || connecting) return;
    const current = ++revision;
    connecting = true; refresh.disabled = true; showError('');
    connectButtons.forEach((button) => { button.disabled = true; button.textContent = 'Waiting for Google…'; button.classList.add('is-loading'); });
    summary.textContent = 'Connecting…'; coachState.textContent = 'Connecting…';
    text.textContent = 'Google’s consent page has opened in a browser on the computer that runs RepWise. Choose your account and allow access there; this page updates when you are done (up to 3 minutes).';
    coachText.textContent = 'Allow access on Google’s page, opened on the computer that runs RepWise (up to 3 minutes).';
    try {
      // The server waits up to 180 s for consent; allow a little more here.
      const status = readCalendarStatus(await authenticatedRequest(`/students/${encodeURIComponent(account.user_id)}/calendar/connect`, { method: 'POST', timeout: 200000 }));
      if (current === revision) show(status, { justConnected: true });
    } catch (failure) {
      if (current !== revision) return;
      showError(connectErrorMessage(failure.status), origin);
      await load();
    } finally {
      connecting = false;
      connectButtons.forEach((button) => { button.disabled = false; button.textContent = 'Connect Google Calendar'; button.classList.remove('is-loading'); });
      if (current === revision) refresh.disabled = false;
    }
  }

  connect.addEventListener('click', () => connectCalendar(error));
  coachConnect.addEventListener('click', () => connectCalendar(coachError));
  refresh.addEventListener('click', () => { showError(''); load(); });
  document.addEventListener(REFRESH_EVENT, () => { if (!connecting) load(); });
  onSessionChange((session) => {
    revision += 1; account = session;
    details.open = false; summary.textContent = ''; text.textContent = ''; command.hidden = true;
    connectButtons.forEach((button) => { button.hidden = true; });
    coach.hidden = !session; coachState.textContent = ''; coachText.textContent = '';
    showError('');
    if (session) load();
  });
}
