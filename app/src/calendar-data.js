/** Pure helpers for the Google Calendar status shown in the assistant panel. */

/** The local command that connects this account (run once, on the server's machine). */
export function connectCommand(fullName) {
  const name = typeof fullName === 'string' ? fullName.trim() : '';
  // Only quote names that are safe inside a PowerShell double-quoted string.
  const safe = name && !/["`$]/.test(name) ? name : 'Your sign-in name';
  return `python -m scripts.connect_google_calendar connect "${safe}"`;
}

/** Read GET /calendar; anything unexpected counts as "not connected". */
export function readCalendarStatus(payload) {
  return { clientConfigured: payload?.client_configured === true, connected: payload?.connected === true };
}

/**
 * What to tell the student: a short summary, an explanation, and the command
 * to run when the account still has to be connected.
 */
export function calendarGuidance(status, fullName) {
  if (status.connected) {
    return {
      summary: 'Connected',
      text: 'RepWise can read your free and busy times and, only after you approve, add workouts to your calendar. Ask the assistant, for example: “Find free slots for my workouts this week.”',
      command: null,
    };
  }
  if (!status.clientConfigured) {
    return {
      summary: 'Not set up',
      text: 'Google Calendar isn’t set up on this RepWise server yet. Whoever runs it must first save a Google OAuth client file as data/google/client_secret.json (see docs/setup.md). Then connect your account with this command, from the project folder:',
      command: connectCommand(fullName),
    };
  }
  return {
    summary: 'Not connected',
    text: 'To connect your Google Calendar, run this command once from the project folder, on the computer that runs RepWise. It opens Google’s consent page in your browser. Then refresh this status.',
    command: connectCommand(fullName),
  };
}
