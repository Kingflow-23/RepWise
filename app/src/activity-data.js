/** Pure helpers for the API status pill: what each request is, and what /health says. */

// Most specific first: the first rule whose method and pattern match names the call.
const CALLS = [
  ['POST', /\/plans$/, 'Generating your plan', 'program'],
  ['POST', /\/workouts\/\d+\/feedback$/, 'Saving feedback and adapting your next workout', 'program'],
  ['POST', /\/workouts\/\d+\/performance$/, 'Saving what you did', 'program'],
  ['GET', /\/workouts\/\d+\/performance$/, 'Loading what you logged', 'program'],
  ['DELETE', /\/plans\/[^/]+$/, 'Deleting a program', 'program'],
  ['GET', /\/plans(\/current)?(\?.*)?$/, 'Loading your programs', 'program'],
  ['POST', /\/agent\/requests$/, 'Asking the assistant', 'coach'],
  ['POST', /\/agent\/actions\/[^/]+\/(approve|decline)$/, 'Applying your decision', 'coach'],
  ['GET', /\/agent\/actions(\?.*)?$/, 'Loading approvals', 'coach'],
  ['GET', /\/route\?/, 'Drawing the route', 'coach'],
  ['POST', /^\/speech\/transcribe$/, 'Transcribing your voice', 'coach'],
  ['GET', /\/history$/, 'Loading your training log', 'progress'],
  ['POST', /\/calendar\/connect$/, 'Waiting for Google Calendar', 'settings'],
  ['GET', /\/calendar$/, 'Checking Google Calendar', 'settings'],
  ['DELETE', /\/memory\/facts\/\d+$/, 'Forgetting a fact', 'settings'],
  ['GET', /\/memory$/, 'Loading what RepWise remembers', 'settings'],
  ['*', /\/location$/, 'Updating your location', 'settings'],
  ['*', /\/profile$/, 'Updating your profile', 'settings'],
  ['GET', /^\/health$/, 'Checking the API', null],
  ['*', /^\/auth\//, 'Checking your account', null],
];

/**
 * Name a request for people and say which tab started it.
 * @returns {{label: string, view: string|null}}
 */
export function describeCall(method, path) {
  const verb = String(method || 'GET').toUpperCase();
  const text = String(path || '');
  const rule = CALLS.find(([ruleMethod, pattern]) => (ruleMethod === '*' || ruleMethod === verb) && pattern.test(text));
  return rule ? { label: rule[2], view: rule[3] } : { label: 'Talking to RepWise', view: null };
}

/** "0:07" style elapsed time. */
export function elapsedText(started, now = Date.now()) {
  const seconds = Math.max(0, Math.floor((now - started) / 1000));
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
}

/** Views that have at least one request running. */
export function busyViews(calls) {
  return new Set(calls.map((call) => describeCall(call.method, call.path).view).filter(Boolean));
}

/**
 * Read GET /health into a short state for the pill.
 * @returns {{state: 'ok'|'degraded', label: string, problems: string[], details: string[]}}
 */
export function readHealth(payload) {
  if (!payload || typeof payload !== 'object' || !['ok', 'degraded'].includes(payload.status)) {
    throw new Error('The API answered with an unexpected health report.');
  }
  const problems = Array.isArray(payload.problems) ? payload.problems.filter((item) => typeof item === 'string') : [];
  const details = [];
  if (typeof payload.retrieval === 'string') details.push(`Knowledge base: ${payload.retrieval}`);
  if (typeof payload.ollama?.status === 'string') details.push(`Ollama: ${payload.ollama.status}`);
  const models = payload.models && typeof payload.models === 'object' ? Object.values(payload.models) : [];
  const names = [...new Set(models.map((model) => model?.name).filter((name) => typeof name === 'string'))];
  if (names.length) details.push(`Models: ${names.join(', ')}`);
  return payload.status === 'ok'
    ? { state: 'ok', label: 'API ready', problems, details }
    : { state: 'degraded', label: 'API degraded', problems, details };
}

/** Text of the pill: running requests first, then the API state. */
export function pillText(calls, health) {
  if (calls.length === 1) return describeCall(calls[0].method, calls[0].path).label;
  if (calls.length > 1) return `${calls.length} requests running`;
  if (!health) return 'API';
  return health.label;
}
