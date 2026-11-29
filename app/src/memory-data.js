/** Pure helpers for "What RepWise remembers" (GET /memory, DELETE /memory/facts/{id}). */

export function memoryPath(userId) {
  return `/students/${encodeURIComponent(userId)}/memory`;
}

export function factPath(userId, factId) {
  return `${memoryPath(userId)}/facts/${encodeURIComponent(factId)}`;
}

function validDate(value) {
  return typeof value === 'string' && !Number.isNaN(Date.parse(value));
}

/**
 * Keep the readable facts and summaries of GET /memory, newest first.
 * @returns {{facts: {id: number, text: string, createdAt: string}[], episodes: {id: number, text: string, createdAt: string, expiresAt: string}[], retentionDays: number}}
 */
export function readMemory(payload) {
  if (!payload || !Array.isArray(payload.facts) || !Array.isArray(payload.episodes)) {
    throw new Error('RepWise returned an unexpected memory answer. Please try again.');
  }
  const newest = (a, b) => Date.parse(b.createdAt) - Date.parse(a.createdAt);
  const facts = payload.facts
    .filter((item) => Number.isInteger(item?.fact_id) && typeof item.fact === 'string' && item.fact.trim() && validDate(item.created_at))
    .map((item) => ({ id: item.fact_id, text: item.fact.trim(), createdAt: item.created_at }))
    .sort(newest);
  const episodes = payload.episodes
    .filter((item) => Number.isInteger(item?.episode_id) && typeof item.episode === 'string' && item.episode.trim() && validDate(item.created_at) && validDate(item.expires_at))
    .map((item) => ({ id: item.episode_id, text: item.episode.trim(), createdAt: item.created_at, expiresAt: item.expires_at }))
    .sort(newest);
  const retentionDays = Number.isInteger(payload.episode_retention_days) && payload.episode_retention_days > 0 ? payload.episode_retention_days : null;
  return { facts, episodes, retentionDays };
}

/** "Saved 3 Nov 2026" style date, or an empty string. */
export function memoryDate(value) {
  const time = Date.parse(value);
  if (Number.isNaN(time)) return '';
  return new Date(time).toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' });
}

/** "Forgotten in 5 days" for a summary that expires on its own. */
export function expiresIn(expiresAt, now = Date.now()) {
  const days = Math.ceil((Date.parse(expiresAt) - now) / 86400000);
  if (Number.isNaN(days)) return '';
  if (days <= 0) return 'Forgotten today';
  return days === 1 ? 'Forgotten tomorrow' : `Forgotten in ${days} days`;
}

/** Why forgetting a fact failed. */
export function forgetErrorMessage(status) {
  if (status === 404) return 'That fact was already forgotten.';
  if (status === 401) return 'Your session has expired. Please sign in again.';
  if (!status) return 'The connection was interrupted. Refresh to see whether the fact was forgotten.';
  return 'That fact couldn’t be forgotten. Please try again in a moment.';
}
