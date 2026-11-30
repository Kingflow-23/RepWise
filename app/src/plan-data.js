export function savedPlan(record) {
  const plan = record?.plan;
  if (!record?.id || !plan || typeof plan.title !== 'string' || typeof plan.summary !== 'string'
      || typeof plan.safety_note !== 'string' || !Array.isArray(plan.weeks) || !plan.weeks.length
      || plan.weeks.some((week) => !Array.isArray(week.workouts) || !week.workouts.length
        || week.workouts.some((workout) => !Array.isArray(workout.exercises) || !workout.exercises.length))) {
    throw new Error('This saved plan could not be read. Please try loading it again.');
  }
  return record;
}

export function activePlan(record) {
  if (record === null) return null;
  const saved = savedPlan(record);
  if (saved.status !== 'active') throw new Error('This plan is not active. Refresh your active program.');
  return saved;
}

export function draftPlans(records) {
  if (!Array.isArray(records)) throw new Error('The draft-plan response is invalid. Please try again.');
  return records.map((record) => {
    const saved = savedPlan(record);
    if (saved.status !== 'draft') throw new Error('This response contains a plan that is not a draft.');
    return saved;
  });
}

const PLAN_STATUSES = { active: 'Active', draft: 'Draft · not active', archived: 'Archived' };

/** Read GET /plans (all statuses): readable records only, newest first as sent. */
export function planHistory(records) {
  if (!Array.isArray(records)) throw new Error('The plan history response is invalid. Please try again.');
  return records.filter((record) => {
    try { savedPlan(record); } catch { return false; }
    return Object.hasOwn(PLAN_STATUSES, record.status);
  });
}

/** Short label for a plan status. */
export function planStatusLabel(status) {
  return PLAN_STATUSES[status] || 'Saved';
}

/** The banner above a plan shown in the viewer. */
export function viewerStatusText(status, preview) {
  if (!preview) return 'YOUR ACTIVE PROGRAM';
  return status === 'archived' ? 'ARCHIVED PROGRAM · NOT ACTIVE' : 'DRAFT PREVIEW · NOT ACTIVE';
}

export function sourceLink(value) {
  try {
    const url = new URL(value);
    return ['http:', 'https:'].includes(url.protocol) ? url.href : null;
  } catch { return null; }
}

export function savedDate(value) {
  if (!value) return '';
  // SQLite timestamps are UTC even when they omit the timezone suffix.
  const normalized = /(?:Z|[+-]\d{2}:?\d{2})$/i.test(value) ? value : `${value.replace(' ', 'T')}Z`;
  const date = new Date(normalized);
  return Number.isNaN(date.getTime()) ? '' : date.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
}

/**
 * Split a source passage into plain and highlighted parts for the words the
 * retriever matched. Case-insensitive, whole terms only; overlapping terms
 * keep the longest. Returns [{ text, match }] that joins back to `text`.
 */
export function highlightSegments(text, terms) {
  const value = typeof text === 'string' ? text : '';
  const words = [...new Set((Array.isArray(terms) ? terms : [])
    .filter((term) => typeof term === 'string')
    .map((term) => term.trim())
    .filter((term) => term.length >= 2))]
    .sort((a, b) => b.length - a.length)
    .slice(0, 40);
  if (!value || !words.length) return value ? [{ text: value, match: false }] : [];
  const escaped = words.map((word) => word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  const pattern = new RegExp(`(?<![\\p{L}\\p{N}])(?:${escaped.join('|')})(?![\\p{L}\\p{N}])`, 'giu');
  const parts = [];
  let last = 0;
  for (const found of value.matchAll(pattern)) {
    if (found.index > last) parts.push({ text: value.slice(last, found.index), match: false });
    parts.push({ text: found[0], match: true });
    last = found.index + found[0].length;
  }
  if (last < value.length) parts.push({ text: value.slice(last), match: false });
  return parts;
}
