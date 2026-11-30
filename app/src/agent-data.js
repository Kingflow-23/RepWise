/** Pure helpers for the assistant chat: request bodies and response reading. */

export const AGENT_MESSAGE_LIMIT = 1000;

const AGENT_LABELS = {
  planning: 'Workout planning',
  performance: 'Performance',
  schedule: 'Schedule',
  location: 'Location',
  knowledge: 'Fitness knowledge',
};

const STEP_STATES = {
  completed: { label: 'done', state: 'ok' },
  failed: { label: 'failed', state: 'failed' },
  limit_reached: { label: 'stopped at a limit', state: 'failed' },
  not_run: { label: 'not run', state: 'skipped' },
};

/** Return the browser's IANA time zone, or null when it is unavailable. */
export function browserTimezone() {
  try {
    const zone = Intl.DateTimeFormat().resolvedOptions().timeZone;
    return typeof zone === 'string' && zone.length <= 60 ? zone : null;
  } catch { return null; }
}

/**
 * Build the body of POST /agent/requests.
 * Throws a readable error when the message is empty or too long.
 */
export function agentRequestBody(message, conversationId = null, timezone = browserTimezone(), place = '') {
  const text = typeof message === 'string' ? message.trim() : '';
  if (!text) throw new Error('Write a message for RepWise first.');
  if (text.length > AGENT_MESSAGE_LIMIT) throw new Error(`Keep your message within ${AGENT_MESSAGE_LIMIT} characters.`);
  const body = { message: text };
  const near = typeof place === 'string' ? place.trim().replace(/\s+/g, ' ') : '';
  if (near) {
    if (near.length < 2 || near.length > 120) throw new Error('Use a place name of 2–120 characters, or leave it empty.');
    body.place = near;
  }
  if (typeof conversationId === 'string' && conversationId && conversationId.length <= 100) body.conversation_id = conversationId;
  if (typeof timezone === 'string' && timezone) body.timezone = timezone;
  return body;
}

/**
 * Keep only what the chat shows from an AgentResponse.
 * Unknown or malformed parts are dropped; a missing answer is an error.
 */
export function readAgentResponse(payload) {
  if (!payload || typeof payload.answer !== 'string' || !payload.answer.trim()) {
    throw new Error('RepWise returned an incomplete answer. Please try again.');
  }
  const steps = Array.isArray(payload.steps) ? payload.steps
    .filter((step) => step && typeof step.agent === 'string')
    .map((step) => {
      const outcome = STEP_STATES[step.status] || { label: 'unknown', state: 'skipped' };
      return { agent: step.agent, label: AGENT_LABELS[step.agent] || step.agent, status: outcome.label, state: outcome.state };
    }) : [];
  const pending = Array.isArray(payload.pending_actions) ? payload.pending_actions
    .filter((action) => action && typeof action.action_id === 'string' && typeof action.reason === 'string')
    .map((action) => ({ id: action.action_id, tool: String(action.tool_name || ''), reason: action.reason, expiresAt: action.expires_at || null })) : [];
  return {
    answer: payload.answer.trim(),
    conversationId: typeof payload.conversation_id === 'string' && payload.conversation_id ? payload.conversation_id : null,
    steps,
    pending,
    healthConcern: payload.health_concern === true,
    searches: placeSearches(payload.reports),
    needsLocation: needsLocation(payload.reports),
    // A planning step may have saved a new active plan or a draft.
    changedPlans: steps.some((step) => step.agent === 'planning' && step.state === 'ok'),
    usage: readUsage(payload.metrics),
  };
}

/**
 * Cost of one answer (course S10): time, tokens, estimated cost at the
 * reference prices, and how many model calls the fallback model answered.
 * Returns null when the answer carried no metrics.
 */
export function readUsage(metrics) {
  if (!metrics || typeof metrics !== 'object') return null;
  const count = (value) => (Number.isFinite(value) && value >= 0 ? value : 0);
  const tokens = count(metrics.input_tokens) + count(metrics.output_tokens);
  return {
    seconds: Number.isFinite(metrics.total_seconds) ? metrics.total_seconds : null,
    tokens,
    costUsd: Number.isFinite(metrics.cost_usd) ? metrics.cost_usd : null,
    modelCalls: Array.isArray(metrics.model_calls) ? metrics.model_calls.length : 0,
    fallbackCalls: count(metrics.fallback_calls),
  };
}

/** "42 s · 9 219 tokens · ≈ $0.0018" for the line under an answer. */
export function usageText(usage) {
  if (!usage) return '';
  const parts = [];
  if (usage.seconds !== null) parts.push(`${Math.round(usage.seconds)} s`);
  if (usage.tokens) parts.push(`${usage.tokens.toLocaleString('en-US')} tokens`);
  if (usage.costUsd !== null && usage.tokens) {
    parts.push(`≈ $${usage.costUsd < 0.01 ? usage.costUsd.toFixed(4) : usage.costUsd.toFixed(2)} at reference cloud prices`);
  }
  if (usage.fallbackCalls) {
    parts.push(`${usage.fallbackCalls} ${usage.fallbackCalls === 1 ? 'call' : 'calls'} answered by the fallback model`);
  }
  return parts.join(' · ');
}

function point(value) {
  const latitude = Number(value?.latitude);
  const longitude = Number(value?.longitude);
  return Number.isFinite(latitude) && Number.isFinite(longitude) && Math.abs(latitude) <= 90 && Math.abs(longitude) <= 180
    ? { latitude, longitude } : null;
}

/**
 * Nearby-place searches the agent ran (search_nearby_places), ready for a map:
 * the search centre and the places, nearest first. Malformed entries are dropped.
 */
export function placeSearches(reports) {
  if (!Array.isArray(reports)) return [];
  const searches = [];
  reports.forEach((report) => (report?.all_results || []).forEach((entry) => {
    const data = entry?.data;
    if (entry?.name !== 'search_nearby_places' || data?.ok !== true) return;
    const near = point(data.near);
    if (!near) return;
    const places = (Array.isArray(data.places) ? data.places : [])
      .map((place) => ({ ...point(place), name: String(place?.name || ''), category: String(place?.category || ''), distanceKm: Number(place?.distance_km), address: typeof place?.address === 'string' ? place.address : null, mapUrl: typeof place?.map_url === 'string' && /^https:\/\//.test(place.map_url) ? place.map_url : null }))
      .filter((place) => place.name && Number.isFinite(place.latitude))
      .sort((a, b) => a.distanceKm - b.distanceKm);
    searches.push({ category: String(data.category || ''), near: { ...near, label: String(data.near.label || 'Search centre') }, places });
  }));
  return searches;
}

/** Whether a location tool failed only because no location was known. */
export function needsLocation(reports) {
  return Array.isArray(reports) && reports.some((report) => (report?.tools_used || []).some((tool) => tool?.code === 'location_unknown'));
}

const ACTION_LABELS = {
  activate_plan: 'Make a draft plan your active program',
  organize_schedule: 'Move workouts in your week',
  add_workouts_to_calendar: 'Add workouts to your calendar',
  update_upcoming_workout: 'Change an upcoming workout',
  save_workout_feedback: 'Save workout feedback',
};

/** A readable name for the tool an action would run. */
export function actionLabel(tool) {
  return ACTION_LABELS[tool] || 'Apply a change';
}

/**
 * Keep the actions from GET /agent/actions that can still be approved:
 * status pending and not yet expired, newest first. Malformed rows are dropped.
 */
export function readPendingActions(payload, now = Date.now()) {
  if (!Array.isArray(payload)) throw new Error('RepWise returned an unexpected list of actions.');
  return payload
    .filter((action) => action && typeof action.id === 'string' && action.id && typeof action.reason === 'string' && action.status === 'pending')
    .map((action) => ({
      id: action.id,
      tool: String(action.tool_name || ''),
      label: actionLabel(action.tool_name),
      reason: action.reason,
      createdAt: Date.parse(action.created_at) || 0,
      expiresAt: Date.parse(action.expires_at) || 0,
    }))
    .filter((action) => action.expiresAt > now)
    .sort((a, b) => b.createdAt - a.createdAt);
}

const DECISION_LABELS = {
  executed: 'Approved · applied',
  failed: 'Approved · could not be applied',
  declined: 'Declined',
  expired: 'Expired',
  approved: 'Approved · applying',
};

/**
 * Past decisions from GET /agent/actions?status=all (everything but pending),
 * newest decision first. Malformed rows are dropped.
 */
export function readDecisionHistory(payload) {
  if (!Array.isArray(payload)) throw new Error('RepWise returned an unexpected list of actions.');
  return payload
    .filter((action) => action && typeof action.id === 'string' && typeof action.reason === 'string' && Object.hasOwn(DECISION_LABELS, action.status))
    .map((action) => {
      const failure = action.status === 'failed' && typeof action.result?.error === 'string' && action.result.error.length <= 200 ? action.result.error : null;
      return {
        id: action.id,
        label: actionLabel(action.tool_name),
        reason: action.reason,
        status: action.status,
        outcome: DECISION_LABELS[action.status],
        detail: failure,
        decidedAt: Date.parse(action.decided_at || action.expires_at) || 0,
      };
    })
    .sort((a, b) => b.decidedAt - a.decidedAt);
}

/** Path of the approve or decline route for one action. */
export function decisionPath(userId, actionId, decision) {
  if (decision !== 'approve' && decision !== 'decline') throw new Error('Unknown decision.');
  return `/students/${encodeURIComponent(userId)}/agent/actions/${encodeURIComponent(actionId)}/${decision}`;
}

/** Turn an ActionDecision into a short, readable outcome. */
export function readDecision(payload, decision, label = 'this change') {
  const action = payload?.action;
  if (!action || typeof action.status !== 'string') throw new Error('RepWise returned an unexpected decision.');
  if (decision === 'decline') return { ok: true, message: `Declined: ${label}. Nothing was changed.` };
  if (payload.executed === true && action.status === 'executed') {
    const extra = action.tool_name === 'activate_plan' ? ' Your active program was updated.' : '';
    return { ok: true, message: `Done: ${label}.${extra}` };
  }
  // The tool ran but refused (for example, the draft no longer exists).
  // Tool failures carry their explanation in `error` (ToolFailure).
  const text = action.result?.error ?? action.result?.message;
  const reason = typeof text === 'string' && text.length <= 200 ? ` ${text}` : '';
  return { ok: false, message: `RepWise couldn’t apply this change.${reason}` };
}

/** Explain why the server refused a decision, from its HTTP status. */
export function decisionErrorMessage(status) {
  if (status === 404) return 'This action no longer exists. The list was refreshed.';
  if (status === 409) return 'This action was already decided. The list was refreshed.';
  if (status === 410) return 'This action has expired. Ask RepWise again if you still want it.';
  if (status === 401) return 'Your session has expired. Please sign in again.';
  if (!status) return 'The connection was interrupted, so the change may or may not have been applied. Your programs and the list were refreshed.';
  return 'RepWise couldn’t record your decision. Please try again in a moment.';
}

/** "Expires in 12 min" for soon, otherwise "Expires at 23:40". */
export function expiryText(expiresAt, now = Date.now()) {
  const minutes = Math.ceil((expiresAt - now) / 60000);
  if (minutes <= 1) return 'Expires in less than a minute';
  if (minutes < 60) return `Expires in ${minutes} min`;
  return `Expires at ${new Date(expiresAt).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`;
}

/**
 * Split an answer into paragraphs and strip the Markdown bold markers the API adds.
 * Notes naming a pending action ID are left out: the approval box shows them.
 */
export function answerParagraphs(answer, pendingIds = []) {
  return String(answer).split(/\n{2,}/)
    .map((part) => part.replace(/\*\*(.+?)\*\*/g, '$1').trim())
    .filter((part) => part && !(part.startsWith('Note:') && pendingIds.some((id) => id && part.includes(id))));
}
