/** Pure helpers for the after-workout feedback form. */

export const COMPLETION_OPTIONS = [
  ['completed', 'Completed'],
  ['partially_completed', 'Partly done'],
  ['not_completed', 'Not done'],
];

export const DIFFICULTY_OPTIONS = [
  ['much_too_easy', 'Much too easy'],
  ['slightly_too_easy', 'A bit easy'],
  ['just_right', 'Just right'],
  ['slightly_too_hard', 'A bit hard'],
  ['much_too_hard', 'Much too hard'],
];

const COMPLETION = new Set(COMPLETION_OPTIONS.map(([value]) => value));
const DIFFICULTY = new Set(DIFFICULTY_OPTIONS.map(([value]) => value));

export function feedbackPath(userId, planId, weekNumber, workoutIndex) {
  return `/students/${encodeURIComponent(userId)}/plans/${encodeURIComponent(planId)}/weeks/${encodeURIComponent(weekNumber)}/workouts/${encodeURIComponent(workoutIndex)}/feedback`;
}

/** Build the POST body; throws a readable error for a missing or invalid choice. */
export function feedbackBody({ completion, difficulty, comment }) {
  if (!COMPLETION.has(completion)) throw new Error('Choose whether you completed this workout.');
  if (!DIFFICULTY.has(difficulty)) throw new Error('Choose how hard the workout felt.');
  const text = typeof comment === 'string' ? comment.trim() : '';
  if (text.length > 500) throw new Error('Keep your comment within 500 characters.');
  return { completion_status: completion, difficulty, comment: text || null };
}

/**
 * Explain what happened after saving. The server's own message is not shown:
 * one of its variants can contain internal error details.
 */
export function feedbackOutcome(payload, dayOf = () => null) {
  if (!payload?.feedback || typeof payload.adapted !== 'boolean' || !payload.plan) {
    throw new Error('RepWise returned an unexpected feedback result.');
  }
  if (payload.adapted && payload.adapted_workout) {
    const { week_number: week, workout_index: index } = payload.adapted_workout;
    const day = dayOf(week, index);
    return { tone: 'ok', message: `Feedback saved. Your next workout${day ? ` (${day})` : ''} was adjusted to match how this one went.` };
  }
  if (payload.feedback.health_concern === true) {
    return {
      tone: 'warning',
      message: 'Feedback saved. Because your comment may mention pain or an injury, no workout was changed automatically. RepWise does not give medical advice: stop any exercise that hurts and talk to a health professional before increasing your training.',
    };
  }
  return { tone: 'ok', message: 'Feedback saved. Your next workout was not changed.' };
}

/** Explain a refused save from the HTTP status. */
export function feedbackErrorMessage(status) {
  if (status === 404) return 'This workout is no longer in your program. Refresh your programs.';
  if (status === 422) return 'Check your answers, then try again.';
  if (status === 401) return 'Your session has expired. Please sign in again.';
  return 'Your feedback couldn’t be saved. Please try again in a moment.';
}
