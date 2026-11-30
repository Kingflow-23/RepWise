/**
 * Ready-made requests the student can click instead of typing. Each Coach
 * template names the agent that usually answers it, shown as a hint.
 */
export const COACH_TEMPLATES = [
  { label: 'Reorganise my week', agent: 'Schedule', text: 'I missed Monday’s workout. Can you reorganise the rest of my week?' },
  { label: 'Free time to train', agent: 'Schedule', text: 'When am I free to train this week according to my calendar?' },
  { label: 'Book my workouts', agent: 'Schedule', text: 'Add this week’s workouts to my Google Calendar.' },
  { label: 'Gyms near me', agent: 'Location', text: 'Find gyms near me.', shareLocation: true },
  { label: 'How am I progressing?', agent: 'Performance', text: 'Summarise my last workouts and how my weights and reps progressed.' },
  { label: 'Make it easier', agent: 'Performance', text: 'My last workout felt too hard. Can you make the next one easier?' },
  { label: 'New draft plan', agent: 'Planning', text: 'Create a new draft plan focused on upper body strength.' },
  { label: 'Why this rest time?', agent: 'Knowledge', text: 'How long should I rest between sets for strength, and why?' },
  { label: 'Remember a preference', agent: 'Memory', text: 'Please remember that I prefer training in the morning.' },
];

/** Training focus ideas for "Create a new plan". */
export const PLAN_TEMPLATES = [
  { label: 'Stronger legs', text: 'Build stronger legs with beginner-friendly workouts.' },
  { label: 'Full body, short', text: 'Full-body strength with short, efficient sessions.' },
  { label: 'Upper body', text: 'Improve upper body strength and posture.' },
  { label: 'Back after a break', text: 'Get back into training gently after a few weeks off.' },
  { label: 'Endurance', text: 'Build endurance with bodyweight circuits.' },
];

/** The text a field should hold after a template is chosen, cut to the field's limit. */
export function applyTemplate(template, maxLength) {
  const text = String(template?.text || '').trim();
  if (!text) throw new Error('This template is empty.');
  return Number.isInteger(maxLength) && maxLength > 0 ? text.slice(0, maxLength) : text;
}
