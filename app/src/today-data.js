/** Pure helpers for the Today view, computed from the active program record. */

const STATUS = {
  completed: { label: 'Done', state: 'done' },
  partially_completed: { label: 'Partly done', state: 'partial' },
  not_completed: { label: 'Missed', state: 'missed' },
};

/** Every workout of the program in plan order, with its logged status. */
export function programWorkouts(record) {
  const weeks = Array.isArray(record?.plan?.weeks) ? record.plan.weeks : [];
  const feedback = Array.isArray(record?.workout_feedback) ? record.workout_feedback : [];
  const workouts = [];
  weeks.forEach((week) => (week.workouts || []).forEach((workout, index) => {
    const logged = feedback.find((item) => item.week_number === week.number && item.workout_index === index);
    const status = STATUS[logged?.completion_status] || { label: 'To do', state: 'todo' };
    workouts.push({
      weekNumber: week.number, index, day: workout.day, focus: workout.focus,
      minutes: workout.estimated_minutes, exercises: (workout.exercises || []).length,
      status: status.label, state: status.state,
    });
  }));
  return workouts;
}

/** The first workout without feedback, or null when everything is logged. */
export function nextWorkout(workouts) {
  return workouts.find((workout) => workout.state === 'todo') || null;
}

/** "2 of 3 workouts logged". */
export function progressSummary(workouts) {
  if (!workouts.length) return '';
  const logged = workouts.filter((workout) => workout.state !== 'todo').length;
  return `${logged} of ${workouts.length} ${workouts.length === 1 ? 'workout' : 'workouts'} logged`;
}

/** "Saturday 28 November" in the browser's language. */
export function todayLabel(date = new Date()) {
  return date.toLocaleDateString(undefined, { weekday: 'long', day: 'numeric', month: 'long' });
}

/** "Good morning, Alex." from the full name and the hour. */
export function greeting(fullName, hour = new Date().getHours()) {
  const first = String(fullName || '').trim().split(/\s+/)[0];
  const moment = hour < 12 ? 'Good morning' : hour < 18 ? 'Good afternoon' : 'Good evening';
  return first ? `${moment}, ${first}.` : `${moment}.`;
}
