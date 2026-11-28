import { test } from 'node:test';
import assert from 'node:assert/strict';
import { greeting, nextWorkout, programWorkouts, progressSummary } from '../src/today-data.js';
import { viewFromHash } from '../src/router.js';

const record = {
  plan: { weeks: [{ number: 1, workouts: [
    { day: 'Monday', focus: 'Legs', estimated_minutes: 40, exercises: [{}, {}] },
    { day: 'Wednesday', focus: 'Upper body', estimated_minutes: 35, exercises: [{}] },
    { day: 'Friday', focus: 'Full body', estimated_minutes: 45, exercises: [{}, {}, {}] },
  ] }] },
  workout_feedback: [
    { week_number: 1, workout_index: 0, completion_status: 'completed' },
    { week_number: 1, workout_index: 1, completion_status: 'not_completed' },
  ],
};

test('workouts carry their logged status, in plan order', () => {
  const workouts = programWorkouts(record);
  assert.deepEqual(workouts.map((w) => [w.day, w.state, w.status]), [['Monday', 'done', 'Done'], ['Wednesday', 'missed', 'Missed'], ['Friday', 'todo', 'To do']]);
  assert.equal(workouts[2].exercises, 3);
  assert.deepEqual(programWorkouts(null), []);
});

test('the next workout is the first without feedback', () => {
  const workouts = programWorkouts(record);
  assert.equal(nextWorkout(workouts).day, 'Friday');
  assert.equal(nextWorkout(workouts.map((w) => ({ ...w, state: 'done' }))), null);
  assert.equal(progressSummary(workouts), '2 of 3 workouts logged');
});

test('the greeting uses the first name and the time of day', () => {
  assert.equal(greeting('Alex Example', 9), 'Good morning, Alex.');
  assert.equal(greeting('Alex', 20), 'Good evening, Alex.');
  assert.equal(greeting('', 14), 'Good afternoon.');
});

test('hashes map to views; anything else is Today', () => {
  assert.equal(viewFromHash('#/coach'), 'coach');
  assert.equal(viewFromHash('#/program?x=1'), 'program');
  assert.equal(viewFromHash('#studio'), 'today');
  assert.equal(viewFromHash(''), 'today');
  assert.equal(viewFromHash('#/admin'), 'today');
});
