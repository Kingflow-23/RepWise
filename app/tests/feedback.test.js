import { test } from 'node:test';
import assert from 'node:assert/strict';
import { feedbackBody, feedbackErrorMessage, feedbackOutcome, feedbackPath } from '../src/feedback-data.js';

test('the feedback path is encoded', () => {
  assert.equal(feedbackPath('u 1', 'p/1', 1, 2), '/students/u%201/plans/p%2F1/weeks/1/workouts/2/feedback');
});

test('a body needs a completion and a difficulty; an empty comment becomes null', () => {
  assert.deepEqual(feedbackBody({ completion: 'completed', difficulty: 'just_right', comment: '  ' }), { completion_status: 'completed', difficulty: 'just_right', comment: null });
  assert.deepEqual(feedbackBody({ completion: 'not_completed', difficulty: 'much_too_hard', comment: ' Knee hurt ' }).comment, 'Knee hurt');
  assert.throws(() => feedbackBody({ difficulty: 'just_right' }), /completed this workout/);
  assert.throws(() => feedbackBody({ completion: 'completed', difficulty: 'impossible' }), /how hard/);
  assert.throws(() => feedbackBody({ completion: 'completed', difficulty: 'just_right', comment: 'x'.repeat(501) }), /500 characters/);
});

const base = { feedback: { health_concern: null }, plan: {}, adapted: false, adapted_workout: null, message: 'Feedback was saved, but adaptation failed: Traceback C:\\x.py' };

test('outcomes are explained without the server message', () => {
  const adapted = feedbackOutcome({ ...base, adapted: true, adapted_workout: { week_number: 1, workout_index: 1 } }, () => 'Friday');
  assert.deepEqual(adapted, { tone: 'ok', message: 'Feedback saved. Your next workout (Friday) was adjusted to match how this one went.' });
  const unchanged = feedbackOutcome(base);
  assert.equal(unchanged.message, 'Feedback saved. Your next workout was not changed.');
  assert.doesNotMatch(unchanged.message, /Traceback/);
});

test('a possible health concern says nothing changed and gives the safety note', () => {
  const outcome = feedbackOutcome({ ...base, feedback: { health_concern: true } });
  assert.equal(outcome.tone, 'warning');
  assert.match(outcome.message, /no workout was changed automatically/);
  assert.match(outcome.message, /health professional/);
});

test('unexpected results and refusals have readable messages', () => {
  assert.throws(() => feedbackOutcome({ adapted: true }), /unexpected feedback result/);
  assert.match(feedbackErrorMessage(404), /no longer in your program/);
  assert.match(feedbackErrorMessage(500), /couldn’t be saved/);
});
