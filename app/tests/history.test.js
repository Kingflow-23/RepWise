import { test } from 'node:test';
import assert from 'node:assert/strict';
import { planHistory, planStatusLabel, viewerStatusText } from '../src/plan-data.js';
import { deletePlanErrorMessage } from '../src/history.js';

const plan = { title: 'Strength', summary: 'A week', safety_note: 'Stop if painful.', weeks: [{ workouts: [{ exercises: [{}] }] }] };

test('the history keeps readable plans of every known status, in order', () => {
  const records = planHistory([
    { id: 'a', status: 'active', plan },
    { id: 'b', status: 'archived', plan },
    { id: 'c', status: 'draft', plan },
    { id: 'd', status: 'weird', plan },
    { id: 'e', status: 'draft', plan: { title: 'broken' } },
    null,
  ]);
  assert.deepEqual(records.map((record) => record.id), ['a', 'b', 'c']);
  assert.throws(() => planHistory({}), /invalid/);
});

test('status labels and viewer banners match the plan status', () => {
  assert.equal(planStatusLabel('archived'), 'Archived');
  assert.equal(planStatusLabel('draft'), 'Draft · not active');
  assert.equal(viewerStatusText('active', false), 'YOUR ACTIVE PROGRAM');
  assert.equal(viewerStatusText('archived', true), 'ARCHIVED PROGRAM · NOT ACTIVE');
  assert.equal(viewerStatusText('draft', true), 'DRAFT PREVIEW · NOT ACTIVE');
});

test('deletion refusals are explained', () => {
  assert.match(deletePlanErrorMessage(404), /already deleted/);
  assert.match(deletePlanErrorMessage(500), /couldn’t be deleted/);
});
