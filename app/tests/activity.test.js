import { test } from 'node:test';
import assert from 'node:assert/strict';
import { busyViews, describeCall, elapsedText, pillText, readHealth } from '../src/activity-data.js';
import { onActivity, request } from '../src/api.js';

test('each request is named and tied to the tab that started it', () => {
  assert.deepEqual(describeCall('POST', '/students/a/plans'), { label: 'Generating your plan', view: 'program' });
  assert.deepEqual(describeCall('POST', '/students/a/agent/requests'), { label: 'Asking the assistant', view: 'coach' });
  assert.equal(describeCall('POST', '/students/a/agent/actions/x/decline').view, 'coach');
  assert.equal(describeCall('POST', '/students/a/plans/p/weeks/1/workouts/0/feedback').label, 'Saving feedback and adapting your next workout');
  assert.equal(describeCall('GET', '/students/a/plans?status=draft&limit=20').view, 'program');
  assert.equal(describeCall('DELETE', '/students/a/memory/facts/3').view, 'settings');
  assert.equal(describeCall('GET', '/students/a/history').view, 'progress');
  assert.deepEqual(describeCall('GET', '/health'), { label: 'Checking the API', view: null });
  assert.deepEqual(describeCall('PATCH', '/unknown'), { label: 'Talking to RepWise', view: null });
});

test('busy views, elapsed time and the pill text', () => {
  const calls = [
    { id: 1, method: 'POST', path: '/students/a/plans', started: 0 },
    { id: 2, method: 'GET', path: '/health', started: 0 },
  ];
  assert.deepEqual([...busyViews(calls)], ['program']);
  assert.equal(elapsedText(0, 75000), '1:15');
  assert.equal(pillText([calls[0]], null), 'Generating your plan');
  assert.equal(pillText(calls, null), '2 requests running');
  assert.equal(pillText([], { label: 'API ready' }), 'API ready');
});

test('the health report becomes a short state with its problems', () => {
  const ok = readHealth({ status: 'ok', retrieval: 'ready', ollama: { status: 'reachable' }, models: { generation: { name: 'qwen3.5:4b' }, agents: { name: 'qwen3.5:4b' } }, problems: [] });
  assert.equal(ok.state, 'ok');
  assert.deepEqual(ok.details, ['Knowledge base: ready', 'Ollama: reachable', 'Models: qwen3.5:4b']);
  const degraded = readHealth({ status: 'degraded', problems: ['Ollama is not reachable: refused', 42] });
  assert.equal(degraded.label, 'API degraded');
  assert.deepEqual(degraded.problems, ['Ollama is not reachable: refused']);
  assert.throws(() => readHealth({ status: 'broken' }), /unexpected/);
});

test('requests are listed while they run and removed when they end, even on failure', async (t) => {
  const seen = [];
  const stop = onActivity((calls) => seen.push(calls.map((call) => call.path)));
  t.mock.method(globalThis, 'fetch', async () => new Response('', { status: 500 }));
  await assert.rejects(request('/students/a/history'));
  stop();
  assert.deepEqual(seen, [[], ['/students/a/history'], []]);
});
