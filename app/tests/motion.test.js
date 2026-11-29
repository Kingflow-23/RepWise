import { test } from 'node:test';
import assert from 'node:assert/strict';
import { celebrate, leave, reducedMotion, replay } from '../src/motion.js';

test('without a way to ask the device, motion counts as reduced and helpers do nothing', async () => {
  // Node has no matchMedia: the helpers must not throw and must not wait.
  assert.equal(reducedMotion(), true);
  assert.doesNotThrow(() => celebrate({ append() { throw new Error('should not animate'); } }));
  assert.doesNotThrow(() => replay({ classList: { add() { throw new Error('should not animate'); } } }, 'pop'));
  const started = Date.now();
  await leave({ offsetHeight: 10 });
  assert.ok(Date.now() - started < 50);
});

test('the device setting decides', (t) => {
  t.after(() => { delete globalThis.matchMedia; });
  globalThis.matchMedia = () => ({ matches: true });
  assert.equal(reducedMotion(), true);
  globalThis.matchMedia = () => ({ matches: false });
  assert.equal(reducedMotion(), false);
});
