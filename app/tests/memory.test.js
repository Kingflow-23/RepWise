import { test } from 'node:test';
import assert from 'node:assert/strict';
import { expiresIn, factPath, forgetErrorMessage, memoryPath, readMemory } from '../src/memory-data.js';

test('memory paths encode the account and the fact', () => {
  assert.equal(memoryPath('a b'), '/students/a%20b/memory');
  assert.equal(factPath('a', 7), '/students/a/memory/facts/7');
});

test('readable facts and summaries are kept, newest first', () => {
  const memory = readMemory({
    facts: [
      { fact_id: 1, fact: 'Prefers mornings', created_at: '2026-11-01T08:00:00+00:00' },
      { fact_id: 2, fact: '  Has a knee brace  ', created_at: '2026-11-20T08:00:00+00:00' },
      { fact_id: 'x', fact: 'Broken', created_at: '2026-11-20T08:00:00+00:00' },
      { fact_id: 3, fact: '   ', created_at: '2026-11-20T08:00:00+00:00' },
    ],
    episodes: [{ episode_id: 4, episode: 'Reorganised the week', created_at: '2026-11-28T08:00:00+00:00', expires_at: '2026-12-05T08:00:00+00:00' }],
    episode_retention_days: 7,
  });
  assert.deepEqual(memory.facts.map((fact) => [fact.id, fact.text]), [[2, 'Has a knee brace'], [1, 'Prefers mornings']]);
  assert.equal(memory.episodes[0].text, 'Reorganised the week');
  assert.equal(memory.retentionDays, 7);
  assert.throws(() => readMemory({ facts: [] }), /unexpected memory/);
});

test('expiry text and forget errors', () => {
  const now = Date.parse('2026-11-29T08:00:00Z');
  assert.equal(expiresIn('2026-12-04T08:00:00Z', now), 'Forgotten in 5 days');
  assert.equal(expiresIn('2026-11-30T08:00:00Z', now), 'Forgotten tomorrow');
  assert.equal(expiresIn('2026-11-28T08:00:00Z', now), 'Forgotten today');
  assert.match(forgetErrorMessage(404), /already forgotten/);
  assert.match(forgetErrorMessage(0), /interrupted/);
});
