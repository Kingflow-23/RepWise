import { test } from 'node:test';
import assert from 'node:assert/strict';
import { formatDistance } from '../src/map-data.js';

test('distances are short and readable', () => {
  assert.equal(formatDistance(0.35), '350 m');
  assert.equal(formatDistance(2.44), '2.4 km');
  assert.equal(formatDistance(Number.NaN), '');
  assert.equal(formatDistance(-1), '');
});
