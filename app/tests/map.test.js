import { test } from 'node:test';
import assert from 'node:assert/strict';
import { metresBetween, shouldReroute, formatDistance, formatDuration, readRoute, routeErrorMessage, routePath, routeSummary } from '../src/map-data.js';

test('following reroutes only after 30 s and 100 m', () => {
  const a = { latitude: 45.7597, longitude: 4.8422 };
  const near = { latitude: 45.7602, longitude: 4.8422 }; // ~56 m north
  const far = { latitude: 45.7612, longitude: 4.8422 }; // ~167 m north
  assert.ok(Math.abs(metresBetween(a, far) - 167) < 3);
  assert.equal(shouldReroute(null, 0, a, 1000), true);
  assert.equal(shouldReroute(a, 0, far, 10_000), false); // too soon
  assert.equal(shouldReroute(a, 0, near, 60_000), false); // too close
  assert.equal(shouldReroute(a, 0, far, 31_000), true);
});

test('the route path carries both points and the mode', () => {
  const path = routePath('u 1', { latitude: 45.76, longitude: 4.84 }, { latitude: 45.761, longitude: 4.859 }, 'bike');
  assert.equal(path, '/students/u%201/route?from_lat=45.76&from_lon=4.84&to_lat=45.761&to_lon=4.859&mode=bike');
});

test('durations and route summaries are readable', () => {
  assert.equal(formatDuration(30), '1 min');
  assert.equal(formatDuration(1140), '19 min');
  assert.equal(formatDuration(3900), '1 h 05');
  const route = readRoute({ mode: 'foot', distance_m: 1520, duration_s: 1140, coordinates: [[45.76, 4.84], [45.761, 4.859], ['x', 1]] });
  assert.equal(route.coordinates.length, 2);
  assert.equal(routeSummary(route), '1.5 km · 19 min on foot');
  assert.throws(() => readRoute({ coordinates: [[1, 2]] }), /couldn’t be read/);
  assert.match(routeErrorMessage(404), /No route/);
  assert.match(routeErrorMessage(422), /too long/);
});

test('distances are short and readable', () => {
  assert.equal(formatDistance(0.35), '350 m');
  assert.equal(formatDistance(2.44), '2.4 km');
  assert.equal(formatDistance(Number.NaN), '');
  assert.equal(formatDistance(-1), '');
});
