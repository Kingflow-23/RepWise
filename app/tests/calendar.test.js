import { test } from 'node:test';
import assert from 'node:assert/strict';
import { calendarGuidance, connectCommand, connectErrorMessage, readCalendarStatus } from '../src/calendar-data.js';

test('the connect button is offered only when the client is set up but the account is not connected', () => {
  assert.equal(calendarGuidance({ clientConfigured: true, connected: false }, 'A').canConnect, true);
  assert.ok(!calendarGuidance({ clientConfigured: false, connected: false }, 'A').canConnect);
  assert.ok(!calendarGuidance({ clientConfigured: true, connected: true }, 'A').canConnect);
});

test('connection failures are explained', () => {
  assert.match(connectErrorMessage(403), /computer that runs RepWise/);
  assert.match(connectErrorMessage(504), /3 minutes/);
  assert.match(connectErrorMessage(0), /Refresh the status/);
  assert.match(connectErrorMessage(502), /couldn’t complete/);
});

test('the connect command uses the sign-in name only when it is safe to quote', () => {
  assert.equal(connectCommand('Alex Example'), 'python -m scripts.connect_google_calendar connect "Alex Example"');
  assert.equal(connectCommand('Al"ex $(rm)'), 'python -m scripts.connect_google_calendar connect "Your sign-in name"');
  assert.equal(connectCommand(''), 'python -m scripts.connect_google_calendar connect "Your sign-in name"');
});

test('only explicit true values count as configured or connected', () => {
  assert.deepEqual(readCalendarStatus({ client_configured: true, connected: 'yes' }), { clientConfigured: true, connected: false });
  assert.deepEqual(readCalendarStatus(null), { clientConfigured: false, connected: false });
});

test('guidance depends on what is missing', () => {
  const connected = calendarGuidance({ clientConfigured: true, connected: true }, 'Alex');
  assert.equal(connected.summary, 'Connected');
  assert.equal(connected.command, null);
  assert.match(connected.text, /only after you approve/);

  const notConnected = calendarGuidance({ clientConfigured: true, connected: false }, 'Alex');
  assert.equal(notConnected.summary, 'Not connected');
  assert.match(notConnected.command, /connect "Alex"$/);

  const notSetUp = calendarGuidance({ clientConfigured: false, connected: false }, 'Alex');
  assert.equal(notSetUp.summary, 'Not set up');
  assert.match(notSetUp.text, /client_secret\.json/);
});
