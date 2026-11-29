import { test } from 'node:test';
import assert from 'node:assert/strict';
import { applyTemplate, COACH_TEMPLATES, PLAN_TEMPLATES } from '../src/templates-data.js';
import { highlightSegments } from '../src/plan-data.js';

test('every template fits its field and has a label', () => {
  COACH_TEMPLATES.forEach((template) => {
    assert.ok(template.label && template.agent);
    assert.ok(template.text.length >= 1 && template.text.length <= 1000);
  });
  PLAN_TEMPLATES.forEach((template) => {
    assert.ok(template.label);
    assert.ok(template.text.length >= 3 && template.text.length <= 300);
  });
});

test('a template fills the field, cut to its limit', () => {
  assert.equal(applyTemplate({ text: '  Find gyms near me.  ' }), 'Find gyms near me.');
  assert.equal(applyTemplate({ text: 'abcdef' }, 3), 'abc');
  assert.throws(() => applyTemplate({ text: ' ' }), /empty/);
});

test('matched words are highlighted, whole words only, without losing text', () => {
  const text = 'Squats build legs. A squat-like move; SQUAT depth matters.';
  const parts = highlightSegments(text, ['squat', 'legs', 'x', 'squat']);
  assert.equal(parts.map((part) => part.text).join(''), text);
  assert.deepEqual(parts.filter((part) => part.match).map((part) => part.text), ['legs', 'squat', 'SQUAT']);
  assert.deepEqual(highlightSegments('', ['a']), []);
  assert.deepEqual(highlightSegments('Rest (60 s)', ['(60']), [{ text: 'Rest ', match: false }, { text: '(60', match: true }, { text: ' s)', match: false }]);
  assert.deepEqual(highlightSegments('Plain', null), [{ text: 'Plain', match: false }]);
});
