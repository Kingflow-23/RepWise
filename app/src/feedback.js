import { authenticatedRequest } from './auth.js';
import {
  COMPLETION_OPTIONS, DIFFICULTY_OPTIONS, feedbackBody, feedbackErrorMessage, feedbackOutcome, feedbackPath,
} from './feedback-data.js';
import { PERFORMANCE_SAVED_EVENT } from './performance.js';

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = String(text);
  if (className) node.className = className;
  return node;
}

let groupCount = 0;
function choices(legendText, options, current) {
  const name = `feedback-choice-${++groupCount}`;
  const group = element('fieldset', null, 'feedback-choices');
  group.append(element('legend', legendText));
  options.forEach(([value, label]) => {
    const wrapper = element('label', null, 'feedback-choice');
    const input = document.createElement('input');
    input.type = 'radio'; input.name = name; input.value = value; input.checked = value === current;
    wrapper.append(input, element('span', label));
    group.append(wrapper);
  });
  return { group, value: () => group.querySelector('input:checked')?.value };
}

/**
 * "How did it go?" for one workout of the active program.
 * onSaved(payload) receives the API result so the plan view can show an adapted workout.
 */
export function feedbackPanel({ userId, planId, weekNumber, workoutIndex, existing, dayOf, onSaved }) {
  const panel = element('section', null, 'performance-panel feedback-panel');
  panel.append(element('h4', existing ? 'Update how it went' : 'How did it go?'));
  panel.append(element('p', 'RepWise can adjust your next workout from this. A comment that mentions pain never changes your training automatically.', 'performance-intro'));
  const form = document.createElement('form');
  const completion = choices('Did you do this workout?', COMPLETION_OPTIONS, existing?.completion_status);
  const difficulty = choices('How hard did it feel?', DIFFICULTY_OPTIONS, existing?.difficulty);
  const commentId = `feedback-comment-${groupCount}`;
  const commentField = element('div', null, 'performance-field feedback-comment');
  const commentLabel = element('label', 'Comment (optional)'); commentLabel.htmlFor = commentId;
  const comment = document.createElement('textarea');
  Object.assign(comment, { id: commentId, maxLength: 500, rows: 2, placeholder: 'For example: the last set was hard, or my knee hurt.', value: existing?.comment || '' });
  commentField.append(commentLabel, comment);
  const error = element('p', null, 'auth-error'); error.hidden = true; error.setAttribute('role', 'alert'); error.tabIndex = -1;
  const status = element('p', null, 'performance-status'); status.setAttribute('role', 'status');
  const save = element('button', existing ? 'Update feedback' : 'Save feedback', 'assistant-approve'); save.type = 'submit';
  form.append(completion.group, difficulty.group, commentField, error, status, save);
  panel.append(form);

  let busy = false;
  const setBusy = (value) => { busy = value; form.querySelectorAll('input, textarea, button').forEach((control) => { control.disabled = value; }); };
  form.addEventListener('input', () => { error.hidden = true; error.textContent = ''; });
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (busy) return;
    let body;
    try { body = feedbackBody({ completion: completion.value(), difficulty: difficulty.value(), comment: comment.value }); }
    catch (failure) { error.textContent = failure.message; error.hidden = false; error.focus({ preventScroll: true }); return; }
    setBusy(true); status.textContent = 'Saving… RepWise may take a moment to review your next workout.';
    try {
      // Adapting the next workout can call the local model, so allow time.
      const payload = await authenticatedRequest(feedbackPath(userId, planId, weekNumber, workoutIndex), { method: 'POST', body, timeout: 300000 });
      const outcome = feedbackOutcome(payload, dayOf);
      document.dispatchEvent(new CustomEvent(PERFORMANCE_SAVED_EVENT));
      onSaved?.(payload, outcome);
      status.textContent = outcome.message;
      status.dataset.tone = outcome.tone;
    } catch (failure) {
      status.textContent = '';
      error.textContent = failure.name === 'ApiError' ? feedbackErrorMessage(failure.status) : failure.message;
      error.hidden = false; error.focus({ preventScroll: true });
    } finally { setBusy(false); }
  });
  return panel;
}
