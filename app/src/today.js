import { onSessionChange } from './auth.js';
import { greeting, nextWorkout, programWorkouts, progressSummary, todayLabel } from './today-data.js';

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = String(text);
  if (className) node.className = className;
  return node;
}

/**
 * The Today view: next workout, the program's workouts at a glance, actions
 * waiting for approval and a quick question for the coach. It only listens to
 * events from the other modules; it makes no requests of its own.
 */
export function initializeToday(plans) {
  const title = document.getElementById('today-title');
  const date = document.getElementById('today-date');
  const nextTitle = document.getElementById('today-next-title');
  const nextDetail = document.getElementById('today-next-detail');
  const openWorkout = document.getElementById('today-open-workout');
  const createPlan = document.getElementById('today-create-plan');
  const weekList = document.getElementById('today-week-list');
  const weekSummary = document.getElementById('today-week-summary');
  const pendingTitle = document.getElementById('today-pending-title');
  const pendingDetail = document.getElementById('today-pending-detail');
  const pendingLink = document.getElementById('today-pending-link');
  const badge = document.getElementById('nav-pending-badge');
  const askForm = document.getElementById('today-ask-form');
  const askInput = document.getElementById('today-ask-input');
  const profileNotice = document.getElementById('today-profile-notice');
  let next = null;

  function showProgram(record) {
    weekList.replaceChildren();
    if (!record) {
      next = null;
      nextTitle.textContent = 'No active program yet';
      nextDetail.textContent = 'Create a plan from your profile, or ask RepWise to build one.';
      openWorkout.hidden = true; createPlan.hidden = false;
      weekSummary.textContent = '';
      return;
    }
    const workouts = programWorkouts(record);
    next = nextWorkout(workouts);
    createPlan.hidden = true;
    if (next) {
      nextTitle.textContent = `${next.day} · ${next.focus}`;
      nextDetail.textContent = `${next.minutes} min · ${next.exercises} ${next.exercises === 1 ? 'exercise' : 'exercises'} · Week ${next.weekNumber}`;
      openWorkout.hidden = false;
    } else {
      nextTitle.textContent = 'Every workout is logged';
      nextDetail.textContent = 'Well done. Create your next plan, or ask RepWise what to do next.';
      openWorkout.hidden = true; createPlan.hidden = false;
    }
    workouts.forEach((workout) => {
      const item = element('li', null, `today-week-item ${workout.state}`);
      const button = element('button', null, 'today-week-button');
      button.type = 'button';
      button.append(element('span', workout.day, 'today-week-day'), element('strong', workout.focus), element('span', workout.status, 'today-week-status'));
      button.addEventListener('click', () => plans.openWorkout(workout.weekNumber, workout.index));
      item.append(button);
      weekList.append(item);
    });
    weekSummary.textContent = progressSummary(workouts);
  }

  openWorkout.addEventListener('click', () => { if (next) plans.openWorkout(next.weekNumber, next.index); });

  document.addEventListener('repwise:active-plan', (event) => showProgram(event.detail));
  document.addEventListener('repwise:pending', (event) => {
    const count = Number(event.detail) || 0;
    pendingTitle.textContent = count ? `${count} ${count === 1 ? 'action' : 'actions'} waiting for you` : 'No actions to approve';
    pendingDetail.textContent = count
      ? 'RepWise proposed changes. Nothing changes until you approve them.'
      : 'When RepWise proposes a change, it waits here for your approval.';
    pendingLink.hidden = !count;
    badge.hidden = !count; badge.textContent = count > 9 ? '9+' : String(count);
    badge.setAttribute('aria-label', `${count} waiting`);
  });
  document.addEventListener('repwise:profile', (event) => {
    profileNotice.hidden = event.detail.status !== 'missing';
  });

  askForm.addEventListener('submit', (event) => {
    event.preventDefault();
    const text = askInput.value.trim();
    if (!text) { askInput.focus(); return; }
    // Hand the question to the Coach view and send it there.
    document.dispatchEvent(new CustomEvent('repwise:navigate', { detail: 'coach' }));
    const message = document.getElementById('assistant-message');
    const form = document.getElementById('assistant-form');
    if (message.disabled) return;
    message.value = text; askInput.value = '';
    form.requestSubmit();
  });

  onSessionChange((session) => {
    title.textContent = session ? greeting(session.full_name) : 'Your training today.';
    date.textContent = session ? todayLabel() : '';
    askForm.reset(); profileNotice.hidden = true;
    showProgram(null);
    nextTitle.textContent = session ? 'Loading your program…' : '';
    badge.hidden = true;
  });
}
