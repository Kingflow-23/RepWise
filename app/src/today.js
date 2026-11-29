import { onSessionChange } from './auth.js';
import { greeting, nextWorkout, programWorkouts, progressSummary, todayLabel } from './today-data.js';
import { replay } from './motion.js';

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
  let lastStates = new Map();
  let lastCount = 0;

  // Progress ring next to "Your week": fills as workouts are logged.
  const ns = 'http://www.w3.org/2000/svg';
  const ring = document.createElementNS(ns, 'svg');
  ring.setAttribute('viewBox', '0 0 74 74'); ring.setAttribute('class', 'today-ring'); ring.setAttribute('role', 'img');
  const RADIUS = 30; const CIRCUMFERENCE = 2 * Math.PI * RADIUS;
  const track = document.createElementNS(ns, 'circle');
  const fill = document.createElementNS(ns, 'circle');
  [track, fill].forEach((circle) => { circle.setAttribute('cx', '37'); circle.setAttribute('cy', '37'); circle.setAttribute('r', String(RADIUS)); });
  track.setAttribute('class', 'ring-track'); fill.setAttribute('class', 'ring-fill');
  fill.setAttribute('stroke-dasharray', String(CIRCUMFERENCE)); fill.style.strokeDashoffset = String(CIRCUMFERENCE);
  const label = document.createElementNS(ns, 'text');
  label.setAttribute('x', '37'); label.setAttribute('y', '42'); label.setAttribute('text-anchor', 'middle');
  ring.append(track, fill, label);
  const weekHeading = document.getElementById('today-week-title');
  const head = element('div', null, 'today-week-head');
  weekHeading.before(head); head.append(weekHeading, ring);
  function setRing(done, total) {
    const ratio = total ? done / total : 0;
    // A style change (not the attribute) so the CSS transition animates the fill.
    fill.style.strokeDashoffset = String(CIRCUMFERENCE * (1 - ratio));
    label.textContent = total ? `${Math.round(ratio * 100)}%` : '';
    ring.setAttribute('aria-label', total ? `${done} of ${total} workouts logged` : 'No program');
  }

  function showProgram(record) {
    weekList.replaceChildren();
    if (!record) {
      next = null;
      nextTitle.textContent = 'No active program yet';
      nextDetail.textContent = 'Create a plan from your profile, or ask RepWise to build one.';
      openWorkout.hidden = true; createPlan.hidden = false;
      weekSummary.textContent = '';
      setRing(0, 0); lastStates = new Map();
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
    const states = new Map();
    workouts.forEach((workout) => {
      const item = element('li', null, `today-week-item ${workout.state}`);
      const button = element('button', null, 'today-week-button');
      button.type = 'button';
      button.append(element('span', workout.day, 'today-week-day'), element('strong', workout.focus), element('span', workout.status, 'today-week-status'));
      button.addEventListener('click', () => plans.openWorkout(workout.weekNumber, workout.index));
      item.append(button);
      weekList.append(item);
      // A status that just changed (for example To do → Done) pops once.
      const key = `${workout.weekNumber}:${workout.index}`;
      const before = lastStates.get(key);
      if (before && before !== workout.state) replay(button.querySelector('.today-week-status'), 'pop');
      states.set(key, workout.state);
    });
    lastStates = states;
    weekSummary.textContent = progressSummary(workouts);
    setRing(workouts.filter((workout) => workout.state !== 'todo').length, workouts.length);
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
    if (count > lastCount) replay(badge, 'bump');
    lastCount = count;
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
    badge.hidden = true; lastCount = 0;
  });
}
