/**
 * Small, satisfying feedback animations. Every helper does nothing when the
 * device asks for reduced motion, so content and focus never depend on them.
 */

export function reducedMotion() {
  try { return matchMedia('(prefers-reduced-motion: reduce)').matches; } catch { return true; }
}

/** Replay a CSS animation class on an element (for example "pop" or "bump"). */
export function replay(element, className) {
  if (!element || reducedMotion()) return;
  element.classList.remove(className);
  // Reading layout restarts the animation when the class is added again.
  void element.offsetWidth;
  element.classList.add(className);
  element.addEventListener('animationend', () => element.classList.remove(className), { once: true });
}

/**
 * A short burst of confetti from an element, for finishing a workout.
 * Pure DOM and CSS; removed after it plays.
 */
export function celebrate(anchor, { pieces = 18 } = {}) {
  if (!anchor || reducedMotion()) return;
  const burst = document.createElement('span');
  burst.className = 'confetti-burst';
  burst.setAttribute('aria-hidden', 'true');
  const colours = ['#e9b28d', '#b9dca6', '#7fb3ff', '#f0d2bb', '#e58a59'];
  for (let index = 0; index < pieces; index += 1) {
    const piece = document.createElement('i');
    const angle = (index / pieces) * Math.PI * 2 + Math.random() * 0.4;
    const distance = 46 + Math.random() * 46;
    piece.style.setProperty('--x', `${Math.cos(angle) * distance}px`);
    piece.style.setProperty('--y', `${Math.sin(angle) * distance - 24}px`);
    piece.style.setProperty('--r', `${Math.round(Math.random() * 540 - 270)}deg`);
    piece.style.background = colours[index % colours.length];
    piece.style.animationDelay = `${Math.random() * 60}ms`;
    burst.append(piece);
  }
  anchor.append(burst);
  setTimeout(() => burst.remove(), 1100);
}

/**
 * Collapse and fade an element out, then resolve. Resolves at once when
 * motion is reduced, so callers can always await it.
 */
export function leave(element) {
  if (!element || reducedMotion()) return Promise.resolve();
  return new Promise((resolve) => {
    element.style.height = `${element.offsetHeight}px`;
    element.classList.add('leaving');
    const done = () => resolve();
    element.addEventListener('transitionend', done, { once: true });
    setTimeout(done, 450);
    requestAnimationFrame(() => { element.style.height = '0px'; });
  });
}

/** A check mark that draws itself, to put before a "saved" message. */
export function savedCheck() {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24'); svg.setAttribute('class', 'saved-check'); svg.setAttribute('aria-hidden', 'true');
  const path = document.createElementNS(ns, 'path');
  path.setAttribute('d', 'M5 12.5l4.5 4.5L19 7'); path.setAttribute('fill', 'none');
  path.setAttribute('stroke', 'currentColor'); path.setAttribute('stroke-width', '2.6');
  path.setAttribute('stroke-linecap', 'round'); path.setAttribute('stroke-linejoin', 'round');
  svg.append(path);
  return svg;
}

/** Set a status line's text with the drawing check in front. */
export function showSaved(element, text) {
  element.replaceChildren(savedCheck(), document.createTextNode(text));
}
