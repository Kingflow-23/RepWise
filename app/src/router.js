import { onSessionChange } from './auth.js';

export const VIEWS = ['today', 'program', 'coach', 'progress', 'settings'];
const TITLES = { today: 'Today', program: 'Program', coach: 'Coach', progress: 'Progress', settings: 'Settings' };

/** The view named by a location hash such as "#/coach"; unknown hashes give "today". */
export function viewFromHash(hash) {
  const name = String(hash || '').replace(/^#\/?/, '').split(/[/?]/)[0];
  return VIEWS.includes(name) ? name : 'today';
}

/**
 * Tab navigation for signed-in students. Signed out, only the studio landing
 * (3D figure and sign-in) shows. Other modules ask for a view with
 * `document.dispatchEvent(new CustomEvent('repwise:navigate', { detail: 'program' }))`.
 */
export function initializeRouter() {
  const nav = document.getElementById('app-nav');
  const title = document.getElementById('view-title');
  const views = [...document.querySelectorAll('.app-view')];
  const links = [...nav.querySelectorAll('[data-nav]')];
  let signedIn = false;

  function show(view, { focus = false } = {}) {
    if (!signedIn) return;
    views.forEach((section) => { section.hidden = section.dataset.view !== view; });
    links.forEach((link) => {
      if (link.dataset.nav === view) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
      link.classList.toggle('active', link.dataset.nav === view);
    });
    title.textContent = TITLES[view];
    document.body.dataset.view = view;
    document.title = `${TITLES[view]} · RepWise`;
    if (focus) {
      window.scrollTo({ top: 0, behavior: 'instant' });
      const heading = document.querySelector(`.app-view[data-view="${view}"] h1, .app-view[data-view="${view}"] h2`);
      if (heading) { heading.setAttribute('tabindex', '-1'); heading.focus({ preventScroll: true }); }
    }
  }

  // Navigation asked by code (for example "open this workout") must not move
  // focus or scroll: the caller does that itself.
  let quiet = false;
  function navigate(view) {
    if (!VIEWS.includes(view)) return;
    if (viewFromHash(location.hash) === view && location.hash.startsWith('#/')) { show(view); return; }
    show(view);
    quiet = true;
    location.hash = `#/${view}`;
  }

  window.addEventListener('hashchange', () => {
    // Plain anchors such as "#studio" (skip link) are not views.
    if (location.hash.startsWith('#/')) show(viewFromHash(location.hash), { focus: !quiet });
    quiet = false;
  });
  document.addEventListener('repwise:navigate', (event) => navigate(event.detail));

  onSessionChange((session) => {
    signedIn = Boolean(session);
    nav.hidden = !signedIn;
    document.getElementById('rail-landing').hidden = signedIn;
    document.getElementById('landing-nav').hidden = signedIn;
    document.querySelector('.workspace').hidden = signedIn;
    title.hidden = !signedIn;
    if (signedIn) show(viewFromHash(location.hash));
    else {
      views.forEach((section) => { section.hidden = true; });
      delete document.body.dataset.view;
      document.title = 'RepWise — Your training studio';
    }
  });
  return { navigate };
}
