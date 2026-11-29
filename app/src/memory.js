import { authenticatedRequest, onSessionChange } from './auth.js';
import { expiresIn, factPath, forgetErrorMessage, memoryDate, memoryPath, readMemory } from './memory-data.js';
import { leave, replay } from './motion.js';
import { REFRESH_EVENT } from './activity.js';

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = String(text);
  if (className) node.className = className;
  return node;
}

/**
 * Settings card "What RepWise remembers": the facts the student approved
 * (each can be forgotten) and the temporary task summaries (read only).
 */
export function initializeMemory() {
  const card = document.getElementById('memory-card');
  const status = document.getElementById('memory-status');
  const facts = document.getElementById('memory-facts');
  const episodes = document.getElementById('memory-episodes');
  const episodeList = document.getElementById('memory-episode-list');
  const episodeSummary = document.getElementById('memory-episodes-summary');
  const episodeIntro = document.getElementById('memory-episodes-intro');
  const refresh = document.getElementById('memory-refresh');
  const error = document.getElementById('memory-error');
  let account = null;
  let revision = 0;
  let forgetting = false;

  function showError(message) {
    error.textContent = message; error.hidden = !message;
    if (message) error.focus({ preventScroll: true });
  }

  function confirmForget(item, fact, button) {
    // Two steps: the first press asks, the second forgets.
    if (button.dataset.confirm !== 'true') {
      button.dataset.confirm = 'true'; button.textContent = 'Forget for good?';
      button.classList.add('confirming'); replay(button, 'pop');
      setTimeout(() => { if (button.isConnected && !forgetting) { button.dataset.confirm = ''; button.textContent = 'Forget'; button.classList.remove('confirming'); } }, 4000);
      return;
    }
    forget(item, fact, button);
  }

  async function forget(item, fact, button) {
    if (!account || forgetting) return;
    const session = account;
    forgetting = true; button.disabled = true; button.textContent = 'Forgetting…'; showError('');
    try {
      await authenticatedRequest(factPath(account.user_id, fact.id), { method: 'DELETE' });
      if (account !== session) return;
      await leave(item); item.remove();
      status.textContent = facts.childElementCount ? `“${fact.text}” was forgotten.` : 'RepWise remembers no facts about you.';
    } catch (failure) {
      if (account !== session) return;
      showError(forgetErrorMessage(failure.status));
      if (failure.status === 404) { await leave(item); item.remove(); }
      else { button.disabled = false; button.textContent = 'Forget'; button.dataset.confirm = ''; button.classList.remove('confirming'); }
    } finally {
      forgetting = false;
    }
  }

  function render(memory) {
    facts.replaceChildren();
    memory.facts.forEach((fact, index) => {
      const item = element('li', null, 'memory-item');
      item.style.animationDelay = `${Math.min(index, 8) * 40}ms`;
      const body = element('div');
      body.append(element('p', fact.text), element('span', `Saved ${memoryDate(fact.createdAt)}`, 'memory-date'));
      const button = element('button', 'Forget', 'text-button memory-forget'); button.type = 'button';
      button.setAttribute('aria-label', `Forget: ${fact.text}`);
      button.addEventListener('click', () => confirmForget(item, fact, button));
      item.append(body, button);
      facts.append(item);
    });
    status.textContent = memory.facts.length
      ? `${memory.facts.length} ${memory.facts.length === 1 ? 'fact' : 'facts'} remembered.`
      : 'RepWise remembers no facts about you yet. Ask the assistant “Please remember that…” and approve it.';
    episodeList.replaceChildren();
    memory.episodes.forEach((episode) => {
      const item = element('li', null, 'memory-item episode');
      const body = element('div');
      body.append(element('p', episode.text), element('span', `${memoryDate(episode.createdAt)} · ${expiresIn(episode.expiresAt)}`, 'memory-date'));
      item.append(body);
      episodeList.append(item);
    });
    episodeSummary.textContent = String(memory.episodes.length);
    episodeIntro.textContent = memory.retentionDays
      ? `Short summaries of your recent requests, so the assistant can follow up. Each one is forgotten on its own after ${memory.retentionDays} days.`
      : 'Short summaries of your recent requests, forgotten on their own after a few days.';
    if (!memory.episodes.length) episodeList.append(element('li', 'No recent summaries.', 'memory-empty'));
  }

  async function load() {
    if (!account) return;
    const current = ++revision;
    refresh.disabled = true; status.textContent = 'Loading what RepWise remembers…'; status.classList.add('is-loading'); showError('');
    try {
      const memory = readMemory(await authenticatedRequest(memoryPath(account.user_id)));
      if (current === revision) render(memory);
    } catch (failure) {
      if (current !== revision) return;
      status.textContent = failure.status === 404
        ? 'Memory isn’t available on this RepWise server yet.'
        : 'Your memory couldn’t load. Use Refresh to try again.';
    } finally {
      if (current === revision) { refresh.disabled = false; status.classList.remove('is-loading'); }
    }
  }

  refresh.addEventListener('click', load);
  document.addEventListener(REFRESH_EVENT, load);
  // An approved "remember this" leaves the queue: reload when the queue gets shorter.
  let waiting = null;
  document.addEventListener('repwise:pending', (event) => {
    const count = Number(event.detail) || 0;
    if (account && waiting !== null && count < waiting) load();
    waiting = count;
  });
  onSessionChange((session) => {
    revision += 1; account = session; waiting = null;
    card.hidden = !session; facts.replaceChildren(); episodeList.replaceChildren();
    episodes.open = false; status.textContent = ''; showError('');
    if (session) load();
  });
}
