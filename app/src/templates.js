import { applyTemplate } from './templates-data.js';
import { replay } from './motion.js';

/**
 * Show clickable request templates above a text field. Clicking one fills the
 * field (it is not sent): the student can still edit it before sending.
 *
 * @param {HTMLElement} container The chips group.
 * @param {HTMLTextAreaElement|HTMLInputElement} field The field to fill.
 * @param {{label: string, text: string, agent?: string}[]} templates
 * @param {(template: object) => void} [onChoose] Extra work after filling.
 */
export function mountTemplates(container, field, templates, onChoose) {
  container.replaceChildren();
  templates.forEach((template, index) => {
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'template-chip';
    chip.style.animationDelay = `${index * 35}ms`;
    chip.textContent = template.label;
    if (template.agent) {
      const hint = document.createElement('small');
      hint.textContent = template.agent;
      chip.append(hint);
    }
    chip.title = template.text;
    chip.addEventListener('click', () => {
      if (field.disabled) return;
      field.value = applyTemplate(template, field.maxLength);
      field.dispatchEvent(new Event('input', { bubbles: true }));
      field.focus();
      field.setSelectionRange?.(field.value.length, field.value.length);
      replay(chip, 'pop');
      replay(field, 'field-flash');
      onChoose?.(template);
    });
    container.append(chip);
  });
}
