import React, { useCallback, useEffect, useState } from 'react';
import { importQuestions, loadEvals, reasonOf, saveEvals } from '../../runtimeApi';
import { caseToForm, checkSummary, formToCase } from '../../runtimeView';

const LISTS = [
  ['contains', 'must include', 'one phrase per line; the case is ignored'],
  ['not_contains', 'must not include', 'one phrase per line'],
  ['contains_any', 'must include at least one of', 'one phrase per line'],
  ['cites', 'must be drawn from', 'document names, one per line'],
  ['tools_used', 'must call', 'tool names, one per line'],
  ['tools_avoided', 'must not call', 'tool names, one per line'],
];

// The questions the agent is measured on, and what counts as a good answer to each. Rules decide the verdict, so the
// same answer always scores the same; a rubric is only for what a rule can't say, and a model grades it.
function QuestionsTab({ chatId, onCount }) {
  const [forms, setForms] = useState(null);
  const [saved, setSaved] = useState('[]');
  const [open, setOpen] = useState(null);
  const [message, setMessage] = useState(null);

  const take = useCallback((cases) => {
    const next = cases.map(caseToForm);
    setForms(next);
    setSaved(JSON.stringify(next));
    onCount?.(cases.length);
  }, [onCount]);

  useEffect(() => {
    let stale = false;
    loadEvals(chatId).then((data) => { if (!stale) take(data.cases); }).catch(() => { if (!stale) setMessage({ text: 'could not load the questions', tone: 'error' }); });
    return () => { stale = true; };
  }, [chatId, take]);

  if (!forms) return <div className="modal-empty">{message ? message.text : 'loading…'}</div>;

  const dirty = JSON.stringify(forms) !== saved;
  const edit = (index, patch) => setForms((list) => list.map((f, i) => (i === index ? { ...f, ...patch } : f)));
  const add = () => { setForms((list) => [...list, caseToForm({ question: '' })]); setOpen(forms.length); };
  const remove = (index) => { setForms((list) => list.filter((_, i) => i !== index)); setOpen(null); };

  const save = async () => {
    setMessage(null);
    try {
      const data = await saveEvals(chatId, forms.map(formToCase));
      take(data.cases);
      setMessage({ text: 'saved', tone: 'ok' });
    } catch (err) {
      setMessage({ text: reasonOf(err, 'could not save the questions'), tone: 'error' });
    }
  };

  const fromHistory = async () => {
    setMessage(null);
    if (dirty) { setMessage({ text: 'save your changes first', tone: 'error' }); return; }
    try {
      const data = await importQuestions(chatId);
      take(data.cases);
      setMessage({ text: data.added ? `added ${data.added} from this chat` : 'nothing new in this chat', tone: 'ok' });
    } catch (err) {
      setMessage({ text: reasonOf(err, 'could not read this chat'), tone: 'error' });
    }
  };

  return (
    <div className="xp-pane">
      <div className="setting-quiet">
        Questions about this chat's documents, with rules for a good answer. Each experiment asks them all, so a few that
        matter beat many that don't. A question with no rules only has to be answered.
      </div>

      {forms.length === 0 && <div className="modal-empty">no questions yet</div>}
      <ul className="xp-cases">
        {forms.map((form, index) => {
          const item = formToCase(form);
          const isOpen = open === index;
          return (
            <li key={form.id || `new-${index}`} className={`xp-case ${isOpen ? 'open' : ''}`}>
              <div className="xp-case-head">
                <button type="button" className="xp-case-title" aria-expanded={isOpen} onClick={() => setOpen(isOpen ? null : index)}>
                  <span className="xp-case-question">{form.question || 'new question'}</span>
                  <span className="xp-chips">{checkSummary(item).map((text) => <span key={text} className="xp-chip">{text}</span>)}</span>
                </button>
                <button type="button" className="settings-button" onClick={() => remove(index)} aria-label={`remove question ${index + 1}`}>remove</button>
              </div>
              {isOpen && (
                <div className="xp-form">
                  <label className="xp-field">
                    <span>question</span>
                    <textarea rows={2} value={form.question} onChange={(e) => edit(index, { question: e.target.value })} aria-label="question" />
                  </label>
                  <div className="xp-grid">
                    {LISTS.map(([key, label, hint]) => (
                      <label key={key} className="xp-field">
                        <span>{label}</span>
                        <textarea rows={2} value={form[key]} placeholder={hint} aria-label={label} onChange={(e) => edit(index, { [key]: e.target.value })} />
                      </label>
                    ))}
                    <label className="xp-field">
                      <span>must match the pattern</span>
                      <input type="text" value={form.regex} placeholder="a regular expression" aria-label="pattern" onChange={(e) => edit(index, { regex: e.target.value })} />
                    </label>
                    <label className="xp-field">
                      <span>at most this many steps</span>
                      <input type="number" min="0" max="50" value={form.maxSteps} aria-label="most steps" onChange={(e) => edit(index, { maxSteps: e.target.value })} />
                    </label>
                  </div>
                  <label className="xp-field">
                    <span>a rubric, only if a rule can't say it</span>
                    <textarea rows={2} value={form.rubric} aria-label="rubric" placeholder="e.g. explains why delivery windows depend on the carrier"
                      onChange={(e) => edit(index, { rubric: e.target.value })} />
                    <em>a model grades this from 0 to 1, so it is noisier than the rules above</em>
                  </label>
                </div>
              )}
            </li>
          );
        })}
      </ul>

      <div className="settings-actions">
        <button type="button" className="settings-button" onClick={add}>add a question</button>
        <button type="button" className="settings-button" onClick={fromHistory}>add the questions asked in this chat</button>
        <button type="button" className="settings-button primary" disabled={!dirty} onClick={save}>save questions</button>
        {message && <span className={`settings-message ${message.tone}`} role="status">{message.text}</span>}
      </div>
    </div>
  );
}

export default QuestionsTab;
