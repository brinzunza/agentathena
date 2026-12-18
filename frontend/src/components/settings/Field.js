import React, { useEffect, useId, useState } from 'react';
import {
  inputText, isModified, mapValue, parseInput, rangeText, requirementNote, setMapValue, toggleTool, toolIsOn,
  unsupportedReason, valueOf,
} from '../../settings';

// One setting, drawn from its schema entry. Typed values are checked as they are typed and saved when the box
// loses focus or Enter is pressed (Escape puts back what was there); switches, choices and sliders save at once.
function Field({ field, schema, values, error, provider, models, pending, inactive, onCommit, onReset }) {
  const id = useId();
  const current = valueOf(field, values);
  const [text, setText] = useState(() => inputText(field, values));
  const [problem, setProblem] = useState(null);
  const modified = isModified(field, values);
  const unsupported = unsupportedReason(field, provider);
  const waiting = requirementNote(field, schema);
  const shown = problem || error;

  // Follow the saved value when it changes from outside (a reset, an import, another field's side effect)
  const saved = JSON.stringify(current);
  useEffect(() => { setText(inputText(field, values)); setProblem(null); }, [saved]); // eslint-disable-line react-hooks/exhaustive-deps

  const commitText = (raw = text) => {
    const result = parseInput(field, raw);
    if (result.error) { setProblem(result.error); return; }
    setProblem(null);
    if (JSON.stringify(result.value) !== saved) onCommit(field.key, result.value);
  };

  const keys = (e) => {
    if (e.key === 'Enter' && field.type !== 'text' && field.type !== 'list') e.target.blur();
    if (e.key === 'Escape' && text !== inputText(field, values)) {
      e.stopPropagation();
      setText(inputText(field, values));
      setProblem(null);
    }
  };

  const hasRange = (field.type === 'int' || field.type === 'float') && field.min !== undefined && field.max !== undefined;
  const slider = field.type === 'float' && hasRange;

  let control = null;
  if (field.type === 'bool') {
    control = (
      <input id={id} type="checkbox" className="setting-check" checked={!!current}
        onChange={(e) => onCommit(field.key, e.target.checked)} />
    );
  } else if (field.type === 'int' || field.type === 'float') {
    control = (
      <span className="setting-number-wrap">
        {slider && (
          <input type="range" className="setting-slider" min={field.min} max={field.max} step={field.step || 0.01}
            value={Number.isNaN(Number(text)) || text === '' ? field.min : Math.min(field.max, Math.max(field.min, Number(text)))}
            aria-label={`${field.label} slider`}
            onChange={(e) => { setText(e.target.value); setProblem(null); }}
            onMouseUp={(e) => commitText(e.target.value)} onTouchEnd={(e) => commitText(e.target.value)}
            onKeyUp={(e) => commitText(e.target.value)} />
        )}
        <input id={id} type="number" inputMode="decimal" className="setting-number" value={text}
          min={field.min} max={field.max} step={field.step || (field.type === 'int' ? 1 : 'any')}
          aria-invalid={!!shown} aria-describedby={`${id}-help`}
          onChange={(e) => { setText(e.target.value); setProblem(null); }}
          onBlur={() => commitText()} onKeyDown={keys} />
        {field.unit && <span className="setting-unit">{field.unit}</span>}
      </span>
    );
  } else if (field.type === 'choice') {
    control = field.choices.length <= 4 ? (
      <span className="setting-segments" role="radiogroup" aria-label={field.label}>
        {field.choices.map((choice) => (
          <button key={String(choice.value)} type="button" role="radio" aria-checked={current === choice.value}
            className={`setting-segment ${current === choice.value ? 'on' : ''}`}
            onClick={() => current !== choice.value && onCommit(field.key, choice.value)}>
            {choice.label}
          </button>
        ))}
      </span>
    ) : (
      <select id={id} className="setting-select" value={current} onChange={(e) => onCommit(field.key, e.target.value)}>
        {field.choices.map((choice) => <option key={String(choice.value)} value={choice.value}>{choice.label}</option>)}
      </select>
    );
  } else if (field.type === 'str') {
    const listId = field.key === 'llm_model' || field.key === 'llm_utility_model' ? `${id}-models` : undefined;
    control = (
      <>
        <input id={id} type="text" className="setting-text" value={text} placeholder={field.placeholder || ''}
          list={listId} spellCheck={false} autoComplete="off" aria-invalid={!!shown} aria-describedby={`${id}-help`}
          onChange={(e) => { setText(e.target.value); setProblem(null); }} onBlur={() => commitText()} onKeyDown={keys} />
        {listId && models && models.length > 0 && (
          <datalist id={listId}>{models.map((name) => <option key={name} value={name} />)}</datalist>
        )}
      </>
    );
  } else if (field.type === 'text' || field.type === 'list') {
    control = (
      <textarea id={id} className="setting-area" rows={field.type === 'text' ? 5 : 3} value={text} spellCheck={false}
        placeholder={field.type === 'list' ? 'one per line' : ''} aria-invalid={!!shown} aria-describedby={`${id}-help`}
        onChange={(e) => { setText(e.target.value); setProblem(null); }} onBlur={() => commitText()} onKeyDown={keys} />
    );
  } else if (field.type === 'multichoice') {
    control = (
      <div className="setting-tools" role="group" aria-label={field.label}>
        {field.choices.map((choice) => (
          <label key={choice.value} className="setting-tool">
            <input type="checkbox" checked={toolIsOn(field, values, choice.value)}
              onChange={(e) => onCommit(field.key, toggleTool(field, values, choice.value, e.target.checked))} />
            <code>{choice.label}</code>
          </label>
        ))}
      </div>
    );
  } else if (field.type === 'map') {
    control = (
      <div className="setting-map">
        {field.keys.map((key) => (
          <label key={key} className="setting-map-row">
            <code>{key}</code>
            <select className="setting-select" value={mapValue(field, values, key)}
              onChange={(e) => onCommit(field.key, setMapValue(field, values, key, e.target.value))}>
              {field.choices.map((choice) => <option key={choice.value} value={choice.value}>{choice.label}</option>)}
            </select>
          </label>
        ))}
      </div>
    );
  }

  const inline = field.type === 'bool' || field.type === 'int' || field.type === 'float' || field.type === 'choice' || field.type === 'str';
  const chosen = field.type === 'choice' ? field.choices.find((c) => c.value === current) : null;
  const range = hasRange ? rangeText(field) : '';

  return (
    <div className={`setting ${inline ? 'inline' : ''} ${unsupported ? 'unsupported' : ''} ${modified ? 'modified' : ''} ${inactive ? 'inactive' : ''}`} data-setting={field.key}>
      <div className="setting-head">
        <label className="setting-label" htmlFor={id}>{field.label}</label>
        {modified ? (
          <button type="button" className="setting-reset" onClick={() => onReset(field)} title={`back to the default (${JSON.stringify(field.default)})`}
            aria-label={`reset ${field.label} to its default`}>
            <i aria-hidden="true" />
          </button>
        ) : <span className="setting-reset-space" />}
        <span className="setting-tags">
          {field.reindex && <span className="setting-tag" title="changing this means the documents have to be indexed again">re-index</span>}
          {field.cost && <span className="setting-tag" title={field.cost}>{field.cost}</span>}
          {pending && <span className="setting-tag pending">not applied</span>}
        </span>
      </div>
      <div className="setting-control">{control}</div>
      <div className="setting-notes" id={`${id}-help`}>
        {shown && <span className="setting-error" role="alert">{shown}</span>}
        {unsupported && <span className="setting-warn">not used here: {unsupported}</span>}
        {!shown && <span>{chosen && chosen.help ? `${chosen.label}: ${chosen.help}. ` : ''}{field.help}</span>}
        {range && !shown && <span className="setting-range">{range}</span>}
        {waiting && <span className="setting-range">{waiting}</span>}
        <code className="setting-key">{field.key}</code>
      </div>
    </div>
  );
}

export default Field;
