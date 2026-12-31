import React, { useEffect, useMemo, useState } from 'react';
import { listExperiments, loadEvals, loadPresets, loadPrices, planExperiment, reasonOf, savePrices, startExperiment } from '../../runtimeApi';
import { buildSpec, parseValues, toggleDimensionValue, variableFields, weightsInWords } from '../../runtimeView';

const MODES = [
  ['compare', 'compare', 'the chat as it is, next to each value you pick, one change at a time'],
  ['tune', 'tune', 'go through the settings in turn, keeping a change only when it is a clear win'],
];

// Set up an experiment: which settings to try, what a dollar and a second are worth, and how much it may spend.
// Nothing is asked of a model until the plan has been shown and confirmed.
function ExperimentTab({ chatId, schema, onStarted }) {
  const [form, setForm] = useState({ name: '', mode: 'compare', repeats: 1, lambda: 10, mu: 0.01, maxCost: '', maxRuns: '', web: false, dimensions: [] });
  const [presets, setPresets] = useState([]);
  const [cases, setCases] = useState(null);
  const [running, setRunning] = useState(false);
  const [plan, setPlan] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const [custom, setCustom] = useState({ key: '', text: '' });
  const [prices, setPrices] = useState({});

  useEffect(() => {
    let stale = false;
    loadPresets(chatId).then((d) => { if (!stale) setPresets(d.presets); }).catch(() => {});
    loadEvals(chatId).then((d) => { if (!stale) setCases(d.cases.length); }).catch(() => {});
    listExperiments(chatId).then((d) => { if (!stale) setRunning(d.experiments.some((e) => e.status === 'running')); }).catch(() => {});
    return () => { stale = true; };
  }, [chatId]);

  const fields = useMemo(() => variableFields(schema), [schema]);
  const customField = fields.find((f) => f.key === custom.key);
  const set = (patch) => { setForm((f) => ({ ...f, ...patch })); setPlan(null); setError(null); };
  const has = (key, value) => form.dimensions.some((d) => d.key === key && d.values.includes(value));
  const toggle = (key, value) => set({ dimensions: toggleDimensionValue(form.dimensions, key, value) });

  const addCustom = () => {
    if (!customField) { setError('pick a setting first'); return; }
    const parsed = parseValues(customField, custom.text);
    if (parsed.error) { setError(`${customField.key}: ${parsed.error}`); return; }
    let dims = form.dimensions;
    parsed.values.forEach((v) => { if (!dims.some((d) => d.key === customField.key && d.values.includes(v))) dims = toggleDimensionValue(dims, customField.key, v); });
    set({ dimensions: dims });
    setCustom({ key: '', text: '' });
  };

  const check = async () => {
    setBusy(true);
    setError(null);
    try {
      const data = await planExperiment(chatId, buildSpec(form));
      setPlan(data);
      setPrices({});
    } catch (err) {
      setPlan(null);
      setError(reasonOf(err, 'could not plan that'));
    } finally {
      setBusy(false);
    }
  };

  const go = async () => {
    setBusy(true);
    setError(null);
    try {
      const started = await startExperiment(chatId, buildSpec(form));
      onStarted(started.id);
    } catch (err) {
      setError(reasonOf(err, 'could not start'));
    } finally {
      setBusy(false);
    }
  };

  const setPrice = async (model) => {
    const entry = prices[model] || {};
    try {
      const { yours } = await loadPrices();
      await savePrices({ ...yours, [model]: { input: Number(entry.input), output: Number(entry.output) } });
      await check();
    } catch (err) {
      setError(reasonOf(err, 'could not save that price'));
    }
  };

  const noQuestions = cases === 0;
  const nothingToTry = form.dimensions.length === 0;

  return (
    <div className="xp-pane">
      {noQuestions && <div className="modal-empty">add questions first: an experiment measures the agent on them.</div>}
      {running && <div className="setting-quiet xp-warn" role="status">an experiment is already running in this chat. look at the results tab, or stop it, before starting another.</div>}

      <div className="xp-row">
        <label className="xp-field grow">
          <span>name</span>
          <input type="text" value={form.name} placeholder="what you're finding out, e.g. is hybrid worth it" onChange={(e) => set({ name: e.target.value })} aria-label="experiment name" />
        </label>
      </div>

      <div className="setting-section-title">how to run it</div>
      <div className="xp-modes" role="radiogroup" aria-label="mode">
        {MODES.map(([value, label, about]) => (
          <button key={value} type="button" role="radio" aria-checked={form.mode === value} className={`xp-mode ${form.mode === value ? 'on' : ''}`} onClick={() => set({ mode: value })}>
            <strong>{label}</strong><span>{about}</span>
          </button>
        ))}
      </div>

      <div className="setting-section-title">what to try</div>
      {presets.map((preset) => (
        <div key={preset.name} className="xp-preset">
          <div className="xp-preset-head"><strong>{preset.title}</strong><span>{preset.about}</span></div>
          {preset.dimensions.length === 0 && <div className="setting-quiet">nothing to suggest here for this chat's provider</div>}
          {preset.dimensions.map((dim) => (
            <div key={dim.key} className="xp-dim">
              <code>{dim.key}</code>
              <span className="xp-values">
                {dim.values.map((value) => (
                  <label key={String(value)} className={`xp-value ${has(dim.key, value) ? 'on' : ''}`}>
                    <input type="checkbox" checked={has(dim.key, value)} onChange={() => toggle(dim.key, value)} aria-label={`${dim.key} ${String(value)}`} />
                    {String(value)}
                  </label>
                ))}
              </span>
            </div>
          ))}
        </div>
      ))}

      <div className="xp-preset">
        <div className="xp-preset-head"><strong>any other setting</strong><span>the ones that change how documents are indexed can't be compared here</span></div>
        <div className="xp-custom">
          <select value={custom.key} onChange={(e) => setCustom({ key: e.target.value, text: '' })} aria-label="setting to try">
            <option value="">choose a setting</option>
            {fields.map((f) => <option key={f.key} value={f.key}>{f.key}</option>)}
          </select>
          <input type="text" value={custom.text} disabled={!customField} aria-label="values to try"
            placeholder={customField ? (customField.type === 'bool' ? 'true, false' : customField.type === 'choice' ? customField.choices.map((c) => c.value).join(', ') : '0.2, 0.7') : 'values, separated by commas'}
            onChange={(e) => setCustom({ ...custom, text: e.target.value })}
            onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); addCustom(); } }} />
          <button type="button" className="settings-button" disabled={!customField} onClick={addCustom}>add</button>
        </div>
      </div>

      {form.dimensions.length > 0 && (
        <div className="xp-chosen" aria-label="chosen settings">
          {form.dimensions.map((d) => <span key={d.key} className="xp-chip on"><code>{d.key}</code> {d.values.map(String).join(', ')}</span>)}
        </div>
      )}

      <div className="setting-section-title">what counts as better</div>
      <div className="xp-row">
        <label className="xp-field">
          <span>cost weight</span>
          <input type="number" min="0" step="1" value={form.lambda} onChange={(e) => set({ lambda: e.target.value })} aria-label="cost weight" />
        </label>
        <label className="xp-field">
          <span>time weight</span>
          <input type="number" min="0" step="0.005" value={form.mu} onChange={(e) => set({ mu: e.target.value })} aria-label="time weight" />
        </label>
        <label className="xp-field">
          <span>repeats</span>
          <input type="number" min="1" max="10" value={form.repeats} onChange={(e) => set({ repeats: e.target.value })} aria-label="repeats" />
        </label>
      </div>
      <div className="setting-quiet">
        score − cost weight × dollars per question − time weight × seconds per question. With these weights {weightsInWords(Number(form.lambda) || 0, Number(form.mu) || 0)}.
        More repeats tell a real difference from luck; a variant only beats the baseline when it wins by more than the noise.
      </div>

      <div className="setting-section-title">limits</div>
      <div className="xp-row">
        <label className="xp-field">
          <span>stop after (dollars)</span>
          <input type="number" min="0" step="0.05" value={form.maxCost} placeholder="no limit" onChange={(e) => set({ maxCost: e.target.value })} aria-label="dollar limit" />
        </label>
        <label className="xp-field">
          <span>stop after (runs)</span>
          <input type="number" min="0" step="1" value={form.maxRuns} placeholder="no limit" onChange={(e) => set({ maxRuns: e.target.value })} aria-label="run limit" />
        </label>
        <label className="setting-tool xp-web">
          <input type="checkbox" checked={form.web} onChange={(e) => set({ web: e.target.checked })} />
          <span>let it use the web (results change between runs, which adds noise)</span>
        </label>
      </div>
      <div className="setting-quiet">Code never runs during an experiment, and nothing is written to the chat.</div>

      <div className="settings-actions">
        <button type="button" className="settings-button primary" disabled={busy || noQuestions || nothingToTry} onClick={check}>
          {busy && !plan ? 'checking…' : 'check the plan'}
        </button>
        {nothingToTry && !noQuestions && <span className="setting-quiet">pick at least one setting to try</span>}
      </div>
      {error && <div className="setting-error" role="alert">{error}</div>}

      {plan && (
        <section className="xp-plan" aria-label="the plan">
          <div className="xp-plan-head">
            <strong>{plan.runs}{plan.mode === 'tune' ? ' runs at most' : ' runs'}</strong>
            <span>{plan.cases} {plan.cases === 1 ? 'question' : 'questions'} × {plan.variants.length} {plan.variants.length === 1 ? 'setting' : 'settings'} × {plan.repeats} {plan.repeats === 1 ? 'time' : 'times'}</span>
          </div>
          <table className="index-table xp-table">
            <thead><tr><th>model</th><th>price</th></tr></thead>
            <tbody>
              {plan.models.map((m) => (
                <tr key={`${m.provider}-${m.model}`}>
                  <td>{m.provider} · {m.model || 'its default'}</td>
                  <td>
                    {m.local ? 'free, runs on this computer' : m.priced ? 'priced' : (
                      <span className="xp-price">
                        no price. $ per million tokens:
                        <input type="number" min="0" step="0.01" placeholder="in" aria-label={`input price of ${m.model}`}
                          onChange={(e) => setPrices({ ...prices, [m.model]: { ...prices[m.model], input: e.target.value } })} />
                        <input type="number" min="0" step="0.01" placeholder="out" aria-label={`output price of ${m.model}`}
                          onChange={(e) => setPrices({ ...prices, [m.model]: { ...prices[m.model], output: e.target.value } })} />
                        <button type="button" className="settings-button" onClick={() => setPrice(m.model)}>set</button>
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {plan.warnings.map((w) => <div key={w} className="setting-error">{w}</div>)}
          {plan.sends_to_cloud && <div className="setting-quiet">The questions and the passages they retrieve are sent to the provider, and the runs are billed to your key.</div>}
          <div className="settings-actions">
            <button type="button" className="settings-button primary" disabled={busy} onClick={go}>start {plan.runs} {plan.runs === 1 ? 'run' : 'runs'}</button>
          </div>
        </section>
      )}
    </div>
  );
}

export default ExperimentTab;
