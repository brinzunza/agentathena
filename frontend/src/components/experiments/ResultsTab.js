import React, { useCallback, useEffect, useRef, useState } from 'react';
import { applyExperiment, deleteExperiment, listExperiments, loadExperiment, reasonOf, stopExperiment } from '../../runtimeApi';
import {
  cellTone, describeOverrides, isActiveRun, money, passGrid, percent, points, progressPercent, seconds, statusText, tableRows, tokens,
  verdictLabel,
} from '../../runtimeView';

const POLL_MS = 2000;

// What an experiment found. While it runs the numbers fill in; afterwards the recommended settings can be put on the chat.
function ResultsTab({ chatId, selectedId, onSelect, onApplied }) {
  const [list, setList] = useState(null);
  const [experiment, setExperiment] = useState(null);
  const [message, setMessage] = useState(null);
  const [cell, setCell] = useState(null);          // { question, variant, runs } shown under the grid
  const timer = useRef(null);

  const refreshList = useCallback(() => listExperiments(chatId).then((d) => { setList(d.experiments); return d.experiments; }), [chatId]);

  useEffect(() => { refreshList().catch(() => setMessage({ text: 'could not load the experiments', tone: 'error' })); }, [refreshList]);

  useEffect(() => {
    if (!selectedId && list && list.length) onSelect(list[0].id);
  }, [list, selectedId, onSelect]);

  useEffect(() => {
    clearTimeout(timer.current);
    if (!selectedId) { setExperiment(null); return undefined; }
    let stale = false;
    const tick = async () => {
      try {
        const data = await loadExperiment(chatId, selectedId);
        if (stale) return;
        setExperiment(data);
        if (isActiveRun(data)) timer.current = setTimeout(tick, POLL_MS);
        else refreshList().catch(() => {});
      } catch (err) {
        if (!stale) { setExperiment(null); setMessage({ text: reasonOf(err, 'could not load that experiment'), tone: 'error' }); }
      }
    };
    setCell(null);
    tick();
    return () => { stale = true; clearTimeout(timer.current); };
  }, [chatId, selectedId, refreshList]);

  const say = (text, tone = 'ok') => setMessage({ text, tone });

  const stop = async () => {
    try { await stopExperiment(chatId, experiment.id); say('stopping after the run it is in'); } catch (err) { say(reasonOf(err, 'could not stop it'), 'error'); }
  };

  const remove = async () => {
    try {
      await deleteExperiment(chatId, experiment.id);
      onSelect(null);
      setExperiment(null);
      const next = await refreshList();
      if (next.length) onSelect(next[0].id);
    } catch (err) { say(reasonOf(err, 'could not delete it'), 'error'); }
  };

  const use = async (variant) => {
    try {
      const data = await applyExperiment(chatId, experiment.id, variant);
      onApplied?.(data.config);
      const keys = Object.keys(data.changed);
      say(keys.length ? `${keys.length} ${keys.length === 1 ? 'setting' : 'settings'} changed on this chat: ${keys.join(', ')}` : 'this chat already has those settings');
    } catch (err) { say(reasonOf(err, 'could not apply that'), 'error'); }
  };

  if (!list) return <div className="modal-empty">{message ? message.text : 'loading…'}</div>;
  if (list.length === 0) return <div className="modal-empty">no experiments yet. set one up in the experiment tab.</div>;

  const summary = experiment?.summary;
  const rows = tableRows(summary);
  const grid = experiment ? passGrid(experiment) : null;

  return (
    <div className="xp-pane">
      <div className="xp-list" role="listbox" aria-label="experiments">
        {list.map((item) => (
          <button key={item.id} type="button" role="option" aria-selected={item.id === selectedId} className={`xp-list-item ${item.id === selectedId ? 'on' : ''}`} onClick={() => onSelect(item.id)}>
            <span>{item.name}</span>
            <small>{item.status === 'running' ? 'running' : item.status}{item.best_score !== null && item.best_score !== undefined ? ` · best ${percent(item.best_score)}` : ''}</small>
          </button>
        ))}
      </div>

      {!experiment && !message && <div className="modal-empty">loading…</div>}

      {experiment && (
        <>
          <div className="xp-head">
            <div>
              <div className="xp-title">{experiment.spec.name}</div>
              <div className={`xp-status ${experiment.status}`} role="status">{statusText(experiment)}</div>
            </div>
            <div className="settings-actions">
              {isActiveRun(experiment) && <button type="button" className="settings-button" onClick={stop}>stop</button>}
              {!isActiveRun(experiment) && <button type="button" className="settings-button" onClick={remove}>delete</button>}
            </div>
          </div>

          {isActiveRun(experiment) && (
            <div className="xp-progress">
              <div className="info-meter"><div className="info-meter-fill" style={{ width: `${progressPercent(experiment.progress)}%` }} /></div>
              {experiment.progress.current && <div className="setting-quiet">{experiment.progress.current}</div>}
            </div>
          )}

          <div className="setting-quiet">
            {experiment.spent.runs} runs · {money(experiment.spent.cost)}{experiment.spent.unpriced_runs ? ` (${experiment.spent.unpriced_runs} runs had no price)` : ''} · {seconds(experiment.spent.seconds)} of model time
            {experiment.spec.budget.max_cost ? ` · limit ${money(experiment.spec.budget.max_cost)}` : ''}
          </div>

          {rows.length > 0 && rows[0].runs > 0 && (
            <>
              <table className="index-table xp-table xp-results">
                <thead>
                  <tr><th>settings</th><th>success</th><th>cost / question</th><th>time</th><th>tools</th><th>score</th><th>against the baseline</th><th /></tr>
                </thead>
                <tbody>
                  {rows.map((row) => {
                    const verdict = row.vs_baseline ? verdictLabel(row.vs_baseline.verdict) : null;
                    return (
                      <tr key={row.name} className={row.recommended ? 'recommended' : ''}>
                        <td title={describeOverrides(row.overrides)}>
                          {row.name}{row.baseline ? ' (as it is)' : ''}
                          {row.efficient && row.runs > 0 && <span className="xp-flag" title="no other settings are better on success, cost and time at once"> ◆</span>}
                        </td>
                        <td>{row.runs ? `${percent(row.success_rate)} · ${row.passed}/${row.runs}` : '—'}</td>
                        <td title={row.priced ? '' : 'some runs had no price'}>{money(row.cost_mean)}</td>
                        <td>{seconds(row.latency_mean)}</td>
                        <td title={`${tokens(row.tokens_in)} tokens in, ${tokens(row.tokens_out)} out; ${percent(row.tool_error_rate)} of tool calls failed`}>{row.tool_calls === undefined ? '—' : row.tool_calls.toFixed(1)}</td>
                        <td>{points(row.objective)}</td>
                        <td className={verdict ? `xp-verdict ${verdict.tone}` : ''}>
                          {verdict ? `${verdict.text}${row.vs_baseline.delta !== null && row.vs_baseline.delta !== undefined ? ` (${row.vs_baseline.delta >= 0 ? '+' : ''}${row.vs_baseline.delta.toFixed(3)})` : ''}` : ''}
                        </td>
                        <td>{!row.baseline && !isActiveRun(experiment) && row.runs > 0 && <button type="button" className="settings-button" onClick={() => use(row.name)} aria-label={`use ${row.name}`}>use</button>}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              <div className="setting-quiet">
                score = success − {summary.objective.lambda} × cost − {summary.objective.mu} × seconds. ◆ marks settings nothing else beats on success, cost and time together.
                {experiment.adopted && experiment.adopted.length > 0 && ` Tuning kept: ${experiment.adopted.map((a) => a.variant).join(', then ')}.`}
                {experiment.adopted && experiment.adopted.length === 0 && ' Tuning found nothing that was a clear win, so the chat is already the best of what was tried.'}
              </div>

              {!isActiveRun(experiment) && (
                <div className="xp-recommend">
                  {summary.recommended === rows[0].name
                    ? <span>Nothing tried beat the chat as it is by more than the noise.</span>
                    : <span>Recommended: <strong>{summary.recommended}</strong></span>}
                  {summary.recommended !== rows[0].name && <button type="button" className="settings-button primary" onClick={() => use(null)}>use these settings on this chat</button>}
                </div>
              )}
            </>
          )}

          {grid && grid.cases.length > 0 && rows.length > 0 && (
            <>
              <div className="setting-section-title">each question</div>
              <div className="xp-grid-wrap">
                <table className="xp-pass-grid">
                  <thead><tr><th>question</th>{grid.variants.map((v) => <th key={v} title={v}>{v.length > 22 ? `${v.slice(0, 21)}…` : v}</th>)}</tr></thead>
                  <tbody>
                    {grid.cases.map((c) => (
                      <tr key={c.id}>
                        <td title={c.question}>{c.question.length > 52 ? `${c.question.slice(0, 51)}…` : c.question}</td>
                        {grid.variants.map((v) => {
                          const item = grid.cells[c.id]?.[v];
                          return (
                            <td key={v}>
                              {item ? (
                                <button type="button" className={`xp-dot ${cellTone(item)}`} aria-label={`${c.question}: ${v}, ${item.passed} of ${item.total} passed`}
                                  onClick={() => setCell({ question: c.question, variant: v, runs: item.runs })}>{item.passed}/{item.total}</button>
                              ) : <span className="xp-dot none">–</span>}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}

          {cell && (
            <section className="xp-cell" aria-label="a run">
              <div className="xp-cell-head"><strong>{cell.variant}</strong><span>{cell.question}</span><button type="button" className="settings-button" onClick={() => setCell(null)}>close</button></div>
              {cell.runs.map((run, i) => (
                <div key={i} className="xp-run">
                  <div className="setting-quiet">
                    run {i + 1} · {run.grade.passed ? 'passed' : 'failed'} · {seconds(run.latency_s)} · {money(run.cost)} · {run.tool_calls} tool {run.tool_calls === 1 ? 'call' : 'calls'}
                    {run.tools.length ? ` (${run.tools.join(', ')})` : ''}
                  </div>
                  <ul className="xp-checks">
                    {run.grade.checks.map((c) => <li key={c.name} className={c.ok ? 'ok' : 'no'}>{c.ok ? '✓' : '✗'} {c.name}{c.detail ? ` — ${c.detail}` : ''}</li>)}
                  </ul>
                  <pre className="xp-answer">{run.error ? `error: ${run.error}` : run.answer || '(no answer)'}</pre>
                </div>
              ))}
            </section>
          )}
        </>
      )}
      {message && <div className={`settings-message ${message.tone}`} role="status">{message.text}</div>}
    </div>
  );
}

export default ResultsTab;
