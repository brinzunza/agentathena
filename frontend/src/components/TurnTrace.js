import React, { useState } from 'react';
import RetrievalTrace from './RetrievalTrace';
import { changedRows, modelCallRows, sentParams, toolRows, turnSummary } from '../traceView';

// What a reply cost and how it was made: the model and the sampling that was sent, each model call, each tool
// call, each search with what it kept and dropped, and which settings were not at their defaults.
function TurnTrace({ trace }) {
  const [open, setOpen] = useState(false);
  if (!trace) return null;
  const params = sentParams(trace);
  const calls = modelCallRows(trace);
  const tools = toolRows(trace);
  const changed = changedRows(trace);

  return (
    <div className="turn-trace">
      <button type="button" className="turn-trace-toggle" aria-expanded={open} onClick={() => setOpen((v) => !v)}>
        <span>{open ? 'hide trace' : 'trace'}</span>
        <span className="turn-trace-line">{turnSummary(trace)}</span>
      </button>
      {open && (
        <div className="turn-trace-body">
          <dl className="info-list">
            <div><dt>model</dt><dd>{trace.model.provider}{trace.model.model ? ` · ${trace.model.model}` : ''}</dd></div>
            {params.length > 0 && <div><dt>sent</dt><dd>{params.join(' · ')}</dd></div>}
            {changed.length > 0 && <div><dt>changed</dt><dd>{changed.map((c) => `${c.key} = ${c.value}`).join(' · ')}</dd></div>}
          </dl>

          {calls.length > 0 && (
            <table className="rtrace-table">
              <thead><tr><th>model call</th><th>time</th><th>tokens</th><th>ended</th><th /></tr></thead>
              <tbody>{calls.map((c) => (
                <tr key={c.key}><td>{c.n}</td><td>{c.time}</td><td>{c.tokens}</td><td>{c.stop}</td><td>{c.tools}{c.provider ? ` · ${c.provider}` : ''}</td></tr>
              ))}</tbody>
            </table>
          )}

          {tools.length > 0 && (
            <table className="rtrace-table">
              <thead><tr><th>step</th><th>tool</th><th>time</th><th>result</th><th>status</th></tr></thead>
              <tbody>{tools.map((t) => (
                <tr key={t.key}><td>{t.step}</td><td><code>{t.tool}</code></td><td>{t.time}</td><td>{t.size}</td><td>{t.status}</td></tr>
              ))}</tbody>
            </table>
          )}

          {(trace.retrievals || []).map((retrieval, i) => (
            <div key={i} className="turn-trace-search">
              <div className="setting-section-title">search {i + 1}: {retrieval.query}</div>
              <RetrievalTrace trace={retrieval} />
            </div>
          ))}

          {(trace.events || []).length > 0 && (
            <ul className="turn-trace-events">{trace.events.map((e, i) => <li key={i}>{e}</li>)}</ul>
          )}
        </div>
      )}
    </div>
  );
}

export default TurnTrace;
