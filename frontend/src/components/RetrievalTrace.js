import React, { useState } from 'react';
import { candidateRows, retrievalHeadline, searchModelCalls, timingRows } from '../traceView';

// One search, laid out: what was asked, what was found and in what order, what was dropped and why, and what the
// model reads as a result. Used by the playground and by the trace under a reply.
function RetrievalTrace({ result, trace: traceOnly }) {
  const trace = traceOnly || result.trace;
  const [showText, setShowText] = useState(false);
  const rows = candidateRows(trace);
  const timings = timingRows(trace);
  const modelCalls = searchModelCalls(trace);

  return (
    <div className="rtrace">
      <div className="rtrace-head">{retrievalHeadline(trace)}</div>
      {trace.queries && trace.queries.length > 0 && (
        <div className="rtrace-queries">{trace.queries.map((q, i) => <div key={i}>searched for: <q>{q}</q></div>)}</div>
      )}
      {trace.hypothetical && <div className="rtrace-queries">imagined answer: <q>{trace.hypothetical}</q></div>}
      {modelCalls.map((c) => (c.error
        ? <div key={c.key} className="setting-warn">{c.error}</div>
        : <div key={c.key} className="setting-quiet">{c.text}</div>))}
      {trace.notes && trace.notes.map((note, i) => <div key={i} className="setting-warn">{note}</div>)}
      <table className="rtrace-table search">
        <thead><tr><th>#</th><th>where</th><th>vector</th><th>keyword</th><th>fused</th><th /></tr></thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.key} className={row.kept ? 'kept' : 'dropped'}>
              <td>{row.kept ? row.rank : '–'}</td>
              <td title={row.preview}><div className="rtrace-where">{row.where}</div>{row.preview && <div className="rtrace-preview">{row.preview}</div>}</td>
              <td>{row.vector}</td><td>{row.keyword}</td><td>{row.fused}</td>
              <td className="rtrace-why">{row.kept ? '' : row.why}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {trace.not_listed > 0 && <div className="setting-quiet">and {trace.not_listed} more that were dropped</div>}
      {timings && <div className="setting-quiet">{timings}</div>}
      {result && result.context !== undefined && (
        <>
          <div className="rtrace-reads">
            the model reads {result.chars.toLocaleString()} characters from {result.pieces.length} {result.pieces.length === 1 ? 'place' : 'places'}
            <button type="button" className="info-link" onClick={() => setShowText((v) => !v)}>{showText ? 'hide the text' : 'show the text'}</button>
          </div>
          {showText && <pre className="rtrace-context">{result.context || '(nothing)'}</pre>}
        </>
      )}
    </div>
  );
}

export default RetrievalTrace;
