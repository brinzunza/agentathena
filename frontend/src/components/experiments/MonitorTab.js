import React, { useEffect, useState } from 'react';
import { loadStats } from '../../runtimeApi';
import { money, percent, seconds, tokens } from '../../runtimeView';

// How the agent has been doing in ordinary use, read from the traces saved with its replies. It asks no model anything.
function MonitorTab({ chatId }) {
  const [stats, setStats] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    let stale = false;
    loadStats(chatId).then((data) => { if (!stale) setStats(data); }).catch(() => { if (!stale) setError('could not read the traces'); });
    return () => { stale = true; };
  }, [chatId]);

  if (error) return <div className="modal-empty modal-error">{error}</div>;
  if (!stats) return <div className="modal-empty">loading…</div>;
  if (!stats.replies) {
    return <div className="modal-empty">no replies with a trace yet. ask a question and what it cost, how long it took and which tools it used will show here.</div>;
  }

  return (
    <div className="xp-pane">
      <div className="setting-quiet">{stats.replies} {stats.replies === 1 ? 'reply' : 'replies'} with a trace. {stats.note}.</div>

      <div className="setting-section-title">models</div>
      <table className="index-table xp-table">
        <thead><tr><th>model</th><th>replies</th><th>time</th><th>slowest 5%</th><th>tokens in / out</th><th>cost</th><th>per reply</th></tr></thead>
        <tbody>
          {stats.models.map((m) => (
            <tr key={m.label}>
              <td>{m.label}</td><td>{m.replies}</td><td>{seconds(m.ms_mean / 1000)}</td><td>{seconds(m.ms_p95 / 1000)}</td>
              <td>{tokens(m.tokens_in)} / {tokens(m.tokens_out)}</td>
              <td title={m.cost === null ? 'no price for this model' : ''}>{money(m.cost)}</td><td>{money(m.cost_per_reply)}</td>
            </tr>
          ))}
        </tbody>
      </table>

      {stats.tools.length > 0 && (
        <>
          <div className="setting-section-title">tools</div>
          <table className="index-table xp-table">
            <thead><tr><th>tool</th><th>calls</th><th>failed</th><th>time</th></tr></thead>
            <tbody>
              {stats.tools.map((t) => (
                <tr key={t.tool} className={t.error_rate >= 0.25 ? 'stale' : ''}>
                  <td>{t.tool}</td><td>{t.calls}</td><td>{t.errors ? `${t.errors} (${percent(t.error_rate)})` : '0'}</td>
                  <td>{t.ms_mean === null ? '—' : `${Math.round(t.ms_mean)} ms`}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}

      {stats.searches.count > 0 && (
        <div className="setting-quiet">
          {stats.searches.count} {stats.searches.count === 1 ? 'search' : 'searches'}, {Math.round(stats.searches.ms_mean || 0)} ms on average,
          {' '}{Math.round(stats.searches.candidates_mean || 0)} candidates each.
          {stats.replies_with_events > 0 && ` ${stats.replies_with_events} ${stats.replies_with_events === 1 ? 'reply needed' : 'replies needed'} a retry, a fallback or a continuation.`}
        </div>
      )}
    </div>
  );
}

export default MonitorTab;
