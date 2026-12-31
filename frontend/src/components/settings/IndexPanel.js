import React, { useCallback, useEffect, useRef, useState } from 'react';
import axios from 'axios';
import { API_BASE, reasonOf } from '../../api';
import { pollFailureOutcome } from '../../uploadStatus';
import { indexVerdict, rebuildCost } from '../../settings';

const POLL_MS = 1500;

// How the chat's documents were chunked compared with the chunking settings, and a way to rebuild them.
// The old index stays in use until the new one is complete, so a rebuild that fails changes nothing.
function IndexPanel({ chatId, version, unsaved }) {
  const [report, setReport] = useState(null);
  const [job, setJob] = useState(null);          // the running rebuild: { progress, message, file }
  const [confirming, setConfirming] = useState(false);
  const [error, setError] = useState(null);
  const following = useRef(null);       // the job being watched: { id, timer }

  const load = useCallback(async () => {
    try {
      const { data } = await axios.get(`${API_BASE}/chats/${chatId}/index`);
      setReport(data);
      return data;
    } catch (err) {
      setReport(null);
      setError('could not read the index');
      return null;
    }
  }, [chatId]);

  const watch = useCallback((id) => {
    if (following.current?.id === id) return;
    clearTimeout(following.current?.timer);
    const current = { id, timer: null };
    following.current = current;
    let failures = 0;
    const finish = (message = null) => {
      following.current = null;
      setJob(null);
      setError(message);
      load();
    };
    const tick = async () => {
      try {
        const { data } = await axios.get(`${API_BASE}/documents/upload/status/${id}`);
        if (following.current !== current) return;
        failures = 0;
        if (['completed', 'cancelled', 'paused'].includes(data.status)) { finish(); return; }
        if (data.status === 'error') { finish(data.message); return; }
        setJob({ progress: data.progress, message: data.message, file: data.current_file });
      } catch (err) {
        if (following.current !== current) return;
        failures += 1;
        if (pollFailureOutcome(err, failures).giveUp) { finish('lost track of the rebuild; check again in a moment'); return; }
      }
      current.timer = setTimeout(tick, POLL_MS);
    };
    tick();
  }, [load]);

  // Work on the documents may already be going on (the settings were closed during a rebuild, or an upload is
  // being indexed): pick it up, so the panel is right once it ends
  useEffect(() => {
    let stale = false;
    load().then((data) => { if (!stale && data?.job) watch(data.job); });
    return () => { stale = true; };
  }, [load, watch, version]);
  useEffect(() => () => {
    clearTimeout(following.current?.timer);
    following.current = null;
  }, []);

  const rebuild = async () => {
    setConfirming(false);
    setError(null);
    try {
      const { data } = await axios.post(`${API_BASE}/chats/${chatId}/index/rebuild`);
      setJob({ progress: 0, message: 'starting' });
      watch(data.upload_id);
    } catch (err) {
      setError(reasonOf(err, 'could not start the rebuild'));
    }
  };

  const verdict = indexVerdict(report);
  const cost = rebuildCost(report);

  return (
    <section className="index-panel" aria-label="the index">
      <div className="setting-section-title">the index</div>
      {!report && !error && <div className="setting-quiet">loading…</div>}
      {verdict && <div className={`index-verdict ${verdict.state}`}>{verdict.text}</div>}
      {unsaved && <div className="setting-quiet">apply the chunking settings above first, then rebuild.</div>}

      {report && report.built.length > 0 && (
        <table className="index-table">
          <thead><tr><th>document</th><th>size</th><th>overlap</th><th>splitter</th><th>summary</th></tr></thead>
          <tbody>
            {report.built.map((doc) => {
              const stale = report.stale.find((s) => s.name === doc.name);
              const differs = (key) => (stale && stale.differs.includes(key) ? 'differs' : '');
              return (
                <tr key={doc.name} className={stale ? 'stale' : ''} title={doc.recorded ? '' : 'indexed before settings were recorded: assumed to be the original chunking'}>
                  <td>{doc.name}</td>
                  <td className={differs('chunk_size')}>{doc.chunk_size}</td>
                  <td className={differs('chunk_overlap')}>{doc.chunk_overlap}</td>
                  <td className={differs('chunk_splitter')}>{doc.chunk_splitter}</td>
                  <td className={differs('chunk_summary_line')}>{doc.chunk_summary_line ? 'yes' : 'no'}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
      {report && report.built.length > 0 && <div className="setting-quiet">{report.chunks} chunks in the index</div>}

      {job && (
        <div className="index-progress" role="status">
          <div className="info-meter"><div className="info-meter-fill" style={{ width: `${job.progress}%` }} /></div>
          <div className="info-meter-row"><span>{job.message}{job.file ? ` · ${job.file}` : ''}</span><span>{job.progress}%</span></div>
        </div>
      )}
      {error && <div className="setting-error" role="alert">{error}</div>}

      {report && report.built.length > 0 && !job && !confirming && (
        <button type="button" className="settings-button" disabled={!!report.rebuilding || unsaved} onClick={() => setConfirming(true)}>
          rebuild the index
        </button>
      )}
      {confirming && (
        <div className="index-confirm">
          <div>This chunks and embeds every document again: {cost}. The current index keeps working until the new one is finished. Citations from earlier replies may point to different passages afterwards.</div>
          <div className="settings-actions">
            <button type="button" className="settings-button primary" onClick={rebuild}>rebuild</button>
            <button type="button" className="settings-button" onClick={() => setConfirming(false)}>cancel</button>
          </div>
        </div>
      )}
    </section>
  );
}

export default IndexPanel;
