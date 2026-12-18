import React, { useCallback, useEffect, useRef, useState } from 'react';
import axios from 'axios';
import { API_BASE } from '../../App';
import { indexVerdict, rebuildCost } from '../../settings';

const POLL_MS = 1500;

// How the chat's documents were chunked compared with the chunking settings, and a way to rebuild them.
// The old index stays in use until the new one is complete, so a rebuild that fails changes nothing.
function IndexPanel({ chatId, version, unsaved }) {
  const [report, setReport] = useState(null);
  const [job, setJob] = useState(null);          // the running rebuild: { id, progress, message }
  const [confirming, setConfirming] = useState(false);
  const [error, setError] = useState(null);
  const timer = useRef(null);

  const load = useCallback(async () => {
    try {
      const { data } = await axios.get(`${API_BASE}/chats/${chatId}/index`);
      setReport(data);
    } catch (err) {
      setReport(null);
      setError('could not read the index');
    }
  }, [chatId]);

  useEffect(() => { load(); }, [load, version]);
  useEffect(() => () => clearTimeout(timer.current), []);

  const watch = useCallback((id) => {
    const tick = async () => {
      try {
        const { data } = await axios.get(`${API_BASE}/documents/upload/status/${id}`);
        setJob({ id, progress: data.progress, message: data.message, status: data.status, file: data.current_file });
        if (data.status === 'completed') { setJob(null); load(); return; }
        if (data.status === 'error') { setJob(null); setError(data.message); load(); return; }
      } catch (err) {
        setJob(null);
        setError('lost track of the rebuild; check again in a moment');
        load();
        return;
      }
      timer.current = setTimeout(tick, POLL_MS);
    };
    tick();
  }, [load]);

  const rebuild = async () => {
    setConfirming(false);
    setError(null);
    try {
      const { data } = await axios.post(`${API_BASE}/chats/${chatId}/index/rebuild`);
      setJob({ id: data.upload_id, progress: 0, message: 'starting', status: 'indexing' });
      watch(data.upload_id);
    } catch (err) {
      setError(err.response?.data?.detail || 'could not start the rebuild');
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
