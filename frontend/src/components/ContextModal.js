import React, { useEffect, useState } from 'react';
import axios from 'axios';
import { API_BASE, reasonOf } from '../api';
import { loadSchema } from '../settingsApi';
import { CloseIcon, TrashIcon } from './Icons';

const formatTokens = (n) => (n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n));

function clip(text, limit) {
  return text.length <= limit ? text : `${text.slice(0, limit).trimEnd()}…`;
}

function ContextModal({ chatId, onClose, onChanged, onConfigChanged }) {
  const [entries, setEntries] = useState([]);
  const [config, setConfig] = useState(null);
  const [maxDraft, setMaxDraft] = useState('');
  const [tokensDraft, setTokensDraft] = useState('');
  const [limits, setLimits] = useState({});            // { max_context_tokens: { min, max }, … }, from the settings schema
  const [usage, setUsage] = useState(null);
  const [folding, setFolding] = useState(false);
  const [loading, setLoading] = useState(true);
  const [loadFailed, setLoadFailed] = useState(false);
  const [error, setError] = useState(null);
  const [confirmingClear, setConfirmingClear] = useState(false);

  useEffect(() => {
    loadSchema()
      .then((schema) => setLimits(Object.fromEntries(schema.fields.map((field) => [field.key, field]))))
      .catch(() => {});       // the server checks the values too
  }, []);

  useEffect(() => {
    (async () => {
      setLoading(true);
      setLoadFailed(false);
      setError(null);
      try {
        const response = await axios.get(`${API_BASE}/chats/${chatId}/context`);
        setEntries(response.data.entries);
        setConfig(response.data.config);
        setMaxDraft(String(response.data.config.max_context_entries));
        setTokensDraft(String(response.data.config.max_context_tokens));
        setUsage(response.data.usage);
      } catch (err) {
        setLoadFailed(true);
      }
      setLoading(false);
    })();
  }, [chatId]);

  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') onClose();
    };
    document.addEventListener('keydown', handleKeyDown);
    return () => document.removeEventListener('keydown', handleKeyDown);
  }, [onClose]);

  // The window changes with the settings and with every edit, so the meter is refetched
  const refreshUsage = async () => {
    try {
      const response = await axios.get(`${API_BASE}/chats/${chatId}/context/usage`);
      setUsage(response.data);
      onChanged?.();
    } catch (err) { /* the meter just stays as it was */ }
  };

  const updateConfig = async (patch) => {
    const previous = config;
    setConfig({ ...config, ...patch });
    setError(null);
    try {
      // Only what changed is sent: the rest may have been changed elsewhere since this was opened
      const { data } = await axios.put(`${API_BASE}/chats/${chatId}/config`, patch);
      setConfig(data);
      onConfigChanged?.(data);
      refreshUsage();
    } catch (err) {
      setConfig(previous);
      setMaxDraft(String(previous.max_context_entries));
      setTokensDraft(String(previous.max_context_tokens));
      setError(reasonOf(err, 'failed to save settings'));
    }
  };

  // Saves a number once its box is left; one that isn't allowed goes back to what it was
  const commitNumber = (key, draft, setDraft) => {
    const value = parseInt(draft, 10);
    const { min = 1, max = Infinity } = limits[key] || {};
    if (Number.isNaN(value) || value < min || value > max) {
      setDraft(String(config[key]));
      return;
    }
    if (value !== config[key]) updateConfig({ [key]: value });
  };
  const commitTokensDraft = () => commitNumber('max_context_tokens', tokensDraft, setTokensDraft);
  const commitMaxDraft = () => commitNumber('max_context_entries', maxDraft, setMaxDraft);

  const foldOlder = async () => {
    setFolding(true);
    setError(null);
    try {
      const response = await axios.post(`${API_BASE}/chats/${chatId}/context/fold`);
      setEntries(response.data.entries);
      setUsage(response.data.usage);
      onChanged?.();
    } catch (err) {
      setError(reasonOf(err, 'failed to summarize the older exchanges'));
    }
    setFolding(false);
  };

  const handleDelete = async (id) => {
    setError(null);
    try {
      await axios.delete(`${API_BASE}/chats/${chatId}/context/${id}`);
      setEntries((prev) => prev.filter((entry) => entry.id !== id));
      refreshUsage();
    } catch (err) {
      setError('failed to remove that entry');
    }
  };

  const handleClear = async () => {
    setError(null);
    try {
      await axios.delete(`${API_BASE}/chats/${chatId}/context`);
      setEntries([]);
      refreshUsage();
    } catch (err) {
      setError('failed to clear context');
    }
    setConfirmingClear(false);
  };

  // What isn't in the window the server computed isn't sent to the model (the summary always is)
  const sentIds = new Set(usage?.sent_ids || []);
  const outsideWindow = new Set(
    usage ? entries.filter((entry) => entry.kind === 'turn' && !sentIds.has(entry.id)).map((entry) => entry.id) : []
  );

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h2>context</h2>
          <button className="modal-close" onClick={onClose} aria-label="close">
            <CloseIcon />
          </button>
        </div>

        <div className="modal-body">
          {loading && <div className="modal-empty">loading...</div>}

          {!loading && config && (
            <div className="context-config">
              <label className="radio-row">
                <input
                  type="checkbox"
                  checked={config.context_enabled}
                  onChange={(e) => updateConfig({ context_enabled: e.target.checked })}
                />
                include context in answers
              </label>
              <label className="context-config-row">
                token budget per message
                <input
                  type="number"
                  className="context-number context-number-wide"
                  min={limits.max_context_tokens?.min}
                  max={limits.max_context_tokens?.max}
                  step={500}
                  value={tokensDraft}
                  disabled={!config.context_enabled}
                  onChange={(e) => setTokensDraft(e.target.value)}
                  onBlur={commitTokensDraft}
                  onKeyDown={(e) => { if (e.key === 'Enter') e.target.blur(); }}
                />
              </label>
              <label className="context-config-row">
                most recent exchanges sent
                <input
                  type="number"
                  className="context-number"
                  min={limits.max_context_entries?.min}
                  max={limits.max_context_entries?.max}
                  value={maxDraft}
                  disabled={!config.context_enabled}
                  onChange={(e) => setMaxDraft(e.target.value)}
                  onBlur={commitMaxDraft}
                  onKeyDown={(e) => { if (e.key === 'Enter') e.target.blur(); }}
                />
              </label>
              <label className="radio-row">
                <input
                  type="checkbox"
                  checked={config.auto_compact}
                  disabled={!config.context_enabled}
                  onChange={(e) => updateConfig({ auto_compact: e.target.checked })}
                />
                fold older exchanges into the summary automatically
              </label>
            </div>
          )}

          {!loading && usage && usage.enabled && usage.total_exchanges > 0 && (
            <div className="context-usage">
              <div className="context-usage-line">
                <span>
                  sending {usage.sent_exchanges} of {usage.total_exchanges} {usage.total_exchanges === 1 ? 'exchange' : 'exchanges'}
                  {' · '}~{formatTokens(usage.used_tokens)} of {formatTokens(usage.budget_tokens)} tokens
                </span>
                <span>{usage.percent}%</span>
              </div>
              <div className="context-meter" role="progressbar" aria-valuenow={usage.percent} aria-valuemin={0} aria-valuemax={100}>
                <div
                  className={`context-meter-fill ${usage.left_out > 0 || usage.percent >= 90 ? 'full' : ''}`}
                  style={{ width: `${Math.min(100, usage.percent)}%` }}
                />
              </div>
              {usage.left_out > 0 && (
                <div className="context-usage-warning">
                  {usage.left_out} older {usage.left_out === 1 ? 'exchange is' : 'exchanges are'} no longer sent to the model.
                  <button type="button" className="error-action" onClick={foldOlder} disabled={folding}>
                    {folding ? 'summarizing...' : 'keep them as a summary'}
                  </button>
                </div>
              )}
            </div>
          )}

          {error && <div className="modal-empty modal-error">{error}</div>}

          {loadFailed && <div className="modal-empty modal-error">failed to load context</div>}

          {!loading && !loadFailed && entries.length === 0 && (
            <div className="modal-empty">no context yet. it builds up as you chat.</div>
          )}

          {!loading && entries.map((entry) => (
            <div key={entry.id} className="document-row context-row">
              <div className="document-row-info">
                <div className="context-kind">
                  {entry.kind === 'summary' ? 'summary' : 'exchange'}
                  {outsideWindow.has(entry.id) && ' · outside window'}
                </div>
                {entry.kind === 'summary' ? (
                  <div className="context-answer context-summary">{entry.text}</div>
                ) : (
                  <>
                    <div className="document-row-name">{entry.question}</div>
                    <div className="context-answer" title={entry.answer}>{clip(entry.answer, 220)}</div>
                  </>
                )}
              </div>
              <button
                className="document-row-delete"
                onClick={() => handleDelete(entry.id)}
                aria-label="remove from context"
              >
                <TrashIcon />
              </button>
            </div>
          ))}

          {!loading && entries.length > 0 && (
            confirmingClear ? (
              <div className="document-row-confirm context-clear">
                <span>remove all context?</span>
                <button className="confirm-yes" onClick={handleClear}>yes</button>
                <button className="confirm-cancel" onClick={() => setConfirmingClear(false)}>cancel</button>
              </div>
            ) : (
              <button className="api-key-remove context-clear" onClick={() => setConfirmingClear(true)}>
                clear all
              </button>
            )
          )}

          <div className="context-hint">
            in the chat: <code>/compact</code> · <code>/forget &lt;topic&gt;</code> · <code>/context keep only info on …</code> · <code>/context clear</code>
          </div>
        </div>
      </div>
    </div>
  );
}

export default ContextModal;
