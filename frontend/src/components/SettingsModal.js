import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import axios from 'axios';
import { API_BASE, reasonOf } from '../api';
import { CloseIcon } from './Icons';
import { loadSchema } from '../settingsApi';
import Field from './settings/Field';
import IndexPanel from './settings/IndexPanel';
import PromptView from './settings/PromptView';
import SearchPlayground from './settings/SearchPlayground';
import {
  advancedCount, errorsByField, exportPayload, fieldsByGroup, isActive, isModified, modifiedCounts, parseImport, valueOf,
  visibleFields,
} from '../settings';

// Every setting a chat has, drawn from the backend's schema. Cheap settings save as they are changed. Settings that
// need the documents indexed again wait for "apply", and while "try without saving" is on so do the retrieval ones,
// so a search can be run with them (and next to the saved ones) before anything is changed.
function SettingsModal({ chatId, onClose, onChanged, defaultProvider, initialTab }) {
  const [schema, setSchema] = useState(null);
  const [saved, setSaved] = useState(null);           // the settings as the server last confirmed them
  const [saving, setSaving] = useState([]);           // changes on their way to it, oldest first
  const [draft, setDraft] = useState({});
  const [errors, setErrors] = useState({});
  const [tab, setTab] = useState(initialTab || 'model');
  const [filter, setFilter] = useState('');
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [trial, setTrial] = useState(false);
  const [models, setModels] = useState([]);
  const [message, setMessage] = useState(null);       // { text, tone }
  const [loadError, setLoadError] = useState(null);
  const [version, setVersion] = useState(0);          // bumped when saved settings change, for panels that read the server
  const [defaultsSaved, setDefaultsSaved] = useState(false);
  const importInput = useRef(null);
  const lastRequest = useRef(Promise.resolve());

  useEffect(() => {
    let stale = false;
    Promise.all([loadSchema(), axios.get(`${API_BASE}/chats/${chatId}/config`), axios.get(`${API_BASE}/settings/defaults`)])
      .then(([loaded, config, defaults]) => {
        if (stale) return;
        setSchema(loaded);
        setSaved(config.data);
        setDefaultsSaved(!!defaults.data.saved);
      })
      .catch(() => { if (!stale) setLoadError('could not load the settings'); });
    axios.get(`${API_BASE}/settings/ollama-models`)
      .then((r) => { if (!stale) setModels((r.data.models || []).map((m) => m.name || m)); })
      .catch(() => {});
    return () => { stale = true; };
  }, [chatId]);

  useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape') onClose(); };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [onClose]);

  // Changes show straight away: they are laid over the confirmed settings until the server has answered
  const values = useMemo(() => saved && Object.assign({}, saved, ...saving), [saved, saving]);
  const shown = useMemo(() => ({ ...(values || {}), ...draft }), [values, draft]);
  const groups = useMemo(() => fieldsByGroup(schema), [schema]);
  const counts = useMemo(() => (schema && values ? modifiedCounts(schema, shown) : {}), [schema, values, shown]);
  const pendingKeys = Object.keys(draft);
  const provider = (shown && shown.llm_provider) || defaultProvider || '';

  const say = (text, tone = 'ok') => setMessage({ text, tone });

  const accept = useCallback((config) => {
    setSaved(config);
    setVersion((v) => v + 1);
    onChanged?.(config);
  }, [onChanged]);

  // One request at a time, in the order they were made: each answer is the whole configuration, so answers
  // arriving out of order would show an old one
  const inOrder = useCallback((request) => {
    const result = lastRequest.current.then(request);
    lastRequest.current = result.catch(() => {});
    return result;
  }, []);

  // Save changes now. Only this change goes back if the server says no; others made meanwhile stay.
  const save = useCallback(async (patch) => {
    setSaving((all) => [...all, patch]);
    setErrors({});
    setMessage(null);
    try {
      const { data } = await inOrder(() => axios.put(`${API_BASE}/chats/${chatId}/config`, patch));
      accept(data);
      return true;
    } catch (err) {
      const byField = errorsByField(err.response?.data?.detail);
      if (Object.keys(byField).length) setErrors(byField);
      else say(reasonOf(err, 'could not save that'), 'error');
      return false;
    } finally {
      setSaving((all) => all.filter((change) => change !== patch));
    }
  }, [chatId, accept, inOrder]);

  const fieldOf = (key) => schema.fields.find((f) => f.key === key);

  const commit = (key, value) => {
    const field = fieldOf(key);
    const waits = field.reindex || (trial && field.group === 'retrieval');
    if (waits) {
      const current = valueOf(field, values);
      setDraft((d) => {
        const next = { ...d, [key]: value };
        if (JSON.stringify(value) === JSON.stringify(current)) delete next[key];
        return next;
      });
      setErrors((e) => { const { [key]: _gone, ...rest } = e; return rest; });
    } else {
      save({ [key]: value });
    }
  };

  const apply = async () => {
    if (await save(draft)) {
      setDraft({});
      say('applied');
    }
  };

  const discard = () => { setDraft({}); setErrors({}); };

  const resetKeys = async (keys) => {
    setDraft((d) => Object.fromEntries(Object.entries(d).filter(([k]) => !keys.includes(k))));
    setErrors({});
    try {
      const { data } = await inOrder(() => axios.post(`${API_BASE}/chats/${chatId}/config/reset`, { keys }));
      accept(data);
    } catch (err) {
      say(reasonOf(err, 'could not reset'), 'error');
    }
  };

  const group = groups.find((g) => g.key === tab);
  const searching = filter.trim() !== '';
  const fields = schema && values ? visibleFields(schema, shown, { tab, filter, showAdvanced }) : [];
  const hiddenAdvanced = schema && !searching && !showAdvanced ? advancedCount(schema, shown, tab) : 0;
  const tabKeys = schema ? schema.fields.filter((f) => f.group === tab).map((f) => f.key) : [];
  const tabModified = schema ? schema.fields.filter((f) => f.group === tab && isModified(f, shown)).length : 0;
  const unsavedReindex = pendingKeys.some((k) => fieldOf(k)?.reindex);
  const trialDraft = Object.fromEntries(pendingKeys.filter((k) => k.startsWith('retrieval_')).map((k) => [k, draft[k]]));

  const saveAsDefaults = async () => {
    try {
      await axios.put(`${API_BASE}/settings/defaults`, values);
      setDefaultsSaved(true);
      say('new chats will start with these settings');
    } catch (err) {
      say(reasonOf(err, 'could not save the defaults'), 'error');
    }
  };

  const clearDefaults = async () => {
    try {
      await axios.delete(`${API_BASE}/settings/defaults`);
      setDefaultsSaved(false);
      say('new chats start with the built-in settings again');
    } catch (err) {
      say(reasonOf(err, 'could not clear the defaults'), 'error');
    }
  };

  const exportSettings = () => {
    const blob = new Blob([JSON.stringify(exportPayload(values), null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'athena-settings.json';
    link.click();
    URL.revokeObjectURL(url);
  };

  const importSettings = async (event) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    const parsed = parseImport(await file.text(), schema);
    if (parsed.error) { say(parsed.error, 'error'); return; }
    if (await save(parsed.settings)) {
      say(parsed.ignored.length ? `imported; ignored ${parsed.ignored.join(', ')}` : 'imported');
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card settings-card" role="dialog" aria-label="settings" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h2>settings</h2>
          <button className="modal-close" onClick={onClose} aria-label="close"><CloseIcon /></button>
        </div>

        {loadError && <div className="modal-empty modal-error">{loadError}</div>}
        {!schema && !loadError && <div className="modal-empty">loading…</div>}

        {schema && values && (
          <>
            <div className="settings-bar">
              <input type="search" className="settings-filter" placeholder="filter settings: temperature, rerank, timeout…"
                aria-label="filter settings" value={filter} onChange={(e) => setFilter(e.target.value)} />
              <span className="settings-bar-count">{counts.all ? `${counts.all} changed` : 'all defaults'}</span>
            </div>

            <div className="settings-tabs" role="tablist" aria-label="settings groups">
              {groups.map((g) => (
                <button key={g.key} type="button" role="tab" aria-selected={!searching && tab === g.key}
                  className={`settings-tab ${!searching && tab === g.key ? 'on' : ''}`} onClick={() => { setTab(g.key); setFilter(''); }}>
                  {g.label}{counts[g.key] ? <span className="settings-tab-count" title={`${counts[g.key]} changed from the defaults`}>{counts[g.key]}</span> : null}
                </button>
              ))}
            </div>

            <div className="modal-body settings-body">
              {!searching && group && <div className="setting-quiet settings-intro">{group.help}</div>}
              {searching && <div className="setting-quiet settings-intro">{fields.length} {fields.length === 1 ? 'setting matches' : 'settings match'} “{filter.trim()}”</div>}

              {!searching && tab === 'retrieval' && (
                <label className="setting-tool settings-trial">
                  <input type="checkbox" checked={trial} onChange={(e) => { setTrial(e.target.checked); if (!e.target.checked) setDraft((d) => Object.fromEntries(Object.entries(d).filter(([k]) => !k.startsWith('retrieval_')))); }} />
                  <span>try changes without saving them (use “try a search” to compare)</span>
                </label>
              )}

              {fields.map((field) => (
                <Field key={field.key} field={field} schema={schema} values={shown} provider={provider} models={models}
                  error={errors[field.key]} pending={field.key in draft} inactive={!isActive(field, shown)}
                  onCommit={commit} onReset={(f) => resetKeys([f.key])} />
              ))}
              {fields.length === 0 && <div className="modal-empty">nothing here matches</div>}

              {hiddenAdvanced > 0 && (
                <button type="button" className="info-link" onClick={() => setShowAdvanced(true)}>show {hiddenAdvanced} advanced {hiddenAdvanced === 1 ? 'setting' : 'settings'}</button>
              )}
              {showAdvanced && !searching && advancedCount(schema, shown, tab) === 0 && schema.fields.some((f) => f.group === tab && f.advanced) && (
                <button type="button" className="info-link" onClick={() => setShowAdvanced(false)}>hide advanced settings</button>
              )}

              {!searching && tab === 'model' && <PromptView chatId={chatId} version={version} />}
              {!searching && tab === 'retrieval' && <SearchPlayground chatId={chatId} draft={trialDraft} hasDraft={Object.keys(trialDraft).length > 0} />}
              {!searching && tab === 'chunking' && <IndexPanel chatId={chatId} version={version} unsaved={unsavedReindex} />}
              {!searching && tab === 'agent' && (
                <div className="setting-quiet"><code>/research &lt;topic&gt;</code> starts a long background investigation of a topic.</div>
              )}
            </div>

            <div className="settings-footer">
              {pendingKeys.length > 0 && (
                <div className="settings-pending" role="status">
                  <span>{pendingKeys.length} {pendingKeys.length === 1 ? 'change is' : 'changes are'} not applied</span>
                  <button type="button" className="settings-button primary" onClick={apply}>apply</button>
                  <button type="button" className="settings-button" onClick={discard}>discard</button>
                </div>
              )}
              {message && <div className={`settings-message ${message.tone}`} role="status">{message.text}</div>}
              <div className="settings-actions">
                <button type="button" className="settings-button" disabled={searching || (tabModified === 0 && !tabKeys.some((k) => k in draft))}
                  onClick={() => resetKeys(tabKeys)}>reset this tab</button>
                <button type="button" className="settings-button" onClick={saveAsDefaults} title="chats that already exist keep their own settings">use for new chats</button>
                {defaultsSaved && <button type="button" className="settings-button" onClick={clearDefaults}>forget new-chat defaults</button>}
                <button type="button" className="settings-button" onClick={exportSettings}>export</button>
                <button type="button" className="settings-button" onClick={() => importInput.current?.click()}>import</button>
                <input ref={importInput} type="file" accept="application/json,.json" hidden onChange={importSettings} aria-label="import settings file" />
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}

export default SettingsModal;
