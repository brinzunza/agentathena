import React, { useEffect, useState } from 'react';
import axios from 'axios';
import { API_BASE } from '../App';
import { CloseIcon } from './Icons';
import { loadSchema } from '../settingsApi';
import { changedSummary } from '../settings';
import {
  branchFacts, contextCells, contextSummary, documentTotals, exchangeCount, formatCreated, modelLine, permissionLabel, toolsOn,
} from '../chatInfo';

const SHOWN_DOCUMENTS = 8;

// A short, read-at-a-glance picture of the open chat, beside the conversation: what documents are in its
// database, how full the model's memory is, how the agent is set up, and where the chat sits among the others.
function ChatInfoPanel({
  chat, chats, messages, documentsKey, contextUsage, config, model,
  onOpenLibrary, onOpenContext, onOpenAgent, onSwitchChat, onClose,
}) {
  const chatId = chat.id;
  const [documents, setDocuments] = useState(null);       // null while loading, false if it failed
  const [showAllDocuments, setShowAllDocuments] = useState(false);

  // The list is fetched again whenever the chat's document count changes (an upload finished, one was deleted)
  useEffect(() => {
    let stale = false;
    setDocuments(null);
    axios.get(`${API_BASE}/chats/${chatId}/documents`)
      .then((response) => { if (!stale) setDocuments(response.data); })
      .catch(() => { if (!stale) setDocuments(false); });
    return () => { stale = true; };
  }, [chatId, documentsKey]);

  useEffect(() => { setShowAllDocuments(false); }, [chatId]);

  // The settings that aren't at their defaults, so a chat that has been tuned says so
  const [schema, setSchema] = useState(null);
  useEffect(() => { loadSchema().then(setSchema).catch(() => {}); }, []);
  const tuned = schema && config ? changedSummary(schema, config) : [];

  const totals = documentTotals(documents || []);
  const context = contextSummary(contextUsage);
  const { cells, hidden } = contextCells(contextUsage);
  const { parent, branches } = branchFacts(chat, chats);
  const tools = toolsOn(config);
  const listed = documents && !showAllDocuments ? documents.slice(0, SHOWN_DOCUMENTS) : documents || [];

  return (
    <aside className="info-panel" aria-label="about this chat">
      <div className="info-head">
        <div className="info-eyebrow">about this chat</div>
        <button type="button" className="info-close" onClick={onClose} aria-label="hide this panel" title="hide this panel">
          <CloseIcon />
        </button>
      </div>

      <div className="info-title">{chat.name}</div>
      <div className="info-facts">
        {chat.created_at && formatCreated(chat.created_at) && <span>started {formatCreated(chat.created_at)}</span>}
        <span>{exchangeCount(messages)} {exchangeCount(messages) === 1 ? 'question' : 'questions'}</span>
      </div>

      <section className="info-section">
        <div className="info-label">documents in the database</div>
        {documents === null && <div className="info-quiet">loading…</div>}
        {documents === false && <div className="info-quiet info-error">couldn't load the documents</div>}
        {documents && documents.length === 0 && <div className="info-quiet">nothing indexed yet</div>}
        {documents && documents.length > 0 && (
          <>
            <div className="info-big">
              {totals.count}<span> {totals.count === 1 ? 'document' : 'documents'} · {totals.chunks} chunks</span>
            </div>
            <ul className="info-docs">
              {listed.map((doc) => (
                <li key={doc.name} title={doc.name}>
                  <span className="info-doc-name">{doc.name}</span>
                  <span className="info-doc-chunks">{doc.chunk_count}</span>
                </li>
              ))}
            </ul>
            {documents.length > SHOWN_DOCUMENTS && (
              <button type="button" className="info-link" onClick={() => setShowAllDocuments((all) => !all)}>
                {showAllDocuments ? 'show fewer' : `show all ${documents.length}`}
              </button>
            )}
          </>
        )}
        <button type="button" className="info-link" onClick={onOpenLibrary}>manage documents</button>
      </section>

      <section className="info-section">
        <div className="info-label">what the model remembers</div>
        {!context && <div className="info-quiet">loading…</div>}
        {context && (
          <>
            <div className="info-meter" role="img" aria-label={`${context.percent}% of the context window is used`}>
              <div className={`info-meter-fill ${context.full ? 'full' : ''}`} style={{ width: `${context.percent}%` }} />
            </div>
            <div className="info-meter-row">
              <span>{context.tokens}</span>
              <span>{context.percent}%</span>
            </div>
            {cells.length > 0 && (
              <>
                <div className="info-cells" aria-hidden="true">
                  {hidden > 0 && <span className="info-cells-more">+{hidden}</span>}
                  {cells.map((state, i) => <i key={i} className={`info-cell ${state}`} />)}
                </div>
                <div className="info-legend">
                  <span className="info-legend-sent">sent each time</span>
                  <span className="info-legend-left">left out</span>
                </div>
              </>
            )}
            <div className="info-quiet">{context.note}</div>
          </>
        )}
        <button type="button" className="info-link" onClick={onOpenContext}>open context</button>
      </section>

      <section className="info-section">
        <div className="info-label">the agent</div>
        {!config && <div className="info-quiet">loading…</div>}
        {config && (
          <dl className="info-list">
            <div><dt>model</dt><dd>{modelLine(config, model) || '—'}</dd></div>
            {config.llm_temperature > 0 && <div><dt>temperature</dt><dd>{config.llm_temperature}</dd></div>}
            {documents && documents.length > 0 && (
              <div><dt>search</dt><dd>{config.retrieval_mode} · top {config.retrieval_top_k}{config.retrieval_rerank !== 'none' ? ' · rerank' : ''}</dd></div>
            )}
            <div><dt>mode</dt><dd>{config.agent_enabled ? 'agent' : 'classic: search, then answer'}</dd></div>
            {config.agent_enabled && <div><dt>code</dt><dd>{permissionLabel(config.permission_mode)}</dd></div>}
            {config.agent_enabled && <div><dt>tools</dt><dd>{tools.join(' · ')}</dd></div>}
            {config.agent_enabled && <div><dt>step limit</dt><dd>{config.max_agent_steps}</dd></div>}
          </dl>
        )}
        {tuned.length > 0 && (
          <details className="info-tuned">
            <summary>{tuned.length} {tuned.length === 1 ? 'setting differs' : 'settings differ'} from the defaults</summary>
            <ul>{tuned.map((t) => <li key={t.key} title={t.key}><span>{t.label}</span><span>{t.value}</span></li>)}</ul>
          </details>
        )}
        <button type="button" className="info-link" onClick={onOpenAgent}>settings</button>
      </section>

      {(parent || branches.length > 0) && (
        <section className="info-section">
          <div className="info-label">branches</div>
          {parent && (
            <div className="info-branch">
              <span className="info-quiet">branched from</span>
              <button type="button" className="info-link" onClick={() => onSwitchChat(parent.id)}>{parent.name}</button>
            </div>
          )}
          {branches.length > 0 && (
            <div className="info-branch">
              <span className="info-quiet">{branches.length === 1 ? 'branch' : `${branches.length} branches`}</span>
              {branches.slice(0, 5).map((b) => (
                <button key={b.id} type="button" className="info-link" onClick={() => onSwitchChat(b.id)}>{b.name}</button>
              ))}
              {branches.length > 5 && <span className="info-quiet">+{branches.length - 5} more</span>}
            </div>
          )}
        </section>
      )}
    </aside>
  );
}

export default ChatInfoPanel;
