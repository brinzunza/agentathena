import React, { useState } from 'react';
import axios from 'axios';
import { API_BASE } from '../../App';
import RetrievalTrace from '../RetrievalTrace';

// Try a search with the settings as they are (or with a change that isn't saved) and see what the model would read,
// without asking a question or touching the conversation.
function SearchPlayground({ chatId, draft, hasDraft }) {
  const [query, setQuery] = useState('');
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [compare, setCompare] = useState(false);

  const run = async (event) => {
    event.preventDefault();
    if (!query.trim() || busy) return;
    setBusy(true);
    setError(null);
    try {
      const { data } = await axios.post(`${API_BASE}/chats/${chatId}/retrieval/preview`, {
        query, settings: hasDraft ? draft : {}, compare: compare && hasDraft,
      });
      setResult(data);
    } catch (err) {
      const detail = err.response?.data?.detail;
      setError(Array.isArray(detail) ? detail.map((d) => d.message).join(', ') : detail || 'the search failed');
      setResult(null);
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="playground" aria-label="try a search">
      <div className="setting-section-title">try a search</div>
      <form className="playground-form" onSubmit={run}>
        <input type="text" className="setting-text" value={query} placeholder="a question or an exact identifier"
          onChange={(e) => setQuery(e.target.value)} aria-label="search query" />
        <button type="submit" className="settings-button primary" disabled={busy || !query.trim()}>{busy ? 'searching…' : 'search'}</button>
      </form>
      {hasDraft && (
        <label className="setting-tool">
          <input type="checkbox" checked={compare} onChange={(e) => setCompare(e.target.checked)} />
          <span>also run with the saved settings, side by side</span>
        </label>
      )}
      {error && <div className="setting-error" role="alert">{error}</div>}
      {result && (
        <div className={`playground-results ${result.saved ? 'two' : ''}`}>
          {result.saved && <div className="playground-column"><div className="setting-quiet">saved settings</div><RetrievalTrace result={result.saved} /></div>}
          <div className="playground-column">
            {result.saved && <div className="setting-quiet">these settings ({result.changed.length} changed)</div>}
            <RetrievalTrace result={result.draft} />
          </div>
        </div>
      )}
    </section>
  );
}

export default SearchPlayground;
