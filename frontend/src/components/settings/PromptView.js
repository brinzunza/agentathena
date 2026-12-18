import React, { useState } from 'react';
import axios from 'axios';
import { API_BASE } from '../../App';

// The exact system prompt and tool list the next reply starts from, under the settings as saved.
function PromptView({ chatId, version }) {
  const [prompt, setPrompt] = useState(null);
  const [error, setError] = useState(null);
  const [shownVersion, setShownVersion] = useState(null);

  const load = async () => {
    setError(null);
    try {
      const { data } = await axios.get(`${API_BASE}/chats/${chatId}/prompt`);
      setPrompt(data);
      setShownVersion(version);
    } catch (err) {
      setError('could not build the prompt');
    }
  };

  return (
    <section className="prompt-view" aria-label="the prompt">
      <div className="setting-section-title">the prompt</div>
      <div className="setting-quiet">what the model is told before it reads a question. A question can narrow the tools further.</div>
      <button type="button" className="settings-button" onClick={load}>{prompt ? 'refresh' : 'show the prompt'}</button>
      {error && <div className="setting-error" role="alert">{error}</div>}
      {prompt && (
        <>
          {shownVersion !== version && <div className="setting-warn">settings changed since this was built</div>}
          <div className="setting-quiet">{prompt.chars.toLocaleString()} characters · {prompt.tools.length} tools</div>
          <pre className="rtrace-context">{prompt.system_prompt}</pre>
          <details>
            <summary className="setting-quiet">tool descriptions</summary>
            {prompt.tools.map((tool) => (
              <div key={tool.name} className="prompt-tool"><code>{tool.name}</code><pre className="rtrace-context">{tool.description}</pre></div>
            ))}
          </details>
        </>
      )}
    </section>
  );
}

export default PromptView;
