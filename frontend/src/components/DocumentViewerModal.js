import React, { useEffect, useRef, useState } from 'react';
import axios from 'axios';
import { API_BASE } from '../App';
import { CloseIcon } from './Icons';
import { highlightParts } from '../sourceHighlight';

function DocumentViewerModal({ chatId, name, startIndex, length, parentStart, parentEnd, onClose }) {
  const [content, setContent] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const highlightRef = useRef(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    axios.get(`${API_BASE}/chats/${chatId}/documents/${encodeURIComponent(name)}/content`)
      .then((response) => {
        if (!cancelled) setContent(response.data.content);
      })
      .catch(() => {
        if (!cancelled) setError('failed to load document content');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => { cancelled = true; };
  }, [chatId, name]);

  useEffect(() => {
    // 'auto' (instant) rather than 'smooth' - smooth scrolling is an
    // animation, and animations are throttled or skipped entirely by the
    // browser in backgrounded/hidden tabs, which would silently no-op this.
    // useEffect already runs after layout is committed, so no rAF needed.
    highlightRef.current?.scrollIntoView({ block: 'center', behavior: 'auto' });
  }, [content]);

  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') onClose();
    };
    document.addEventListener('keydown', handleKeyDown);
    return () => document.removeEventListener('keydown', handleKeyDown);
  }, [onClose]);

  // The chunk that matched, and (when the model read more around it) the whole section it came from
  const parts = content != null ? highlightParts(content, startIndex, length, parentStart, parentEnd) : null;

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card viewer-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h2>{name}</h2>
          <button className="modal-close" onClick={onClose} aria-label="close">
            <CloseIcon />
          </button>
        </div>

        {!loading && !error && parts && parts.hasSection && (
          <div className="viewer-legend">
            <span className="viewer-legend-section">section the answer was read from</span>
            <span className="viewer-legend-chunk">passage that matched</span>
          </div>
        )}

        <div className="viewer-body">
          {loading && <div className="modal-empty">loading...</div>}
          {!loading && error && <div className="modal-empty modal-error">{error}</div>}
          {!loading && !error && content != null && (
            <pre className="viewer-content">
              {parts ? (
                <>
                  {parts.before}
                  {parts.hasSection ? (
                    <span className="viewer-section">
                      {parts.lead}
                      <mark ref={highlightRef}>{parts.chunk}</mark>
                      {parts.trail}
                    </span>
                  ) : (
                    <mark ref={highlightRef}>{parts.chunk}</mark>
                  )}
                  {parts.after}
                </>
              ) : content}
            </pre>
          )}
        </div>
      </div>
    </div>
  );
}

export default DocumentViewerModal;
