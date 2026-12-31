import React, { useEffect, useState } from 'react';
import axios from 'axios';
import { API_BASE, reasonOf } from '../api';
import { CloseIcon, SearchIcon, TrashIcon } from './Icons';

function formatDate(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  return d.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' });
}

function DocumentLibraryModal({ chatId, onClose, onDocumentDeleted }) {
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState(null);
  const [deleteError, setDeleteError] = useState(null);
  const [query, setQuery] = useState('');
  const [confirmingName, setConfirmingName] = useState(null);
  const [deletingName, setDeletingName] = useState(null);

  useEffect(() => {
    fetchDocuments();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [chatId]);

  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') onClose();
    };
    document.addEventListener('keydown', handleKeyDown);
    return () => document.removeEventListener('keydown', handleKeyDown);
  }, [onClose]);

  const fetchDocuments = async () => {
    setLoading(true);
    setLoadError(null);
    try {
      const response = await axios.get(`${API_BASE}/chats/${chatId}/documents`);
      setDocuments(response.data);
    } catch (err) {
      setLoadError(reasonOf(err, 'failed to load documents'));
    }
    setLoading(false);
  };

  const handleDelete = async (name) => {
    setDeletingName(name);
    setDeleteError(null);
    try {
      await axios.delete(`${API_BASE}/chats/${chatId}/documents/${encodeURIComponent(name)}`);
      setDocuments((prev) => prev.filter((doc) => doc.name !== name));
      onDocumentDeleted();
    } catch (err) {
      setDeleteError(`"${name}" wasn't deleted: ${reasonOf(err, 'the server did not answer')}`);
    }
    setConfirmingName(null);
    setDeletingName(null);
  };

  const filtered = documents.filter((doc) =>
    doc.name.toLowerCase().includes(query.toLowerCase())
  );

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h2>documents</h2>
          <button className="modal-close" onClick={onClose} aria-label="close">
            <CloseIcon />
          </button>
        </div>

        <div className="modal-search">
          <SearchIcon />
          <input
            type="text"
            placeholder="search documents..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            autoFocus
          />
        </div>

        <div className="modal-body">
          {loading && <div className="modal-empty">loading...</div>}

          {!loading && loadError && <div className="modal-empty modal-error">{loadError}</div>}
          {deleteError && <div className="modal-empty modal-error" role="alert">{deleteError}</div>}

          {!loading && !loadError && documents.length === 0 && (
            <div className="modal-empty">no documents indexed yet.</div>
          )}

          {!loading && !loadError && documents.length > 0 && filtered.length === 0 && (
            <div className="modal-empty">no documents match "{query}".</div>
          )}

          {!loading && !loadError && filtered.map((doc) => (
            <div key={doc.name} className="document-row">
              <div className="document-row-info">
                <div className="document-row-name">{doc.name}</div>
                <div className="document-row-meta">
                  {doc.chunk_count} chunk{doc.chunk_count === 1 ? '' : 's'}
                  {doc.uploaded_at && ` · ${formatDate(doc.uploaded_at)}`}
                </div>
              </div>

              {confirmingName === doc.name ? (
                <div className="document-row-confirm">
                  <span>delete?</span>
                  <button
                    className="confirm-yes"
                    onClick={() => handleDelete(doc.name)}
                    disabled={deletingName === doc.name}
                  >
                    {deletingName === doc.name ? 'deleting...' : 'yes'}
                  </button>
                  <button className="confirm-cancel" onClick={() => setConfirmingName(null)}>
                    cancel
                  </button>
                </div>
              ) : (
                <button
                  className="document-row-delete"
                  onClick={() => setConfirmingName(doc.name)}
                  aria-label={`delete ${doc.name}`}
                >
                  <TrashIcon />
                </button>
              )}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export default DocumentLibraryModal;
