import React, { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import './App.css';
import Sidebar from './components/Sidebar';
import UploadDropzone from './components/UploadDropzone';
import UploadQueue from './components/UploadQueue';
import MessageList from './components/MessageList';
import ChatInput from './components/ChatInput';
import Terminal from './components/Terminal';
import { readTerminalOpen, saveTerminalOpen } from './terminal';
import { readPanelOpen, savePanelOpen } from './chatInfo';
import { applyStepResult, settleStep } from './steps';
import { needsTitle, watchForTitle } from './titles';
import { openModal, closeModal, afterSearchShortcut } from './modals';
import { UPLOADING, INTERRUPTED, CONVERTING, COMPLETED, ERROR, pollFailureOutcome } from './uploadStatus';
import DocumentLibraryModal from './components/DocumentLibraryModal';
import DocumentViewerModal from './components/DocumentViewerModal';
import NewChatModal from './components/NewChatModal';
import ApiKeyModal from './components/ApiKeyModal';
import ContextModal from './components/ContextModal';
import SearchModal from './components/SearchModal';
import SettingsModal from './components/SettingsModal';
import MergeModal from './components/MergeModal';
import ChatInfoPanel from './components/ChatInfoPanel';
import InfoPage from './components/InfoPage';
import SetupPage from './components/SetupPage';
import { UploadCloudIcon } from './components/Icons';
import { BRANCH_USAGE, CONTEXT_USAGE, RESEARCH_USAGE, parseBranchCommand, parseContextCommand, parseResearchCommand } from './commands';
import { canRedoLast, rewindLastExchange } from './chatHistory';
import { UploadInterrupted, isAbort, uploadFiles } from './uploader';
import { createUploadApi, sha256Hex, waitForOnline } from './uploadApi';
import { applyTheme, effectiveTheme, readSavedTheme, saveTheme, systemPrefersDark, toggledTheme } from './theme';

export const API_BASE = process.env.NODE_ENV === 'production' ? '' : 'http://localhost:8000';

const EMPTY_DB_STATUS = { exists: false, file_count: 0 };
const EMPTY_MESSAGES = [];
const EMPTY_UPLOAD_QUEUE = [];
const EMPTY_EXPANDED_SOURCES = {};

// Turns whatever a failed request threw into a message the user can act on,
// plus the backend's error code when it sent one (the UI uses it to offer a
// shortcut to the settings).
function readApiError(error) {
  const lostConnection =
    (error instanceof TypeError && /fetch|network|load failed/i.test(error.message)) ||
    error.message === 'Network Error';
  if (lostConnection) {
    return { message: "couldn't reach the server. make sure the backend is running.", code: 'unreachable' };
  }
  const detail = error.response?.data?.detail;
  if (detail && typeof detail === 'object') return { message: detail.message, code: detail.code };
  return { message: (typeof detail === 'string' && detail) || error.message, code: error.errorCode };
}

// Steps still marked in-progress when a message is saved never finished
// (cancelled, or the page was left); store them as stopped so a reload
// doesn't show them working forever.
function settleSteps(message) {
  return message.steps ? { ...message, steps: message.steps.map(settleStep) } : message;
}

function App() {
  const [chats, setChats] = useState([]);
  const [activeChatId, setActiveChatId] = useState(null);
  const [chatsLoaded, setChatsLoaded] = useState(false);

  // Keyed by chat id, so an in-progress upload or streaming response in one
  // chat keeps updating correctly even if the user switches to another chat
  // before it finishes.
  const [messagesByChat, setMessagesByChat] = useState({});
  const [uploadQueueByChat, setUploadQueueByChat] = useState({});
  const [loadingByChat, setLoadingByChat] = useState({});
  const [dbStatusByChat, setDbStatusByChat] = useState({});
  const [expandedSourcesByChat, setExpandedSourcesByChat] = useState({});

  const [input, setInput] = useState('');
  // Which dialog is open: at most one, see modals.js
  const [modal, setModal] = useState(null);
  const open = (name, payload) => setModal(openModal(name, payload));
  const close = (...names) => setModal((current) => closeModal(current, names));
  const showLibrary = modal?.name === 'library';
  const showNewChatModal = modal?.name === 'newChat';
  const showApiKeyModal = modal?.name === 'apiKey';
  const showContext = modal?.name === 'context';
  const showSearch = modal?.name === 'search';
  const showAgent = modal?.name === 'agent';
  const showMerge = modal?.name === 'merge';
  const viewingSource = modal?.name === 'source' ? modal.payload : null;
  const [searchFocus, setSearchFocus] = useState(null);   // {chatId, index}: a message to scroll to once its chat is showing
  const [showTerminal, setShowTerminal] = useState(readTerminalOpen);
  const [showInfoPanel, setShowInfoPanel] = useState(readPanelOpen);
  const [chatConfig, setChatConfig] = useState(null);
  const [contextUsageByChat, setContextUsageByChat] = useState({});
  const [unfinishedByChat, setUnfinishedByChat] = useState({});
  // The explicit light / dark choice, or null to follow the system
  const [savedTheme, setSavedTheme] = useState(readSavedTheme);
  const [systemDark, setSystemDark] = useState(systemPrefersDark);
  // How many messages a chat had when it loaded; only later ones animate in
  const baselineRef = useRef({});
  const [apiKeyStatus, setApiKeyStatus] = useState(null);
  const [view, setView] = useState('chat'); // 'chat' | 'info' | 'setup'

  const uploadIntervalsRef = useRef({});
  // Uploads in progress, by job id: { chatId, files, controller, uploadIds } - the files stay here so an interrupted upload can resume
  const uploadJobsRef = useRef({});
  const abortControllersRef = useRef({});
  const pollFailuresRef = useRef({});     // failed progress checks in a row, by processing job
  const loadedMessagesRef = useRef(new Set());

  // The latest chat list, for code that runs after an await and would otherwise read a stale one
  const chatsRef = useRef([]);
  chatsRef.current = chats;

  const messages = messagesByChat[activeChatId] || EMPTY_MESSAGES;
  const uploadQueue = uploadQueueByChat[activeChatId] || EMPTY_UPLOAD_QUEUE;
  const loading = loadingByChat[activeChatId] || false;
  const dbStatus = dbStatusByChat[activeChatId] || EMPTY_DB_STATUS;
  const expandedSources = expandedSourcesByChat[activeChatId] || EMPTY_EXPANDED_SOURCES;

  // The active chat's config decides whether chatting needs documents (the
  // agent can answer without them) and what the input says.
  useEffect(() => {
    setChatConfig(null);
    if (!activeChatId) return undefined;
    let stale = false;
    axios.get(`${API_BASE}/chats/${activeChatId}/config`)
      .then(response => { if (!stale) setChatConfig(response.data); })
      .catch(error => console.error('failed to load chat config:', error));
    return () => { stale = true; };
  }, [activeChatId]);

  // How full the chat's context window is, for the sidebar badge
  const refreshContextUsage = async (chatId) => {
    if (!chatId) return;
    try {
      const response = await axios.get(`${API_BASE}/chats/${chatId}/context/usage`);
      setContextUsageByChat(prev => ({ ...prev, [chatId]: response.data }));
    } catch (error) {
      console.error('failed to load context usage:', error);
    }
  };

  useEffect(() => {
    refreshContextUsage(activeChatId);
  }, [activeChatId]); // eslint-disable-line react-hooks/exhaustive-deps

  const updateMessages = (chatId, updater) => {
    setMessagesByChat(prev => ({
      ...prev,
      [chatId]: typeof updater === 'function' ? updater(prev[chatId] || []) : updater
    }));
  };

  // Persists the full message list at "settled" points only (a message
  // finishing, not each streamed chunk) - strips the transient `streaming`
  // flag so a reload never resumes into a stuck in-progress bubble.
  const persistMessages = (chatId, messages) => {
    const toSave = messages.map(({ streaming, ...rest }) => settleSteps(rest));
    axios.put(`${API_BASE}/chats/${chatId}/messages`, { messages: toSave })
      .catch(error => console.error('failed to persist messages:', error));
  };

  // Loads a chat's saved history the first time it becomes active. Once
  // loaded, messagesByChat is the source of truth for the session - later
  // switches back to this chat don't re-fetch and clobber local state.
  const loadMessages = async (chatId) => {
    if (loadedMessagesRef.current.has(chatId)) return;
    loadedMessagesRef.current.add(chatId);
    try {
      const response = await axios.get(`${API_BASE}/chats/${chatId}/messages`);
      const history = response.data.messages || [];
      baselineRef.current[chatId] = history.length;
      setMessagesByChat(prev => ({ ...prev, [chatId]: history }));
    } catch (error) {
      console.error('failed to load messages:', error);
      loadedMessagesRef.current.delete(chatId);
    }
  };

  const updateUploadQueue = (chatId, updater) => {
    setUploadQueueByChat(prev => ({
      ...prev,
      [chatId]: typeof updater === 'function' ? updater(prev[chatId] || []) : updater
    }));
  };

  const setChatLoading = (chatId, value) => {
    setLoadingByChat(prev => ({ ...prev, [chatId]: value }));
  };

  const refreshChats = async () => {
    try {
      const response = await axios.get(`${API_BASE}/chats`);
      setChats(response.data);
      return response.data;
    } catch (error) {
      console.error('failed to load chats:', error);
      return null;
    }
  };

  const refreshApiKeyStatus = async () => {
    try {
      const response = await axios.get(`${API_BASE}/settings/api-key`);
      setApiKeyStatus(response.data);
    } catch (error) {
      console.error('failed to load api key status:', error);
    }
  };

  // Load the chat list on mount, and open the first chat if any exist
  useEffect(() => {
    (async () => {
      const fetched = await refreshChats();
      if (fetched && fetched.length > 0) {
        setActiveChatId(fetched[0].id);
        checkStatuses(fetched[0].id);
        loadMessages(fetched[0].id);
      }
      setChatsLoaded(true);
    })();
    refreshApiKeyStatus();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Cleanup upload polling and in-flight chat requests on unmount
  useEffect(() => {
    return () => {
      // eslint-disable-next-line react-hooks/exhaustive-deps
      Object.values(uploadJobsRef.current).forEach(job => job.controller?.abort());
      Object.values(uploadIntervalsRef.current).forEach(interval => {
        clearInterval(interval);
      });
      Object.values(abortControllersRef.current).forEach(controller => {
        controller.abort();
      });
    };
  }, []);

  const checkStatuses = async (chatId) => {
    try {
      const dbResponse = await axios.get(`${API_BASE}/chats/${chatId}/database/status`);
      setDbStatusByChat(prev => ({ ...prev, [chatId]: dbResponse.data }));
    } catch (error) {
      console.error('failed to check statuses:', error);
    }
  };

  const switchChat = (chatId) => {
    setActiveChatId(chatId);
    close('library', 'context', 'merge', 'source');
    setView('chat');
    checkStatuses(chatId);
    loadMessages(chatId);
  };

  // Opening a search hit: the chat, and the matching message when the hit was one
  const openSearchResult = (result) => {
    close('search');
    if (result.chat_id !== activeChatId || view !== 'chat') switchChat(result.chat_id);
    setSearchFocus(result.index === null ? null : { chatId: result.chat_id, index: result.index });
  };

  useEffect(() => {
    const onKeyDown = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setModal(afterSearchShortcut);
      } else if (e.ctrlKey && e.key === '`') {
        e.preventDefault();
        setShowTerminal((open) => !open);
      }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => document.removeEventListener('keydown', onKeyDown);
  }, []);

  useEffect(() => { saveTerminalOpen(showTerminal); }, [showTerminal]);
  useEffect(() => { savePanelOpen(showInfoPanel); }, [showInfoPanel]);

  const handleCreateChat = async (name, copyFrom) => {
    const response = await axios.post(`${API_BASE}/chats`, { name: name || '', copy_from: copyFrom || null });
    const newChat = response.data;
    setChats(prev => [...prev, newChat]);
    switchChat(newChat.id);
    close('newChat');
  };

  // Drops everything the page remembers about a chat that no longer exists
  const forgetChat = (chatId) => {
    [setMessagesByChat, setUploadQueueByChat, setLoadingByChat, setDbStatusByChat, setExpandedSourcesByChat].forEach(setter => {
      setter(prev => {
        const next = { ...prev };
        delete next[chatId];
        return next;
      });
    });
    loadedMessagesRef.current.delete(chatId);
    delete baselineRef.current[chatId];
  };

  // Shows a note in a chat that isn't part of the conversation with the model
  const addNote = (chatId, role, content) => updateMessages(chatId, prev => {
    const next = [...prev, { role, content }];
    persistMessages(chatId, next);
    return next;
  });

  // Forks a chat. Branching at a message (atIndex) keeps the messages up to it; otherwise all of them.
  const handleBranch = async (chatId, atIndex = null, name = null) => {
    try {
      const { data } = await axios.post(`${API_BASE}/chats/${chatId}/branch`, { name: name || null, at_index: atIndex });
      setChats(prev => [...prev, data]);
      switchChat(data.id);
    } catch (error) {
      addNote(chatId, 'error', readApiError(error).message);
    }
  };

  const handleRename = async (chatId, name) => {
    try {
      const { data } = await axios.patch(`${API_BASE}/chats/${chatId}`, { name });
      setChats(prev => prev.map(c => (c.id === chatId ? { ...c, name: data.name } : c)));
    } catch (error) {
      console.error('failed to rename chat:', error);
    }
  };

  // Merges the open branch into its parent; throws so the merge dialog can show why it failed
  const handleMerge = async (request) => {
    const branchId = activeChatId;
    const { data } = await axios.post(`${API_BASE}/chats/${branchId}/merge`, request);
    const parentId = data.parent_id;

    // The server changed the parent's messages, so the page takes the merged list rather than
    // saving its own copy over it. Only what was added animates in.
    loadedMessagesRef.current.add(parentId);
    baselineRef.current[parentId] = request.mode === 'replace' ? data.messages.length : data.messages.length - data.added;
    setMessagesByChat(prev => ({ ...prev, [parentId]: data.messages }));
    if (data.deleted) forgetChat(branchId);

    close('merge');
    await refreshChats();
    switchChat(parentId);
    refreshContextUsage(parentId);
  };

  const handleDeleteChat = async (chatId) => {
    const remaining = chats.filter(c => c.id !== chatId);
    try {
      await axios.delete(`${API_BASE}/chats/${chatId}`);
    } catch (error) {
      console.error('failed to delete chat:', error);
      return;
    }

    setChats(remaining);
    forgetChat(chatId);
    refreshChats();      // its branches moved up to its own parent

    if (activeChatId === chatId) {
      if (remaining.length > 0) {
        switchChat(remaining[0].id);
      } else {
        setActiveChatId(null);
      }
    }
  };

  const pollUploadStatus = async (chatId, uploadId) => {
    try {
      const response = await axios.get(`${API_BASE}/documents/upload/status/${uploadId}`);
      const status = response.data;

      updateUploadQueue(chatId, prev => prev.map(upload =>
        upload.uploadId === uploadId
          ? {
              ...upload,
              progress: status.progress,
              status: status.status,
              message: status.message,
              currentFile: status.current_file,
              totalFiles: status.total_files,
              processedFiles: status.processed_files
            }
          : upload
      ));

      pollFailuresRef.current[uploadId] = 0;
      if (status.status === COMPLETED) {
        if (uploadIntervalsRef.current[uploadId]) {
          clearInterval(uploadIntervalsRef.current[uploadId]);
          delete uploadIntervalsRef.current[uploadId];
        }
        updateMessages(chatId, prev => {
          const next = [...prev, {
            role: 'system',
            content: `Successfully processed ${status.total_files} document${status.total_files === 1 ? '' : 's'}`
          }];
          persistMessages(chatId, next);
          return next;
        });
        checkStatuses(chatId);
        refreshChats();

        setTimeout(() => {
          updateUploadQueue(chatId, prev => prev.filter(u => u.uploadId !== uploadId));
        }, 3000);
      } else if (status.status === ERROR) {
        if (uploadIntervalsRef.current[uploadId]) {
          clearInterval(uploadIntervalsRef.current[uploadId]);
          delete uploadIntervalsRef.current[uploadId];
        }
        updateMessages(chatId, prev => {
          const next = [...prev, {
            role: 'error',
            content: `upload failed: ${status.message}`
          }];
          persistMessages(chatId, next);
          return next;
        });

        setTimeout(() => {
          updateUploadQueue(chatId, prev => prev.filter(u => u.uploadId !== uploadId));
        }, 5000);
      }
    } catch (error) {
      console.error('failed to poll upload status:', error);
      const failures = (pollFailuresRef.current[uploadId] || 0) + 1;
      pollFailuresRef.current[uploadId] = failures;
      const { giveUp, message } = pollFailureOutcome(error, failures);
      if (!giveUp) return;      // a dropped connection: the next tick asks again

      if (uploadIntervalsRef.current[uploadId]) {
        clearInterval(uploadIntervalsRef.current[uploadId]);
        delete uploadIntervalsRef.current[uploadId];
      }
      delete pollFailuresRef.current[uploadId];
      // Say so: the row used to just vanish, which looked like success
      postUploadError(chatId, message);
      setTimeout(() => {
        updateUploadQueue(chatId, prev => prev.filter(u => u.uploadId !== uploadId));
      }, 3000);
    }
  };

  // Uploads the server is holding part of (a closed tab, a crash), so they can be continued
  const refreshUnfinished = async (chatId) => {
    if (!chatId) return;
    try {
      const list = await createUploadApi(API_BASE, chatId).listUnfinished();
      setUnfinishedByChat(prev => ({ ...prev, [chatId]: list }));
    } catch (error) {
      console.error('failed to list unfinished uploads:', error);
    }
  };

  useEffect(() => {
    refreshUnfinished(activeChatId);
  }, [activeChatId]); // eslint-disable-line react-hooks/exhaustive-deps

  const postUploadError = (chatId, content) => {
    updateMessages(chatId, prev => {
      const next = [...prev, { role: 'error', content }];
      persistMessages(chatId, next);
      return next;
    });
  };

  // Sends a job's files in chunks, then hands them to the server to process.
  // Safe to call again on the same job: whatever the server already holds is
  // not sent twice, which is what "resume" is.
  const runUpload = async (chatId, jobId) => {
    const job = uploadJobsRef.current[jobId];
    if (!job) return;
    const controller = new AbortController();
    job.controller = controller;

    const patch = (changes) => updateUploadQueue(chatId, prev => prev.map(upload =>
      upload.uploadId === jobId ? { ...upload, ...changes } : upload
    ));
    const api = createUploadApi(API_BASE, chatId);
    let lastPercent = 0;
    patch({ status: UPLOADING, message: 'uploading', error: null });

    try {
      const uploadIds = await uploadFiles(job.files, {
        api,
        signal: controller.signal,
        hashChunk: sha256Hex,
        waitForOnline,
        onSession: (id) => job.uploadIds.add(id),
        onRetry: ({ attempt, retries }) => patch({ message: `connection problem. retrying (${attempt}/${retries})...` }),
        onProgress: (p) => {
          lastPercent = p.total ? Math.floor((p.loaded * 100) / p.total) : 0;
          patch({
            status: UPLOADING,
            progress: lastPercent,
            bytesLoaded: p.loaded,
            bytesTotal: p.total,
            fileName: p.fileName,
            fileIndex: p.fileIndex,
            fileCount: p.fileCount,
            message: p.resumedFrom > 0 && p.loaded === p.resumedFrom ? `resuming from ${lastPercent}%` : 'uploading',
          });
        },
      });

      // Every byte is stored. Processing (conversion, indexing) is tracked by the server.
      const { upload_id: batchId } = await api.process(uploadIds);
      delete uploadJobsRef.current[jobId];
      updateUploadQueue(chatId, prev => prev.map(upload =>
        upload.uploadId === jobId
          ? { ...upload, uploadId: batchId, status: CONVERTING, progress: 0, message: 'queued for processing',
              currentFile: null, processedFiles: 0 }
          : upload
      ));
      uploadIntervalsRef.current[batchId] = setInterval(() => pollUploadStatus(chatId, batchId), 500);
      pollUploadStatus(chatId, batchId);
      refreshUnfinished(chatId);
    } catch (error) {
      if (isAbort(error)) return;

      // Trouble that waiting won't fix and that the stored data can't recover from:
      // a connection that never came back, or an upload the server lost track of
      const recoverable = error instanceof UploadInterrupted || [404, 409, undefined].includes(error.status);
      if (recoverable && uploadJobsRef.current[jobId]) {
        patch({
          status: INTERRUPTED,
          message: `upload interrupted at ${lastPercent}%`,
          error: error.message,
        });
        return;
      }

      // The server refused the file (not a PDF, too big...): nothing to resume
      delete uploadJobsRef.current[jobId];
      await Promise.all([...job.uploadIds].map(id => api.abort(id).catch(() => {})));
      updateUploadQueue(chatId, prev => prev.filter(u => u.uploadId !== jobId));
      postUploadError(chatId, `upload failed: ${error.message}`);
      refreshUnfinished(chatId);
    }
  };

  const handleFileUpload = async (files) => {
    const chatId = activeChatId;
    if (!chatId || !files || files.length === 0) return;

    const all = Array.from(files);
    const pdfs = all.filter(file => file.name.toLowerCase().endsWith('.pdf'));
    const skipped = all.filter(file => !pdfs.includes(file)).map(file => file.name);
    if (skipped.length > 0) postUploadError(chatId, `only pdf files can be uploaded: ${skipped.join(', ')}`);

    // The same file dropped twice while it's still going up would be two writers on one upload
    const inFlight = Object.values(uploadJobsRef.current)
      .filter(job => job.chatId === chatId)
      .flatMap(job => job.files);
    const fresh = pdfs.filter(file => !inFlight.some(
      other => other.name === file.name && other.size === file.size && other.lastModified === file.lastModified
    ));
    if (fresh.length === 0) return;

    const jobId = `job-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    uploadJobsRef.current[jobId] = { chatId, files: fresh, controller: null, uploadIds: new Set() };
    updateUploadQueue(chatId, prev => [...prev, {
      uploadId: jobId,
      progress: 0,
      status: UPLOADING,
      message: 'uploading',
      currentFile: null,
      totalFiles: fresh.length,
      processedFiles: 0,
      fileName: fresh[0].name,
      fileIndex: 0,
      fileCount: fresh.length,
      bytesLoaded: 0,
      bytesTotal: fresh.reduce((sum, file) => sum + file.size, 0),
      error: null
    }]);

    await runUpload(chatId, jobId);
  };

  const resumeUpload = (jobId) => {
    const job = uploadJobsRef.current[jobId];
    if (job) runUpload(job.chatId, jobId);
  };

  // Stops an upload and throws away what the server stored of it
  const cancelUpload = async (jobId) => {
    const job = uploadJobsRef.current[jobId];
    if (!job) return;
    job.controller?.abort();
    delete uploadJobsRef.current[jobId];
    updateUploadQueue(job.chatId, prev => prev.filter(u => u.uploadId !== jobId));
    const api = createUploadApi(API_BASE, job.chatId);
    await Promise.all([...job.uploadIds].map(id => api.abort(id).catch(() => {})));
    refreshUnfinished(job.chatId);
  };

  const discardUnfinished = async (uploadId) => {
    const chatId = activeChatId;
    try {
      await createUploadApi(API_BASE, chatId).abort(uploadId);
    } catch (error) {
      console.error('failed to discard the upload:', error);
    }
    refreshUnfinished(chatId);
  };

  // Runs a /context slash command. These never reach the model or the
  // context itself: the command is echoed as a user message, and the
  // outcome comes back as a system message.
  const runContextCommand = async (chatId, command, rawInput) => {
    if (command.type === 'open') {
      open('context');
      setInput('');
      return;
    }

    updateMessages(chatId, prev => [...prev, { role: 'user', content: rawInput.trim() }]);
    setChatLoading(chatId, true);
    setInput('');

    let result;
    let failure = null;
    try {
      if (command.type === 'compact') {
        const { data } = await axios.post(`${API_BASE}/chats/${chatId}/context/compact`, { focus: command.focus || '' });
        result = data.before === 0
          ? 'context is already empty'
          : `context compacted: ${data.before} ${data.before === 1 ? 'entry' : 'entries'} → ${data.after}`;
      } else if (command.type === 'keep') {
        const { data } = await axios.post(`${API_BASE}/chats/${chatId}/context/keep`, { topic: command.topic });
        if (data.before === 0) {
          result = 'context is already empty';
        } else if (data.kept === 0) {
          result = `nothing in the context was about "${command.topic}", so it is now empty`;
        } else {
          result = `context narrowed to "${command.topic}": ${data.before} ${data.before === 1 ? 'entry' : 'entries'} → ${data.after}`;
        }
      } else if (command.type === 'forget') {
        const { data } = await axios.post(`${API_BASE}/chats/${chatId}/context/forget`, { topic: command.topic });
        if (data.before === 0) {
          result = 'context is already empty';
        } else if (data.removed === 0) {
          result = `nothing in the context was about "${command.topic}"`;
        } else {
          result = `removed what the context said about "${command.topic}": ${data.before} ${data.before === 1 ? 'entry' : 'entries'} → ${data.after}`;
        }
      } else if (command.type === 'clear') {
        await axios.delete(`${API_BASE}/chats/${chatId}/context`);
        result = 'context cleared';
      } else {
        result = CONTEXT_USAGE;
      }
    } catch (error) {
      failure = readApiError(error);
    }

    updateMessages(chatId, prev => {
      const next = [...prev, failure
        ? { role: 'error', content: failure.message, code: failure.code }
        : { role: 'system', content: result }];
      persistMessages(chatId, next);
      return next;
    });
    setChatLoading(chatId, false);
    refreshContextUsage(chatId);
  };

  const runResearchCommand = async (chatId, command, rawInput) => {
    updateMessages(chatId, prev => [...prev, { role: 'user', content: rawInput.trim() }]);
    setInput('');

    let added;
    if (!command.topic) {
      added = { role: 'system', content: RESEARCH_USAGE };
    } else {
      try {
        const { data } = await axios.post(`${API_BASE}/chats/${chatId}/research`, { topic: command.topic });
        added = { role: 'research', research_id: data.id, topic: data.topic, content: '' };
      } catch (error) {
        added = { role: 'error', content: readApiError(error).message };
      }
    }
    updateMessages(chatId, prev => {
      const next = [...prev, added];
      persistMessages(chatId, next);
      return next;
    });
  };

  // The user's answer to "athena wants to run this code"
  const handlePermission = async (stepId, requestId, approve, scope = 'once') => {
    const chatId = activeChatId;
    const setState = (state) => updateMessages(chatId, prev => prev.map(message => (
      message.steps ? {
        ...message,
        steps: message.steps.map(step => (
          step.id === stepId && step.permission?.id === requestId
            ? { ...step, permission: { ...step.permission, state } }
            : step
        )),
      } : message
    )));
    setState(approve ? 'approved' : 'denied');
    try {
      await axios.post(`${API_BASE}/chats/${chatId}/agent/permissions/${requestId}`, { approve, scope });
    } catch (error) {
      setState('expired');
    }
  };

  const sendMessage = async (chatId, text) => {
    if (!chatId || !text.trim() || loadingByChat[chatId]) return;

    const command = parseContextCommand(text);
    if (command) {
      await runContextCommand(chatId, command, text);
      return;
    }

    const research = parseResearchCommand(text);
    if (research) {
      await runResearchCommand(chatId, research, text);
      return;
    }

    const branchCommand = parseBranchCommand(text);
    if (branchCommand) {
      setInput('');
      if (branchCommand.type === 'branch') {
        await handleBranch(chatId, null, branchCommand.name);
      } else if (chats.find(c => c.id === chatId)?.parent_id) {
        open('merge');
      } else {
        addNote(chatId, 'system', `this chat isn't a branch, so there is nothing to merge into. ${BRANCH_USAGE}`);
      }
      return;
    }

    const currentInput = text;
    setInput('');

    const userMessage = { role: 'user', content: currentInput };
    updateMessages(chatId, prev => [...prev, userMessage]);
    setChatLoading(chatId, true);

    const assistantMessage = {
      role: 'assistant',
      content: '',
      sources: null,
      response_time: null,
      streaming: true
    };
    updateMessages(chatId, prev => [...prev, assistantMessage]);

    const controller = new AbortController();
    abortControllersRef.current[chatId] = controller;
    // Once the server says it has started, it saves the question and the reply itself, as they happen.
    // Until then (a request that failed outright) the browser saves what it shows.
    let serverSaves = false;
    const saveUnlessServerDid = (list) => { if (!serverSaves) persistMessages(chatId, list); };

    try {
      // The server owns each chat's conversation context (editable via
      // /context), so only the new message is sent.
      const response = await fetch(`${API_BASE}/chats/${chatId}/qa/chat/stream`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ content: currentInput }),
        signal: controller.signal
      });

      if (!response.ok) {
        let detail;
        try { detail = (await response.json()).detail; } catch (_) { /* no readable body */ }
        throw new Error(typeof detail === 'string' && detail ? detail : `the server returned an error (${response.status})`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let accumulatedContent = '';
      let completed = false;
      let buffer = '';

      // Updates the reply bubble that's currently streaming in
      const patchReply = (patch) => updateMessages(chatId, prev => {
        const last = prev[prev.length - 1];
        if (!last || last.role !== 'assistant' || !last.streaming) return prev;
        const next = [...prev];
        next[next.length - 1] = typeof patch === 'function' ? patch(last) : { ...last, ...patch };
        return next;
      });
      const patchStep = (stepId, patch) => patchReply(message => ({
        ...message,
        steps: (message.steps || []).map(step => (step.id === stepId ? { ...step, ...patch } : step)),
      }));

      const handleEvent = (data) => {
        if (data.type === 'started') {
          serverSaves = true;
        } else if (data.type === 'chunk' && data.content) {
          accumulatedContent += data.content;
          patchReply({ content: accumulatedContent });
        } else if (data.type === 'reset') {
          // What streamed so far was the agent thinking aloud before using a
          // tool, not the answer
          accumulatedContent = '';
          patchReply({ content: '' });
        } else if (data.type === 'step') {
          patchReply(message => ({
            ...message,
            steps: [...(message.steps || []), {
              id: data.id, tool: data.tool, args: data.args, thought: data.thought, status: 'running'
            }],
          }));
        } else if (data.type === 'step_result') {
          patchReply(message => ({
            ...message,
            steps: (message.steps || []).map(step => (step.id === data.id ? applyStepResult(step, data) : step)),
          }));
        } else if (data.type === 'files') {
          patchReply({ files: data.files });      // every event carries the whole list so far
        } else if (data.type === 'permission_request') {
          patchStep(data.step, { permission: { id: data.id, code: data.code, kind: data.kind || 'code', state: 'pending', can_remember: data.can_remember !== false } });
        } else if (data.type === 'permission_decided') {
          // The answer as the server recorded it (this page sets its own state when you click; this covers any other way)
          patchReply(message => ({
            ...message,
            steps: (message.steps || []).map(step => (
              step.id === data.step && step.permission?.id === data.id
                ? { ...step, permission: { ...step.permission, state: data.state } }
                : step
            )),
          }));
        } else if (data.type === 'trace') {
          patchReply({ trace: data.trace });      // how the reply was made, shown under it (components/TurnTrace.js)
        } else if (data.type === 'notice') {
          patchReply(message => ({
            ...message,
            notice: !message.notice ? data.message : message.notice.includes(data.message) ? message.notice : `${message.notice} ${data.message}`,
          }));
        } else if (data.type === 'sources' && data.content) {
          patchReply({ sources: data.content });
        } else if (data.type === 'complete') {
          completed = true;
          updateMessages(chatId, prev => {
            const newMessages = [...prev];
            const lastMessage = newMessages[newMessages.length - 1];
            if (lastMessage.role === 'assistant' && lastMessage.streaming) {
              newMessages[newMessages.length - 1] = {
                ...lastMessage,
                streaming: false,
                response_time: data.response_time,
                content: accumulatedContent,
              };
            }
            saveUnlessServerDid(newMessages);
            return newMessages;
          });
        } else if (data.type === 'error') {
          throw Object.assign(new Error(data.message), { errorCode: data.code });
        }
      };

      while (!completed) {
        const { done, value } = await reader.read();
        if (done) break;

        // A network chunk can end mid-line; hold the unfinished tail until
        // the rest of it arrives.
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop();

        for (const line of lines) {
          if (!line.startsWith('data: ') || line.trim().length <= 6) continue;
          let data;
          try {
            data = JSON.parse(line.slice(6));
          } catch (parseError) {
            console.warn('Failed to parse SSE data:', line, parseError);
            continue;
          }
          // Not inside the try: the error event throws, and has to reach the
          // outer handler or the reply bubble is left blinking forever.
          handleEvent(data);
          if (completed) break;
        }
      }
      if (!completed) {
        throw new Error('the response ended before it finished. please try again.');
      }
    } catch (error) {
      if (error.name === 'AbortError') {
        // Cancelled by the user - keep whatever content already streamed in,
        // just stop treating it as in-progress.
        updateMessages(chatId, prev => {
          const newMessages = [...prev];
          const lastMessage = newMessages[newMessages.length - 1];
          if (lastMessage?.role === 'assistant' && lastMessage.streaming) {
            newMessages[newMessages.length - 1] = settleSteps({ ...lastMessage, streaming: false });
          }
          saveUnlessServerDid(newMessages);
          return newMessages;
        });
      } else {
        const { message: failure, code } = readApiError(error);
        updateMessages(chatId, prev => {
          // Drop the empty bubble the reply was streaming into
          const newMessages = prev.slice(0, -1);
          const next = [...newMessages, { role: 'error', content: failure, code }];
          saveUnlessServerDid(next);
          return next;
        });
      }
    }

    delete abortControllersRef.current[chatId];
    setChatLoading(chatId, false);
    refreshContextUsage(chatId);
    // A chat started without a name is named by the server once this reply is done
    if (needsTitle(chatsRef.current, chatId)) watchForTitle(chatId, refreshChats);
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    return sendMessage(activeChatId, input);
  };

  // Rewinds to before the last question, then either asks it again
  // ("regenerate") or puts it back in the box to change ("edit"). The model's
  // memory of that exchange is dropped too, so the old answer isn't counted
  // alongside the new one.
  const redoLastExchange = async (mode) => {
    const chatId = activeChatId;
    if (!chatId || loadingByChat[chatId]) return;
    const rewound = rewindLastExchange(messagesByChat[chatId] || []);
    if (!rewound) return;

    updateMessages(chatId, rewound.kept);
    persistMessages(chatId, rewound.kept);
    try {
      await axios.post(`${API_BASE}/chats/${chatId}/context/undo`, { question: rewound.text });
    } catch (error) {
      console.error('failed to undo the remembered exchange:', error);
    }

    if (mode === 'edit') {
      setInput(rewound.text);
      setTimeout(() => document.querySelector('.chat-input')?.focus(), 0);
      return;
    }
    await sendMessage(chatId, rewound.text);
  };

  const handleCancelResponse = () => {
    if (!activeChatId) return;
    abortControllersRef.current[activeChatId]?.abort();
  };

  const clearChat = () => {
    if (!activeChatId) return;
    updateMessages(activeChatId, []);
    persistMessages(activeChatId, []);
    baselineRef.current[activeChatId] = 0;
    // The model's context is what it remembers of this conversation, so
    // clearing the conversation clears that too.
    axios.delete(`${API_BASE}/chats/${activeChatId}/context`)
      .catch(error => console.error('failed to clear context:', error));
  };

  const resetDatabase = async () => {
    const chatId = activeChatId;
    if (!chatId) return;

    (uploadQueueByChat[chatId] || []).forEach(upload => {
      if (uploadIntervalsRef.current[upload.uploadId]) {
        clearInterval(uploadIntervalsRef.current[upload.uploadId]);
        delete uploadIntervalsRef.current[upload.uploadId];
      }
    });
    updateUploadQueue(chatId, []);

    setChatLoading(chatId, true);
    try {
      await axios.post(`${API_BASE}/chats/${chatId}/database/reset`, {}, {
        timeout: 10000
      });
      const resetMessage = [{ role: 'system', content: 'Database reset successfully' }];
      updateMessages(chatId, resetMessage);
      persistMessages(chatId, resetMessage);
      checkStatuses(chatId);
      refreshChats();
    } catch (error) {
      const errorMsg = error.code === 'ECONNABORTED'
        ? 'reset timed out - please try again'
        : `reset failed: ${readApiError(error).message}`;
      updateMessages(chatId, prev => {
        const next = [...prev, { role: 'error', content: errorMsg }];
        persistMessages(chatId, next);
        return next;
      });
    }
    setChatLoading(chatId, false);
  };

  const toggleSources = (index) => {
    if (!activeChatId) return;
    setExpandedSourcesByChat(prev => ({
      ...prev,
      [activeChatId]: { ...(prev[activeChatId] || {}), [index]: !(prev[activeChatId] || {})[index] }
    }));
  };

  // Unfinished uploads the user can continue, minus the ones this page is already handling
  const handledIds = new Set(
    Object.values(uploadJobsRef.current).filter(job => job.chatId === activeChatId).flatMap(job => [...job.uploadIds])
  );
  const unfinished = (unfinishedByChat[activeChatId] || []).filter(item => !handledIds.has(item.upload_id));

  const agentEnabled = !!chatConfig?.agent_enabled;

  // Follow the system's light / dark setting until the user picks one
  useEffect(() => {
    const query = window.matchMedia?.('(prefers-color-scheme: dark)');
    if (!query) return undefined;
    const onChange = (e) => setSystemDark(e.matches);
    query.addEventListener?.('change', onChange);
    return () => query.removeEventListener?.('change', onChange);
  }, []);

  const toggleTheme = () => {
    const next = toggledTheme(savedTheme, systemDark);
    setSavedTheme(next);
    saveTheme(next);
    applyTheme(next);
  };
  const activeChat = chats.find(c => c.id === activeChatId);
  const parentChat = activeChat?.parent_id ? chats.find(c => c.id === activeChat.parent_id) : null;
  const canChat = !!activeChatId && (dbStatus.exists || agentEnabled);

  const renderChatView = () => (
    <>
      <div className="subtitle">
        {agentEnabled
          ? 'ask anything · athena searches your documents and the web, calculates and runs code'
          : 'ask questions grounded in your uploaded pdfs'}
      </div>

      {!chatsLoaded ? null : !activeChatId ? (
        <div className="empty-state">
          <div className="empty-state-icon">
            <UploadCloudIcon size={22} />
          </div>
          <h2>create your <em className="serif">first</em> chat</h2>
          <p>each chat has its own set of documents. start one empty, or copy an existing chat's documents.</p>
          <button className="nav-item primary-action" onClick={() => open('newChat')}>
            new chat
          </button>
        </div>
      ) : !canChat && messages.length === 0 ? (
        <div className="empty-state">
          <div className="empty-state-icon">
            <UploadCloudIcon size={22} />
          </div>
          <h2>upload <em className="serif">documents</em> to begin</h2>
          <p>add one or more pdfs and athena will index them for grounded, cited answers.</p>
          <UploadDropzone onFiles={handleFileUpload} disabled={loading} />
          <UploadQueue
            uploadQueue={uploadQueue}
            unfinished={unfinished}
            onResume={resumeUpload}
            onCancel={cancelUpload}
            onPickFiles={handleFileUpload}
            onDiscardUnfinished={discardUnfinished}
          />
        </div>
      ) : (
        <>
          <UploadDropzone onFiles={handleFileUpload} disabled={loading} compact={canChat} />
          <UploadQueue
            uploadQueue={uploadQueue}
            unfinished={unfinished}
            onResume={resumeUpload}
            onCancel={cancelUpload}
            onPickFiles={handleFileUpload}
            onDiscardUnfinished={discardUnfinished}
          />
          <MessageList
            chatId={activeChatId}
            onDecidePermission={handlePermission}
            messages={messages}
            expandedSources={expandedSources}
            onToggleSources={toggleSources}
            onViewSource={(source) => open('source', source)}
            onOpenSettings={() => open('apiKey')}
            animateFrom={baselineRef.current[activeChatId] ?? Infinity}
            focus={searchFocus?.chatId === activeChatId ? searchFocus : null}
            onFocusDone={() => setSearchFocus(null)}
            canRedo={!loading && canRedoLast(messages)}
            onRegenerate={() => redoLastExchange('regenerate')}
            onEdit={() => redoLastExchange('edit')}
            onBranch={loading ? undefined : (index) => handleBranch(activeChatId, index)}
          />
          {showTerminal && <Terminal messages={messages} onClose={() => setShowTerminal(false)} />}
          <ChatInput
            input={input}
            setInput={setInput}
            onSubmit={handleSubmit}
            onCancel={handleCancelResponse}
            canChat={canChat}
            loading={loading}
            agentEnabled={agentEnabled}
          />
          {loading && !messages[messages.length - 1]?.streaming && (
            <div className="loading">
              <span className="typing-dots" aria-hidden="true"><i /><i /><i /></span>
              working
            </div>
          )}
        </>
      )}
    </>
  );

  return (
    <div className="app">
      <div className="container">
        <Sidebar
          chats={chats}
          activeChatId={activeChatId}
          onSwitchChat={switchChat}
          onNewChat={() => open('newChat')}
          onDeleteChat={handleDeleteChat}
          onBranch={() => handleBranch(activeChatId)}
          onOpenMerge={() => open('merge')}
          onRename={handleRename}
          onClearChat={clearChat}
          onResetDatabase={resetDatabase}
          onOpenLibrary={() => open('library')}
          onOpenContext={() => open('context')}
          onOpenSearch={() => open('search')}
          contextUsage={contextUsageByChat[activeChatId]}
          onOpenAgent={() => open('agent')}
          terminalOpen={showTerminal}
          onToggleTerminal={() => setShowTerminal((open) => !open)}
          infoPanelOpen={showInfoPanel}
          onToggleInfoPanel={() => setShowInfoPanel((open) => !open)}
          onOpenApiKey={() => open('apiKey')}
          apiKeyStatus={apiKeyStatus}
          view={view}
          onOpenInfo={() => setView('info')}
          onOpenSetup={() => setView('setup')}
          theme={effectiveTheme(savedTheme, systemDark)}
          onToggleTheme={toggleTheme}
          loading={loading}
          dbStatus={dbStatus}
          chatsLoaded={chatsLoaded}
        />

        {showNewChatModal && (
          <NewChatModal
            chats={chats}
            onCreate={handleCreateChat}
            onClose={() => close('newChat')}
          />
        )}

        {showApiKeyModal && (
          <ApiKeyModal
            onChanged={refreshApiKeyStatus}
            onClose={() => close('apiKey')}
          />
        )}

        {showLibrary && activeChatId && (
          <DocumentLibraryModal
            chatId={activeChatId}
            onClose={() => close('library')}
            onDocumentDeleted={() => { checkStatuses(activeChatId); refreshChats(); }}
          />
        )}

        {showAgent && activeChatId && (
          <SettingsModal
            chatId={activeChatId}
            defaultProvider={apiKeyStatus?.provider_id}
            onChanged={setChatConfig}
            onClose={() => close('agent')}
          />
        )}

        {showMerge && activeChat?.parent_id && parentChat && (
          <MergeModal
            branch={activeChat}
            parent={parentChat}
            messages={messages}
            parentBusy={!!loadingByChat[parentChat.id]}
            onMerge={handleMerge}
            onClose={() => close('merge')}
          />
        )}

        {showSearch && (
          <SearchModal onClose={() => close('search')} onOpen={openSearchResult} />
        )}

        {showContext && activeChatId && (
          <ContextModal
            chatId={activeChatId}
            onChanged={() => refreshContextUsage(activeChatId)}
            onClose={() => close('context')}
          />
        )}

        {viewingSource && (
          <DocumentViewerModal
            chatId={activeChatId}
            name={viewingSource.name}
            startIndex={viewingSource.start_index}
            length={viewingSource.length}
            parentStart={viewingSource.parent_start}
            parentEnd={viewingSource.parent_end}
            onClose={() => close('source')}
          />
        )}

        <div className="main">
          {/* Remounting on a change of chat or page replays the view's entrance */}
          <div className={`main-view ${view === 'chat' ? 'main-view-chat' : 'main-view-page'}`} key={`${view}:${activeChatId}`}>
            {view === 'info' ? (
              <InfoPage />
            ) : view === 'setup' ? (
              <SetupPage
                apiKeyStatus={apiKeyStatus}
                onOpenApiKey={() => open('apiKey')}
                onNewChat={() => open('newChat')}
              />
            ) : (
              renderChatView()
            )}
          </div>

          {showInfoPanel && view === 'chat' && activeChat && (
            <ChatInfoPanel
              chat={activeChat}
              chats={chats}
              messages={messages}
              documentsKey={`${dbStatus.exists}:${dbStatus.file_count}`}
              contextUsage={contextUsageByChat[activeChatId]}
              config={chatConfig}
              model={apiKeyStatus ? `${apiKeyStatus.provider} · ${apiKeyStatus.model}` : ''}
              onOpenLibrary={() => open('library')}
              onOpenContext={() => open('context')}
              onOpenAgent={() => open('agent')}
              onSwitchChat={switchChat}
              onClose={() => setShowInfoPanel(false)}
            />
          )}
        </div>
      </div>
    </div>
  );
}

export default App;
