import React, { useState, useEffect, useRef } from 'react';
import axios from 'axios';
import './App.css';
import Sidebar from './components/Sidebar';
import UploadDropzone from './components/UploadDropzone';
import UploadQueue from './components/UploadQueue';
import MessageList from './components/MessageList';
import ChatInput from './components/ChatInput';
import Terminal from './components/Terminal';
import DocumentLibraryModal from './components/DocumentLibraryModal';
import DocumentViewerModal from './components/DocumentViewerModal';
import NewChatModal from './components/NewChatModal';
import ApiKeyModal from './components/ApiKeyModal';
import ContextModal from './components/ContextModal';
import SearchModal from './components/SearchModal';
import SettingsModal from './components/SettingsModal';
import ExperimentsModal from './components/ExperimentsModal';
import MergeModal from './components/MergeModal';
import ChatInfoPanel from './components/ChatInfoPanel';
import InfoPage from './components/InfoPage';
import SetupPage from './components/SetupPage';
import { UploadCloudIcon } from './components/Icons';
import { useConversations } from './hooks/useConversations';
import { useUploads } from './hooks/useUploads';
import { API_BASE, readApiError } from './api';
import { readPanelOpen, savePanelOpen } from './chatInfo';
import { canRedoLast, rewindLastExchange } from './chatHistory';
import { BRANCH_USAGE, RESEARCH_USAGE, parseBranchCommand, parseContextCommand, parseResearchCommand } from './commands';
import { runContextRequest } from './contextCommands';
import { applyEvent, failReply, isStreaming, patchReply, patchStep, settleReply } from './conversation';
import { openModal, closeModal, afterSearchShortcut } from './modals';
import { streamReply } from './replyStream';
import { readTerminalOpen, saveTerminalOpen } from './terminal';
import { applyTheme, effectiveTheme, readSavedTheme, saveTheme, systemPrefersDark, toggledTheme } from './theme';
import { needsTitle, watchForTitle } from './titles';
import { isAbort } from './uploader';

const RECONNECT_MS = 3000;

const EMPTY_DB_STATUS = { exists: false, file_count: 0 };
const EMPTY_MESSAGES = [];
const EMPTY_EXPANDED_SOURCES = {};

function App() {
  const [chats, setChats] = useState([]);
  const [activeChatId, setActiveChatId] = useState(null);
  const [chatsLoaded, setChatsLoaded] = useState(false);
  const [unreachable, setUnreachable] = useState(false);      // the chat list couldn't be fetched at startup

  // Keyed by chat id, so work going on in one chat keeps updating it even if the user switches to
  // another before it finishes. Messages and uploads have hooks of their own.
  const [loadingByChat, setLoadingByChat] = useState({});
  const [dbStatusByChat, setDbStatusByChat] = useState({});
  const [expandedSourcesByChat, setExpandedSourcesByChat] = useState({});
  const [contextUsageByChat, setContextUsageByChat] = useState({});
  const [draftByChat, setDraftByChat] = useState({});         // what is typed but not sent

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
  const showExperiments = modal?.name === 'experiments';
  const showMerge = modal?.name === 'merge';
  const viewingSource = modal?.name === 'source' ? modal.payload : null;
  const [searchFocus, setSearchFocus] = useState(null);   // {chatId, index}: a message to scroll to once its chat is showing
  const [showTerminal, setShowTerminal] = useState(readTerminalOpen);
  const [showInfoPanel, setShowInfoPanel] = useState(readPanelOpen);
  const [chatConfig, setChatConfig] = useState(null);
  // The explicit light / dark choice, or null to follow the system
  const [savedTheme, setSavedTheme] = useState(readSavedTheme);
  const [systemDark, setSystemDark] = useState(systemPrefersDark);
  const [apiKeyStatus, setApiKeyStatus] = useState(null);
  const [view, setView] = useState('chat'); // 'chat' | 'info' | 'setup'

  const abortControllersRef = useRef({});

  // The latest of these, for code that runs after an await and would otherwise read a stale one
  const chatsRef = useRef([]);
  chatsRef.current = chats;
  const activeChatRef = useRef(null);
  activeChatRef.current = activeChatId;
  // Chats something is running in. A ref as well as state, so a second click in the same moment is refused.
  const busyRef = useRef(new Set());

  const conversations = useConversations();
  const messages = conversations.messagesByChat[activeChatId] || EMPTY_MESSAGES;
  const historyState = conversations.stateByChat[activeChatId];

  // Shows a note in a chat that isn't part of the conversation with the model
  const addNote = (chatId, role, content) => conversations.append(chatId, { role, content });

  const uploads = useUploads({
    chatId: activeChatId,
    onNote: addNote,
    onIndexed: (chatId) => { checkStatuses(chatId); refreshChats(); },
  });

  // A reply this page isn't receiving itself (it was reloaded meanwhile) keeps the chat busy too
  const loading = loadingByChat[activeChatId] || isStreaming(messages);
  const dbStatus = dbStatusByChat[activeChatId] || EMPTY_DB_STATUS;
  const expandedSources = expandedSourcesByChat[activeChatId] || EMPTY_EXPANDED_SOURCES;
  const input = draftByChat[activeChatId] || '';

  const setDraft = (chatId, text) => setDraftByChat(prev => ({ ...prev, [chatId]: text }));

  const setChatLoading = (chatId, value) => {
    if (value) busyRef.current.add(chatId); else busyRef.current.delete(chatId);
    setLoadingByChat(prev => ({ ...prev, [chatId]: value }));
  };
  const isBusy = (chatId) => busyRef.current.has(chatId) || isStreaming(conversations.listOf(chatId));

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

  // Load the chat list on mount, and open the first chat if any exist. The backend takes a few seconds
  // to start, and is often started together with this page, so keep asking until it answers.
  useEffect(() => {
    let stopped = false;
    let timer = null;
    const connect = async () => {
      const fetched = await refreshChats();
      if (stopped) return;
      if (!fetched) {
        setUnreachable(true);
        timer = setTimeout(connect, RECONNECT_MS);
        return;
      }
      setUnreachable(false);
      if (fetched.length > 0) openChat(fetched[0].id);
      setChatsLoaded(true);
      refreshApiKeyStatus();
    };
    connect();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Stop in-flight chat requests on unmount
  useEffect(() => () => {
    // eslint-disable-next-line react-hooks/exhaustive-deps
    Object.values(abortControllersRef.current).forEach(controller => controller.abort());
  }, []);

  const checkStatuses = async (chatId) => {
    try {
      const dbResponse = await axios.get(`${API_BASE}/chats/${chatId}/database/status`);
      setDbStatusByChat(prev => ({ ...prev, [chatId]: dbResponse.data }));
    } catch (error) {
      console.error('failed to check statuses:', error);
    }
  };

  const openChat = (chatId) => {
    setActiveChatId(chatId);
    checkStatuses(chatId);
    conversations.load(chatId);
  };

  const switchChat = (chatId) => {
    close('library', 'context', 'merge', 'source');
    setView('chat');
    openChat(chatId);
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

  // A file dropped beside the drop area would make the browser open it in place of this page
  useEffect(() => {
    const ignore = (e) => { if (!e.defaultPrevented) e.preventDefault(); };
    window.addEventListener('dragover', ignore);
    window.addEventListener('drop', ignore);
    return () => {
      window.removeEventListener('dragover', ignore);
      window.removeEventListener('drop', ignore);
    };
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

  // Drops everything the page remembers about a chat that no longer exists, and stops what it was doing for it
  const forgetChat = (chatId) => {
    conversations.forget(chatId);
    uploads.forget(chatId);
    abortControllersRef.current[chatId]?.abort();
    busyRef.current.delete(chatId);
    [setLoadingByChat, setDbStatusByChat, setExpandedSourcesByChat, setContextUsageByChat, setDraftByChat].forEach(setter => {
      setter(prev => {
        const next = { ...prev };
        delete next[chatId];
        return next;
      });
    });
  };

  // Forks a chat. Branching at a message (atIndex) keeps the messages up to it; otherwise all of them.
  const handleBranch = async (chatId, atIndex = null, name = null) => {
    try {
      await conversations.flush(chatId);       // the server branches from what it has saved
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
      setChats(prev => prev.map(c => (c.id === chatId ? { ...c, ...data } : c)));
    } catch (error) {
      addNote(chatId, 'error', `the chat wasn't renamed: ${readApiError(error).message}`);
    }
  };

  // Merges the open branch into its parent; throws so the merge dialog can show why it failed
  const handleMerge = async (request) => {
    const branchId = activeChatId;
    const knownParent = chatsRef.current.find(c => c.id === branchId)?.parent_id;
    // A save still on its way would overwrite the merged list with the one from before
    await Promise.all([conversations.flush(branchId), conversations.flush(knownParent)]);
    const { data } = await axios.post(`${API_BASE}/chats/${branchId}/merge`, request);
    const parentId = data.parent_id;

    // The server changed the parent's messages, so the page takes the merged list rather than
    // saving its own copy over it. Only what was added animates in.
    conversations.adopt(parentId, data.messages, request.mode === 'replace' ? 0 : data.added);
    if (data.deleted) forgetChat(branchId);

    close('merge');
    await refreshChats();
    switchChat(parentId);
    refreshContextUsage(parentId);
  };

  const handleDeleteChat = async (chatId) => {
    try {
      await axios.delete(`${API_BASE}/chats/${chatId}`);
    } catch (error) {
      if (error.response?.status !== 404) {      // 404: it was already gone, deleted from another window
        addNote(chatId, 'error', `the chat wasn't deleted: ${readApiError(error).message}`);
        return;
      }
    }

    const remaining = chatsRef.current.filter(c => c.id !== chatId);
    setChats(remaining);
    forgetChat(chatId);
    refreshChats();      // its branches moved up to its own parent

    if (activeChatRef.current === chatId) {
      if (remaining.length > 0) {
        switchChat(remaining[0].id);
      } else {
        setActiveChatId(null);
      }
    }
  };

  // Runs a /context slash command. These never reach the model or the
  // context itself: the command is echoed as a user message, and the
  // outcome comes back as a system message.
  const runContextCommand = async (chatId, command, rawInput) => {
    if (command.type === 'open') {
      open('context');
      return;
    }

    conversations.update(chatId, prev => [...prev, { role: 'user', content: rawInput.trim() }]);
    setChatLoading(chatId, true);
    let outcome;
    try {
      outcome = { role: 'system', content: await runContextRequest(chatId, command) };
    } catch (error) {
      const { message, code } = readApiError(error);
      outcome = { role: 'error', content: message, code };
    }
    conversations.append(chatId, outcome);
    setChatLoading(chatId, false);
    refreshContextUsage(chatId);
  };

  const runResearchCommand = async (chatId, command, rawInput) => {
    conversations.update(chatId, prev => [...prev, { role: 'user', content: rawInput.trim() }]);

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
    conversations.append(chatId, added);
  };

  const runBranchCommand = async (chatId, command) => {
    if (command.type === 'branch') {
      await handleBranch(chatId, null, command.name);
    } else if (chatsRef.current.find(c => c.id === chatId)?.parent_id) {
      open('merge');
    } else {
      addNote(chatId, 'system', `this chat isn't a branch, so there is nothing to merge into. ${BRANCH_USAGE}`);
    }
  };

  // The user's answer to "athena wants to run this code"
  const handlePermission = async (stepId, requestId, approve, scope = 'once') => {
    const chatId = activeChatId;
    const setState = (state) => conversations.update(chatId, prev => prev.map(message => (
      message.steps ? patchStep(message, stepId, step => (
        step.permission?.id === requestId ? { ...step, permission: { ...step.permission, state } } : step
      )) : message
    )));
    setState(approve ? 'approved' : 'denied');
    try {
      await axios.post(`${API_BASE}/chats/${chatId}/agent/permissions/${requestId}`, { approve, scope });
    } catch (error) {
      setState('expired');
    }
  };

  // Sends a question to the model and shows the reply as it is written
  const ask = async (chatId, question) => {
    setChatLoading(chatId, true);
    conversations.update(chatId, prev => [
      ...prev,
      { role: 'user', content: question },
      { role: 'assistant', content: '', sources: null, response_time: null, streaming: true },
    ]);
    const controller = new AbortController();
    abortControllersRef.current[chatId] = controller;

    // Once the server says it has started, it saves the question and the reply itself, as they happen, and a
    // save from here would get in its way. Until then (a request that failed outright) the browser saves what it shows.
    let serverSaves = false;
    await conversations.flush(chatId);
    conversations.hold(chatId);
    try {
      // The server owns each chat's conversation context (editable via /context), so only the new message is sent
      await streamReply(`${API_BASE}/chats/${chatId}/qa/chat/stream`, question, {
        signal: controller.signal,
        onEvent: (event) => {
          if (event.type === 'started') {
            serverSaves = true;
          } else if (event.type === 'complete') {
            conversations.update(chatId, prev => settleReply(prev, { response_time: event.response_time }));
          } else {
            conversations.update(chatId, prev => patchReply(prev, reply => applyEvent(reply, event)));
          }
        },
      });
    } catch (error) {
      if (isAbort(error)) {
        // Stopped by the user: keep whatever already streamed in, just stop treating it as in progress
        conversations.update(chatId, prev => settleReply(prev));
      } else {
        const { message, code } = readApiError(error);
        conversations.update(chatId, prev => failReply(prev, { role: 'error', content: message, code }));
      }
    }
    if (conversations.isForgotten(chatId)) return;      // deleted while it was answering

    delete abortControllersRef.current[chatId];
    conversations.release(chatId);
    if (!serverSaves) conversations.save(chatId);
    setChatLoading(chatId, false);
    refreshContextUsage(chatId);
    // A chat started without a name is named by the server once this reply is done
    if (needsTitle(chatsRef.current, chatId)) watchForTitle(chatId, refreshChats);
  };

  const canSend = (chatId, text) => (
    !!chatId && text.trim() !== '' && !isBusy(chatId) && conversations.isReady(chatId)
  );

  // Sends what was typed: a command to where it belongs, anything else to the model
  const sendMessage = async (chatId, text) => {
    if (!canSend(chatId, text)) return;
    const command = parseContextCommand(text);
    if (command) return runContextCommand(chatId, command, text);
    const research = parseResearchCommand(text);
    if (research) return runResearchCommand(chatId, research, text);
    const branch = parseBranchCommand(text);
    if (branch) return runBranchCommand(chatId, branch);
    return ask(chatId, text);
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    if (!canSend(activeChatId, input)) return;
    setDraft(activeChatId, '');
    sendMessage(activeChatId, input);
  };

  // Which replies have their sources open is remembered by position, so it goes with the messages it was about
  const forgetExpandedFrom = (chatId, index) => setExpandedSourcesByChat(prev => ({
    ...prev,
    [chatId]: Object.fromEntries(Object.entries(prev[chatId] || {}).filter(([at]) => Number(at) < index)),
  }));

  // Rewinds to before the last question, then either asks it again
  // ("regenerate") or puts it back in the box to change ("edit"). The model's
  // memory of that exchange is dropped too, so the old answer isn't counted
  // alongside the new one.
  const redoLastExchange = async (mode) => {
    const chatId = activeChatId;
    if (!chatId || isBusy(chatId)) return;
    const rewound = rewindLastExchange(conversations.listOf(chatId));
    if (!rewound) return;

    setChatLoading(chatId, true);
    conversations.update(chatId, () => rewound.kept);
    conversations.save(chatId);
    forgetExpandedFrom(chatId, rewound.kept.length);
    try {
      await axios.post(`${API_BASE}/chats/${chatId}/context/undo`, { question: rewound.text });
    } catch (error) {
      console.error('failed to undo the remembered exchange:', error);
    }
    setChatLoading(chatId, false);

    if (mode === 'edit') {
      setDraft(chatId, rewound.text);
      setTimeout(() => document.querySelector('.chat-input')?.focus(), 0);
      return;
    }
    await sendMessage(chatId, rewound.text);
  };

  const handleCancelResponse = () => {
    if (!activeChatId) return;
    abortControllersRef.current[activeChatId]?.abort();
    conversations.abandonReply(activeChatId);
  };

  // The model's context is what it remembers of the conversation, so it goes when the conversation does
  const forgetContext = async (chatId) => {
    try {
      await axios.delete(`${API_BASE}/chats/${chatId}/context`);
    } catch (error) {
      console.error('failed to clear context:', error);
    }
    refreshContextUsage(chatId);
  };

  const clearChat = () => {
    if (!activeChatId) return;
    conversations.restart(activeChatId);
    forgetExpandedFrom(activeChatId, 0);
    forgetContext(activeChatId);
  };

  const resetDatabase = async () => {
    const chatId = activeChatId;
    if (!chatId || isBusy(chatId)) return;

    setChatLoading(chatId, true);
    try {
      await axios.post(`${API_BASE}/chats/${chatId}/database/reset`, {});
      conversations.restart(chatId, [{ role: 'system', content: 'Database reset successfully' }]);
      forgetExpandedFrom(chatId, 0);
      forgetContext(chatId);
      checkStatuses(chatId);
      refreshChats();
    } catch (error) {
      addNote(chatId, 'error', `reset failed: ${readApiError(error).message}`);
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

  const uploadQueue = (
    <UploadQueue
      uploadQueue={uploads.queue}
      unfinished={uploads.unfinished}
      onPause={uploads.pause}
      onResume={uploads.resume}
      onCancel={uploads.cancel}
      onPickFiles={uploads.upload}
      onDiscardUnfinished={uploads.discard}
    />
  );

  const renderChatView = () => (
    <>
      <div className="subtitle">
        {agentEnabled
          ? 'ask anything · athena searches your documents and the web, calculates and runs code'
          : 'ask questions grounded in your uploaded pdfs'}
      </div>

      {historyState === 'failed' && (
        <div className="load-error" role="alert">
          this chat's messages couldn't be loaded. they are still saved.
          <button type="button" className="error-action" onClick={() => conversations.load(activeChatId)}>try again</button>
        </div>
      )}

      {unreachable ? (
        <div className="empty-state" role="status">
          <h2>waiting for the <em className="serif">backend</em></h2>
          <p>
            athena can't reach its backend yet. it may still be starting; if it isn't running, start it
            with <code>./start_app.sh</code>. this page connects by itself.
          </p>
        </div>
      ) : !chatsLoaded ? null : !activeChatId ? (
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
          <UploadDropzone onFiles={uploads.upload} disabled={loading} />
          {uploadQueue}
        </div>
      ) : (
        <>
          <UploadDropzone onFiles={uploads.upload} disabled={loading} compact={canChat} />
          {uploadQueue}
          <MessageList
            chatId={activeChatId}
            onDecidePermission={handlePermission}
            messages={messages}
            expandedSources={expandedSources}
            onToggleSources={toggleSources}
            onViewSource={(source) => open('source', source)}
            onOpenSettings={() => open('apiKey')}
            animateFrom={conversations.baselineOf(activeChatId)}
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
            setInput={(text) => setDraft(activeChatId, text)}
            onSubmit={handleSubmit}
            onCancel={handleCancelResponse}
            canChat={canChat}
            ready={historyState === 'ready'}
            loading={loading}
            agentEnabled={agentEnabled}
          />
          {loading && !isStreaming(messages) && (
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
          onOpenExperiments={() => open('experiments')}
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

        {showExperiments && activeChatId && (
          <ExperimentsModal
            chatId={activeChatId}
            onApplied={setChatConfig}
            onClose={() => close('experiments')}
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
            onConfigChanged={setChatConfig}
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
