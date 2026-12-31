import { useEffect, useMemo, useRef, useState } from 'react';
import axios from 'axios';
import { API_BASE } from '../api';
import { forSaving, isStreaming, settleReply } from '../conversation';
import { createMessageSaver } from '../messageSaver';

const WATCH_MS = 2000;

const without = (all, key) => { const { [key]: _gone, ...rest } = all; return rest; };
const fetchMessages = async (chatId) => (await axios.get(`${API_BASE}/chats/${chatId}/messages`)).data.messages || [];

/**
 * The messages of every chat opened so far, and keeping them saved.
 *
 * A chat's messages are fetched the first time it is opened; after that the page's own copy counts, and
 * switching back to a chat doesn't fetch over it. Nothing is ever saved for a chat whose messages haven't
 * been loaded: that would replace its history with whatever little is on the page.
 */
export function useConversations() {
  const [messagesByChat, setMessagesByChat] = useState({});
  const [stateByChat, setStateByChat] = useState({});       // 'loading' | 'ready' | 'failed'

  // The functions below are made once and read the latest lists here, so they can be called from code that
  // started many renders ago (a reply that streams for a minute)
  const latest = useRef({});
  const states = useRef({});
  const baselines = useRef({});       // how many messages a chat had when it loaded; only later ones animate in
  const watches = useRef({});
  const forgotten = useRef(new Set());

  const actions = useMemo(() => {
    const saver = createMessageSaver(
      (chatId, messages) => axios.put(`${API_BASE}/chats/${chatId}/messages`, { messages }),
      (error) => console.error('failed to save messages:', error),
    );
    const listOf = (chatId) => latest.current[chatId] || [];

    const write = (chatId, messages) => {
      if (forgotten.current.has(chatId)) return;
      latest.current = { ...latest.current, [chatId]: messages };
      setMessagesByChat(latest.current);
    };
    const setState = (chatId, state) => {
      states.current = { ...states.current, [chatId]: state };
      setStateByChat(states.current);
    };
    const save = (chatId) => {
      if (states.current[chatId] === 'ready') saver.save(chatId, forSaving(listOf(chatId)));
    };
    const release = (chatId) => saver.release(chatId, forSaving(listOf(chatId)));

    // The saved conversation ends in a reply still being written: the page was reloaded in the middle of it,
    // or it is open in another window. Fetch it again until the server has settled it.
    const watch = (chatId, known) => {
      const current = { known, timer: null };
      watches.current[chatId] = current;
      saver.hold(chatId);
      const look = async () => {
        let messages = null;
        try {
          messages = await fetchMessages(chatId);
        } catch (error) {
          console.error('failed to check on a reply:', error);
        }
        if (watches.current[chatId] !== current) return;
        if (messages) {
          const added = listOf(chatId).slice(current.known);      // notes this page has added since
          current.known = messages.length;
          baselines.current[chatId] = messages.length;
          write(chatId, [...messages, ...added]);
          if (!isStreaming(messages)) {
            delete watches.current[chatId];
            release(chatId);
            return;
          }
        }
        current.timer = setTimeout(look, WATCH_MS);
      };
      current.timer = setTimeout(look, WATCH_MS);
    };
    const unwatch = (chatId) => {
      clearTimeout(watches.current[chatId]?.timer);
      delete watches.current[chatId];
    };

    return {
      listOf,
      save,
      release,
      isReady: (chatId) => states.current[chatId] === 'ready',
      hold: saver.hold,
      flush: saver.flush,

      async load(chatId) {
        if (['loading', 'ready'].includes(states.current[chatId])) return;
        setState(chatId, 'loading');
        let history;
        try {
          history = await fetchMessages(chatId);
        } catch (error) {
          console.error('failed to load messages:', error);
          if (states.current[chatId] === 'loading') setState(chatId, 'failed');
          return;
        }
        if (states.current[chatId] !== 'loading') return;     // replaced, or the chat was deleted, meanwhile
        const added = listOf(chatId);        // e.g. an upload that finished before the history arrived
        baselines.current[chatId] = history.length;
        write(chatId, [...history, ...added]);
        setState(chatId, 'ready');
        if (isStreaming(history)) watch(chatId, history.length);
        if (added.length > 0) save(chatId);
      },

      update(chatId, change) {
        write(chatId, change(listOf(chatId)));
      },

      append(chatId, message) {
        write(chatId, [...listOf(chatId), message]);
        save(chatId);
      },

      // Takes a list the server already has (after a merge), of which the last `added` are new
      adopt(chatId, messages, added) {
        unwatch(chatId);
        baselines.current[chatId] = messages.length - added;
        write(chatId, messages);
        setState(chatId, 'ready');
      },

      // Starts the conversation over with these messages
      restart(chatId, messages = []) {
        baselines.current[chatId] = 0;
        write(chatId, messages);
        save(chatId);
      },

      // Stop waiting for a reply this page isn't the one receiving
      abandonReply(chatId) {
        if (!watches.current[chatId]) return;
        unwatch(chatId);
        write(chatId, settleReply(listOf(chatId)));
        release(chatId);
        save(chatId);
      },

      baselineOf: (chatId) => baselines.current[chatId] ?? Infinity,

      // The chat is gone; anything that still arrives for it is dropped
      forget(chatId) {
        forgotten.current.add(chatId);
        unwatch(chatId);
        saver.forget(chatId);
        delete baselines.current[chatId];
        latest.current = without(latest.current, chatId);
        states.current = without(states.current, chatId);
        setMessagesByChat(latest.current);
        setStateByChat(states.current);
      },
      isForgotten: (chatId) => forgotten.current.has(chatId),
    };
  }, []);

  useEffect(() => () => {
    // eslint-disable-next-line react-hooks/exhaustive-deps
    Object.values(watches.current).forEach((current) => clearTimeout(current.timer));
  }, []);

  return { messagesByChat, stateByChat, ...actions };
}
