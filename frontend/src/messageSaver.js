// Saves message lists to the server, which takes a chat's whole list each time.
//
// Whole lists make order matter: an older one arriving last would undo a newer one. So each chat has one
// save on its way at most, and of the lists waiting behind it only the newest is sent.
//
// While the server is writing a reply it saves the conversation itself, and a list from here would overwrite
// that. `hold` keeps this chat's saves back until `release`, which sends the list as it is by then - and only
// if something was added meanwhile that the server doesn't know about.

export function createMessageSaver(put, onError = () => {}) {
  const chats = {};
  const entryOf = (chatId) => {
    chats[chatId] = chats[chatId] || { next: null, held: false, dirty: false, running: null };
    return chats[chatId];
  };

  const run = async (chatId, entry) => {
    while (entry.next && !entry.held) {
      const messages = entry.next;
      entry.next = null;
      try {
        await put(chatId, messages);
      } catch (error) {
        if (chats[chatId] === entry) onError(error, chatId);
      }
    }
    entry.running = null;
  };
  const start = (chatId, entry) => {
    if (!entry.running && entry.next && !entry.held) entry.running = run(chatId, entry);
  };

  return {
    save(chatId, messages) {
      const entry = entryOf(chatId);
      if (entry.held) {
        entry.dirty = true;
        return;
      }
      entry.next = messages;
      start(chatId, entry);
    },

    // Resolves once everything asked for so far has been sent. Needed before anything on the server that
    // reads or adds to the saved list: a new question, a branch, a merge.
    async flush(chatId) {
      await chats[chatId]?.running;
    },

    hold(chatId) {
      const entry = entryOf(chatId);
      entry.held = true;
      entry.dirty = false;
    },

    release(chatId, messages) {
      const entry = chats[chatId];
      if (!entry) return;
      entry.held = false;
      if (entry.dirty) entry.next = messages;
      entry.dirty = false;
      start(chatId, entry);
    },

    // The chat is gone: drop what was waiting
    forget(chatId) {
      if (chats[chatId]) chats[chatId].next = null;
      delete chats[chatId];
    },
  };
}
