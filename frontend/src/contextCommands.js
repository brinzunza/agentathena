// What the /context commands do on the server, and how their outcome reads in the chat.

import axios from 'axios';
import { API_BASE } from './api';
import { CONTEXT_USAGE } from './commands';

const change = ({ before, after }) => `${before} ${before === 1 ? 'entry' : 'entries'} → ${after}`;

export async function runContextRequest(chatId, command) {
  const url = `${API_BASE}/chats/${chatId}/context`;
  const { topic } = command;

  switch (command.type) {
    case 'compact': {
      const { data } = await axios.post(`${url}/compact`, { focus: command.focus || '' });
      return data.before === 0 ? 'context is already empty' : `context compacted: ${change(data)}`;
    }
    case 'keep': {
      const { data } = await axios.post(`${url}/keep`, { topic });
      if (data.before === 0) return 'context is already empty';
      if (data.kept === 0) return `nothing in the context was about "${topic}", so it is now empty`;
      return `context narrowed to "${topic}": ${change(data)}`;
    }
    case 'forget': {
      const { data } = await axios.post(`${url}/forget`, { topic });
      if (data.before === 0) return 'context is already empty';
      if (data.removed === 0) return `nothing in the context was about "${topic}"`;
      return `removed what the context said about "${topic}": ${change(data)}`;
    }
    case 'clear':
      await axios.delete(url);
      return 'context cleared';
    default:
      return CONTEXT_USAGE;
  }
}
