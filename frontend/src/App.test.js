// The page as a whole, against a stand-in for the backend: the things that go wrong between its parts.
import React from 'react';
import { TextDecoder, TextEncoder } from 'util';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import axios from 'axios';
import App from './App';

jest.mock('axios', () => ({
  __esModule: true,
  default: { get: jest.fn(), put: jest.fn(), post: jest.fn(), patch: jest.fn(), delete: jest.fn() },
}));
jest.mock('./components/Markdown', () => ({ __esModule: true, default: ({ children }) => <div>{children}</div> }));

const refuse = (status, detail) => Promise.reject(Object.assign(new Error(`status ${status}`), { response: { status, data: { detail } } }));
const offline = () => Promise.reject(new Error('Network Error'));

let server;      // what the backend holds, and hooks to make it misbehave

function startServer() {
  server = {
    chats: [{ id: 'a', name: 'alpha', document_count: 1 }, { id: 'b', name: 'beta', document_count: 0 }],
    messages: { a: [{ role: 'user', content: 'old question' }, { role: 'assistant', content: 'old answer' }], b: [] },
    saves: [],
    get: null,
  };
  axios.get.mockImplementation((url) => {
    const custom = server.get?.(url);
    if (custom) return custom;
    const path = url.replace(/^http:\/\/localhost:8000/, '');
    const chat = path.split('/')[2];
    if (path === '/chats') return Promise.resolve({ data: server.chats });
    if (path === '/settings/api-key') return Promise.resolve({ data: { provider: 'Ollama', provider_id: 'ollama', model: 'm', has_key: true } });
    if (path === '/settings/schema') return Promise.resolve({ data: { groups: [], fields: [], tools: [] } });
    if (path.endsWith('/messages')) return Promise.resolve({ data: { messages: server.messages[chat] } });
    if (path.endsWith('/config')) return Promise.resolve({ data: { agent_enabled: true } });
    if (path.endsWith('/database/status')) return Promise.resolve({ data: { exists: true, file_count: 1 } });
    if (path.endsWith('/documents')) return Promise.resolve({ data: [] });
    if (path.endsWith('/context/usage')) return Promise.resolve({ data: { enabled: false, total_exchanges: 0 } });
    return refuse(404, `no ${path}`);
  });
  axios.put.mockImplementation((url, body) => {
    const chat = url.split('/').slice(-2)[0];
    server.saves.push([chat, body.messages]);
    return Promise.resolve({ data: {} });
  });
  axios.post.mockResolvedValue({ data: {} });
  axios.delete.mockResolvedValue({ data: {} });
}

// A reply whose events the test sends one at a time
function openStream() {
  const queue = [];
  let wake = null;
  const push = (item) => { queue.push(item); wake?.(); };
  global.fetch = jest.fn(async (url, { signal } = {}) => {
    if (url.endsWith('/uploads')) return { ok: true, json: async () => ({ uploads: [] }) };
    return {
      ok: true,
      body: {
        getReader: () => ({
          read: () => new Promise((resolve, reject) => {
            const next = () => {
              if (signal?.aborted) reject(Object.assign(new Error('aborted'), { name: 'AbortError' }));
              else if (queue.length) resolve({ done: false, value: new TextEncoder().encode(`data: ${JSON.stringify(queue.shift())}\n\n`) });
              else wake = next;
            };
            signal?.addEventListener('abort', next);
            next();
          }),
        }),
      },
    };
  });
  return { send: (event) => act(async () => { push(event); await new Promise((r) => { setTimeout(r, 0); }); }) };
}

// Lets the page catch up with everything that has been answered
const settle = () => act(async () => { for (let i = 0; i < 20; i += 1) await Promise.resolve(); });
const start = async () => { render(<App />); await settle(); };

const box = () => screen.getByLabelText('message');
async function ask(text) {
  await waitFor(() => expect(box().disabled).toBe(false));
  fireEvent.change(box(), { target: { value: text } });
  fireEvent.submit(box().form);
  await settle();
}
const chatRow = (name) => screen.getByRole('button', { name });

beforeAll(() => {
  Object.assign(global, { TextDecoder, TextEncoder });
  global.ResizeObserver = class { observe() {} disconnect() {} };
});
beforeEach(() => {
  jest.spyOn(console, 'error').mockImplementation(() => {});
  localStorage.clear();
  startServer();
  openStream();
});
afterEach(() => { jest.restoreAllMocks(); jest.useRealTimers(); });

test('asking a question shows the reply as it arrives, and leaves the saving to the server', async () => {
  const stream = openStream();
  await start();
  await screen.findByText('old answer');
  await ask('new question');
  await stream.send({ type: 'started' });
  await stream.send({ type: 'chunk', content: 'new ans' });
  expect(screen.getByText('new ans')).toBeTruthy();
  await stream.send({ type: 'chunk', content: 'wer' });
  await stream.send({ type: 'complete', response_time: 1 });
  expect(screen.getByText('new answer')).toBeTruthy();
  await waitFor(() => expect(box().disabled).toBe(false));
  expect(server.saves).toEqual([]);
});

test('a note that arrives during a reply is saved after it, with the whole reply', async () => {
  const stream = openStream();
  axios.patch.mockImplementation(() => refuse(400, 'too long'));
  await start();
  await screen.findByText('old answer');
  await ask('new question');
  await stream.send({ type: 'started' });
  await stream.send({ type: 'chunk', content: 'half' });

  fireEvent.click(screen.getByText('rename'));
  fireEvent.change(screen.getByLabelText('chat name'), { target: { value: 'gamma' } });
  fireEvent.submit(screen.getByLabelText('chat name').form);
  await settle();
  expect(await screen.findByText(/wasn't renamed: too long/)).toBeTruthy();
  expect(server.saves).toEqual([]);

  await stream.send({ type: 'chunk', content: ' and half' });
  await stream.send({ type: 'complete', response_time: 1 });
  await waitFor(() => expect(server.saves).toHaveLength(1));
  const [chat, saved] = server.saves[0];
  expect(chat).toBe('a');
  expect(saved.map((m) => m.content)).toEqual([
    'old question', 'old answer', 'new question', 'half and half', "the chat wasn't renamed: too long"]);
  expect(saved.some((m) => m.streaming)).toBe(false);
});

test('a chat whose messages could not be loaded is never saved over, and can be tried again', async () => {
  let broken = true;
  server.get = (url) => (broken && url.endsWith('/a/messages') ? refuse(500, 'disk') : null);
  axios.delete.mockImplementation(() => refuse(500, 'locked'));
  await start();
  expect(await screen.findByText(/messages couldn't be loaded/)).toBeTruthy();
  expect(box().disabled).toBe(true);

  // a note still appears, but saving it alone would erase the history
  fireEvent.click(screen.getByText('delete chat'));
  fireEvent.click(screen.getByText('yes'));
  await settle();
  expect(await screen.findByText(/wasn't deleted: locked/)).toBeTruthy();
  expect(server.saves).toEqual([]);

  broken = false;
  fireEvent.click(screen.getByText('try again'));
  await settle();
  expect(await screen.findByText('old answer')).toBeTruthy();
  expect(server.saves[0][1].map((m) => m.content)).toEqual(['old question', 'old answer', "the chat wasn't deleted: locked"]);
});

test('an unreachable backend is said, not mistaken for having no chats, and the page connects by itself', async () => {
  jest.useFakeTimers();
  let up = false;
  server.get = () => (up ? null : offline());
  await start();
  expect(await screen.findByText(/can't reach its backend/)).toBeTruthy();
  expect(screen.queryByText(/each chat has its own set/)).toBeNull();
  up = true;
  await act(async () => { jest.advanceTimersByTime(3000); });
  expect(await screen.findByText('old answer')).toBeTruthy();
  expect(screen.queryByText(/can't reach its backend/)).toBeNull();
});

test('a reply still being written when the page opens is followed until it is done', async () => {
  jest.useFakeTimers();
  server.messages.a = [{ role: 'user', content: 'q' }, { role: 'assistant', content: 'par', streaming: true, turn: 't' }];
  await start();
  expect(await screen.findByText('par')).toBeTruthy();
  expect(box().disabled).toBe(true);
  server.messages.a = [{ role: 'user', content: 'q' }, { role: 'assistant', content: 'part and whole' }];
  await act(async () => { jest.advanceTimersByTime(2000); });
  expect(await screen.findByText('part and whole')).toBeTruthy();
  await waitFor(() => expect(box().disabled).toBe(false));
  expect(server.saves).toEqual([]);
});

test('what is typed in one chat stays in that chat', async () => {
  await start();
  await screen.findByText('old answer');
  fireEvent.change(box(), { target: { value: 'half a thought' } });
  fireEvent.click(chatRow('beta'));
  await settle();
  expect(box().value).toBe('');
  fireEvent.keyDown(chatRow('alpha'), { key: 'Enter' });
  await settle();
  expect(box().value).toBe('half a thought');
});

test('sending twice in the same moment asks once', async () => {
  const stream = openStream();
  await start();
  await screen.findByText('old answer');
  await waitFor(() => expect(box().disabled).toBe(false));
  fireEvent.change(box(), { target: { value: 'once' } });
  fireEvent.submit(box().form); fireEvent.submit(box().form);
  await settle();
  await stream.send({ type: 'started' });
  expect(global.fetch.mock.calls.filter(([url]) => url.endsWith('/stream'))).toHaveLength(1);
});

test('stopping a reply keeps what there is', async () => {
  const stream = openStream();
  await start();
  await screen.findByText('old answer');
  await ask('long story');
  await stream.send({ type: 'started' });
  await stream.send({ type: 'chunk', content: 'once upon' });
  fireEvent.click(screen.getByLabelText('Stop generating'));
  await settle();
  await waitFor(() => expect(screen.queryByLabelText('Stop generating')).toBeNull());
  expect(screen.getByText('once upon')).toBeTruthy();
});

test('a reply that fails is replaced by the reason, which is saved when the server saved nothing', async () => {
  await start();
  await screen.findByText('old answer');
  global.fetch = jest.fn(async () => ({ ok: false, status: 400, json: async () => ({ detail: 'no documents yet' }) }));
  await ask('why?');
  expect(await screen.findByText(/no documents yet/)).toBeTruthy();
  await waitFor(() => expect(server.saves).toHaveLength(1));
  expect(server.saves[0][1].map((m) => m.role)).toEqual(['user', 'assistant', 'user', 'error']);
});

test('deleting a chat stops its reply and moves on; nothing is saved for it afterwards', async () => {
  const stream = openStream();
  server.messages.b = [{ role: 'user', content: 'beta question' }];
  await start();
  await screen.findByText('old answer');
  await ask('to be deleted');
  await stream.send({ type: 'started' });
  fireEvent.click(chatRow('beta'));
  await settle();
  fireEvent.click(chatRow('alpha'));
  await settle();
  // the sidebar locks deleting while the open chat answers, so the reply is stopped first
  fireEvent.click(screen.getByLabelText('Stop generating'));
  await settle();
  server.chats = server.chats.slice(1);
  fireEvent.click(screen.getByText('delete chat'));
  fireEvent.click(screen.getByText('yes'));
  await settle();
  expect(await screen.findByText('beta question')).toBeTruthy();
  expect(server.saves).toEqual([]);
});

test('a refused reset keeps the conversation and says why', async () => {
  axios.post.mockImplementation((url) => (url.endsWith('/database/reset') ? refuse(409, 'documents are still being processed') : Promise.resolve({ data: {} })));
  await start();
  await screen.findByText('old answer');
  fireEvent.click(screen.getByText('reset database'));
  fireEvent.click(screen.getByText('yes'));
  await settle();
  expect(await screen.findByText(/reset failed: documents are still being processed/)).toBeTruthy();
  expect(screen.getByText('old answer')).toBeTruthy();
  expect(axios.delete).not.toHaveBeenCalled();
});
