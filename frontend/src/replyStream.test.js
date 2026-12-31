import { TextDecoder, TextEncoder } from 'util';
import { streamReply } from './replyStream';

beforeAll(() => { Object.assign(global, { TextDecoder, TextEncoder }); });

const bodyOf = (...pieces) => {
  const waiting = pieces.map((piece) => (typeof piece === 'string' ? new TextEncoder().encode(piece) : piece));
  return { getReader: () => ({ read: async () => (waiting.length ? { done: false, value: waiting.shift() } : { done: true }) }) };
};
const line = (event) => `data: ${JSON.stringify(event)}\n\n`;

async function play(...pieces) {
  global.fetch = jest.fn(async () => ({ ok: true, body: bodyOf(...pieces) }));
  const events = [];
  await streamReply('http://api/stream', 'why?', { onEvent: (event) => events.push(event) });
  return events;
}

describe('reading a streamed reply', () => {
  test('events cut anywhere, even inside a character, come out whole', async () => {
    const bytes = new TextEncoder().encode(line({ type: 'chunk', content: 'olé' }) + line({ type: 'complete' }));
    const at = bytes.indexOf(0xc3) + 1;
    expect(await play(bytes.slice(0, at), bytes.slice(at))).toEqual([{ type: 'chunk', content: 'olé' }, { type: 'complete' }]);
  });

  test('it is over at "complete", whatever comes after', async () => {
    expect(await play(line({ type: 'complete' }) + line({ type: 'chunk', content: 'late' }))).toEqual([{ type: 'complete' }]);
  });

  test('a stream that ends early is a failure', async () => {
    await expect(play(line({ type: 'chunk', content: 'hal' }))).rejects.toThrow(/ended before it finished/);
  });

  test('an error event gets out, with its code', async () => {
    await expect(play(line({ type: 'error', message: 'no key', code: 'auth' }))).rejects.toMatchObject({ message: 'no key', errorCode: 'auth' });
  });

  test('a line that is not JSON is skipped', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    expect(await play(`data: {broken\n${line({ type: 'complete' })}`)).toEqual([{ type: 'complete' }]);
    expect(warn).toHaveBeenCalled();
    warn.mockRestore();
  });

  test('a refused request says why', async () => {
    global.fetch = jest.fn(async () => ({ ok: false, status: 400, json: async () => ({ detail: 'no documents' }) }));
    await expect(streamReply('u', 'q', { onEvent() {} })).rejects.toThrow('no documents');
    global.fetch = jest.fn(async () => ({ ok: false, status: 500, json: async () => { throw new Error('html'); } }));
    await expect(streamReply('u', 'q', { onEvent() {} })).rejects.toThrow(/\(500\)/);
  });
});
