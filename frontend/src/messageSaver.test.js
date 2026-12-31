import { createMessageSaver } from './messageSaver';

// A server that answers when told to
function slowServer() {
  const waiting = [];
  const got = [];
  const put = jest.fn((chatId, messages) => new Promise((resolve, reject) => {
    got.push([chatId, messages]);
    waiting.push({ resolve, reject });
  }));
  const settle = async (how = 'resolve') => {
    waiting.shift()[how](new Error('no'));
    for (let i = 0; i < 5; i += 1) await Promise.resolve();
  };
  return { put, got, answer: () => settle('resolve'), refuse: () => settle('reject') };
}

describe('saving a conversation', () => {
  test('one save at a time, and of those waiting only the newest is sent', async () => {
    const server = slowServer();
    const saver = createMessageSaver(server.put);
    saver.save('c', ['1']);
    saver.save('c', ['1', '2']);
    saver.save('c', ['1', '2', '3']);
    expect(server.got).toEqual([['c', ['1']]]);
    await server.answer();
    expect(server.got).toEqual([['c', ['1']], ['c', ['1', '2', '3']]]);
  });

  test('chats do not wait for each other', () => {
    const server = slowServer();
    const saver = createMessageSaver(server.put);
    saver.save('a', ['1']);
    saver.save('b', ['2']);
    expect(server.got).toHaveLength(2);
  });

  test('flush waits for everything asked for so far', async () => {
    const server = slowServer();
    const saver = createMessageSaver(server.put);
    saver.save('c', ['1']);
    saver.save('c', ['2']);
    let flushed = false;
    const done = saver.flush('c').then(() => { flushed = true; });
    await server.answer();
    expect(flushed).toBe(false);
    await server.answer();
    await done;
    expect(flushed).toBe(true);
    await saver.flush('a chat nothing was saved for');
  });

  test('while the server writes a reply nothing is sent, and afterwards the list as it is by then', () => {
    const server = slowServer();
    const saver = createMessageSaver(server.put);
    saver.hold('c');
    saver.save('c', ['question', 'half a reply', 'note']);
    expect(server.got).toEqual([]);
    saver.release('c', ['question', 'the reply', 'note']);
    expect(server.got).toEqual([['c', ['question', 'the reply', 'note']]]);
  });

  test('if nothing was added meanwhile the server is left with its own copy', () => {
    const server = slowServer();
    const saver = createMessageSaver(server.put);
    saver.hold('c');
    saver.release('c', ['question', 'the reply']);
    expect(server.got).toEqual([]);
  });

  test('a failed save is reported and does not stop the next', async () => {
    const server = slowServer();
    const onError = jest.fn();
    const saver = createMessageSaver(server.put, onError);
    saver.save('c', ['1']);
    saver.save('c', ['2']);
    await server.refuse();
    expect(onError).toHaveBeenCalledTimes(1);
    expect(server.got).toHaveLength(2);
  });

  test('a deleted chat is not saved again, and its failures are nobody\'s business', async () => {
    const server = slowServer();
    const onError = jest.fn();
    const saver = createMessageSaver(server.put, onError);
    saver.save('c', ['1']);
    saver.save('c', ['2']);
    saver.forget('c');
    await server.refuse();
    expect(server.got).toHaveLength(1);
    expect(onError).not.toHaveBeenCalled();
  });
});
