import { applyEvent, failReply, findStreaming, forSaving, isStreaming, patchReply, settleReply } from './conversation';

const question = { role: 'user', content: 'why?' };
const writing = (extra = {}) => ({ role: 'assistant', content: 'beca', streaming: true, ...extra });
const note = { role: 'system', content: 'Successfully processed 1 document' };

describe('the reply being written', () => {
  test('is found although a note was added after it', () => {
    const messages = [question, writing(), note];
    expect(findStreaming(messages)).toBe(1);
    expect(patchReply(messages, { content: 'because' })).toEqual([question, writing({ content: 'because' }), note]);
    expect(settleReply(messages, { response_time: 2 })).toEqual([question, { role: 'assistant', content: 'beca', response_time: 2 }, note]);
  });

  test('is not taken to be a finished reply', () => {
    const messages = [question, { role: 'assistant', content: 'because' }];
    expect(isStreaming(messages)).toBe(false);
    expect(patchReply(messages, { content: 'changed' })).toBe(messages);
  });

  test('gives its place to the error that ended it, and nothing else does', () => {
    const error = { role: 'error', content: 'no key' };
    expect(failReply([question, writing(), note], error)).toEqual([question, error, note]);
    expect(failReply([question, note], error)).toEqual([question, note, error]);
  });

  test('is saved as stopped, without the marks that say it is being written', () => {
    const steps = [{ id: 's1', status: 'running' }, { id: 's2', status: 'ok' }];
    const [saved] = forSaving([writing({ turn: 'abc', steps })]);
    expect(saved).not.toHaveProperty('streaming');
    expect(saved).not.toHaveProperty('turn');
    expect(saved.steps.map((s) => s.status)).toEqual(['stopped', 'ok']);
  });
});

describe('folding the stream into the reply', () => {
  const play = (events, reply = { role: 'assistant', content: '', streaming: true }) => events.reduce(applyEvent, reply);

  test('text adds up, and thinking aloud before a tool is dropped', () => {
    expect(play([{ type: 'chunk', content: 'let me look' }, { type: 'reset' }, { type: 'chunk', content: 'it is ' },
      { type: 'chunk', content: '4' }]).content).toBe('it is 4');
  });

  test('a step runs, asks, is answered and ends', () => {
    const start = play([{ type: 'step', id: 's1', tool: 'run_python', args: {}, thought: '' },
      { type: 'permission_request', step: 's1', id: 'p1', code: 'print(1)' }]);
    expect(start.steps[0]).toMatchObject({ status: 'running', permission: { state: 'pending', kind: 'code', can_remember: true } });
    const end = play([{ type: 'permission_decided', step: 's1', id: 'p1', state: 'approved' },
      { type: 'step_result', id: 's1', status: 'ok', result: '1' }], start);
    expect(end.steps[0]).toMatchObject({ status: 'ok', result: '1', permission: { state: 'approved' } });
  });

  test('the same notice is shown once', () => {
    const notice = { type: 'notice', message: 'older messages were folded.' };
    expect(play([notice, notice, { type: 'notice', message: 'cut short.' }]).notice).toBe('older messages were folded. cut short.');
  });

  test('an event it does not know changes nothing', () => {
    const reply = { role: 'assistant', content: 'x', streaming: true };
    expect(applyEvent(reply, { type: 'truncated' })).toBe(reply);
  });
});
