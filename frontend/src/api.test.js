import { detailText, readApiError, reasonOf } from './api';

const refused = (detail) => ({ message: 'Request failed with status code 409', response: { data: { detail } } });

describe('reading what the server says about a failure', () => {
  test('every shape a reason comes in becomes text', () => {
    expect(detailText('that name is taken')).toBe('that name is taken');
    expect(detailText({ message: 'the key was refused', code: 'auth' })).toBe('the key was refused');
    expect(detailText([{ field: 'top_k', message: 'at most 30' }, { message: 'unknown' }])).toBe('top_k: at most 30; unknown');
    expect(detailText([{ loc: ['body', 'name'], msg: 'field required' }])).toBe('field required');
    expect(detailText(undefined)).toBe('');
  });

  test('a lost connection is explained rather than quoted', () => {
    expect(readApiError(new TypeError('Failed to fetch')).code).toBe('unreachable');
    expect(readApiError(new Error('Network Error')).message).toMatch(/make sure the backend is running/);
  });

  test('the error code comes from the reply, or from an error in the stream', () => {
    expect(readApiError(refused({ message: 'no key', code: 'auth' }))).toEqual({ message: 'no key', code: 'auth' });
    expect(readApiError(Object.assign(new Error('no key'), { errorCode: 'auth' }))).toEqual({ message: 'no key', code: 'auth' });
    expect(readApiError(refused('busy'))).toEqual({ message: 'busy', code: undefined });
  });

  test('a fallback is used when the server gave no reason', () => {
    expect(reasonOf(new Error('Network Error'), 'failed to delete')).toBe('failed to delete');
    expect(reasonOf(refused('busy'), 'failed to delete')).toBe('busy');
  });
});
