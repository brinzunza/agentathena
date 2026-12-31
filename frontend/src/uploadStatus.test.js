import {
  UPLOADING, INTERRUPTED, CONVERTING, INDEXING, CLEANUP, COMPLETED, ERROR, PAUSED, CANCELLED, PROCESSING,
  isTransferring, isFinished, isWaiting, isWorking, pollFailureOutcome, MAX_POLL_FAILURES,
} from './uploadStatus';

describe('upload states', () => {
  test('only the server\'s three processing stages count as processing', () => {
    expect([...PROCESSING].sort()).toEqual([CLEANUP, CONVERTING, INDEXING].sort());
  });

  test('a row is about sending while uploading or interrupted, or paused before the server took over', () => {
    expect([UPLOADING, INTERRUPTED, PAUSED].every((status) => isTransferring({ status }))).toBe(true);
    expect([CONVERTING, INDEXING, CLEANUP, COMPLETED, ERROR, CANCELLED].some((status) => isTransferring({ status }))).toBe(false);
    expect(isTransferring({ status: PAUSED, processing: true })).toBe(false);
  });

  test('completed, error and cancelled are the only finished states', () => {
    expect([COMPLETED, ERROR, CANCELLED].every(isFinished)).toBe(true);
    expect([UPLOADING, INTERRUPTED, PAUSED, CONVERTING, INDEXING, CLEANUP].some(isFinished)).toBe(false);
  });

  test('an interrupted or paused upload is not working: it waits for you', () => {
    expect([INTERRUPTED, PAUSED].some(isWorking)).toBe(false);
    expect([UPLOADING, CONVERTING, INDEXING, CLEANUP].every(isWorking)).toBe(true);
    expect(isWorking(COMPLETED) || isWorking(ERROR)).toBe(false);
  });

  test('every state is exactly one of: finished, waiting for you, or working', () => {
    [UPLOADING, INTERRUPTED, PAUSED, CONVERTING, INDEXING, CLEANUP, COMPLETED, ERROR, CANCELLED].forEach((status) => {
      const kinds = [isFinished(status), isWaiting(status), isWorking(status)].filter(Boolean);
      expect(kinds).toHaveLength(1);
    });
  });
});

describe('pollFailureOutcome', () => {
  const notFound = { response: { status: 404 } };

  test('a job the server no longer knows is given up on at once, and says why', () => {
    const outcome = pollFailureOutcome(notFound, 1);
    expect(outcome.giveUp).toBe(true);
    expect(outcome.message).toMatch(/restarted/);
    expect(outcome.message).toMatch(/upload any that are missing/);
  });

  test('a dropped connection is retried, not given up on', () => {
    expect(pollFailureOutcome(new Error('Network Error'), 1)).toEqual({ giveUp: false, message: '' });
    expect(pollFailureOutcome({ response: { status: 502 } }, MAX_POLL_FAILURES - 1).giveUp).toBe(false);
  });

  test('after enough failures in a row it gives up and says processing may still finish', () => {
    const outcome = pollFailureOutcome(new Error('Network Error'), MAX_POLL_FAILURES);
    expect(outcome.giveUp).toBe(true);
    expect(outcome.message).toMatch(/may still finish/);
  });

  test('the two ways of giving up say different things', () => {
    expect(pollFailureOutcome(notFound, 1).message).not.toBe(pollFailureOutcome(new Error('x'), MAX_POLL_FAILURES).message);
  });
});
