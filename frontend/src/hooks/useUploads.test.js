import { act, renderHook, waitFor } from '@testing-library/react';
import axios from 'axios';
import { useUploads } from './useUploads';
import { uploadFiles } from '../uploader';
import { controlJob, createUploadApi } from '../uploadApi';

jest.mock('axios', () => ({ __esModule: true, default: { get: jest.fn() } }));
jest.mock('../uploader', () => ({ ...jest.requireActual('../uploader'), uploadFiles: jest.fn() }));
jest.mock('../uploadApi', () => ({ ...jest.requireActual('../uploadApi'), createUploadApi: jest.fn(), controlJob: jest.fn() }));

const pdf = (name) => new File(['%PDF'], name, { lastModified: 1 });
const job = (status, extra = {}) => ({ data: { status, progress: 50, message: status, total_files: 1, processed_files: 0, ...extra } });
let api;
let onNote;
let onIndexed;

beforeEach(() => {
  jest.resetAllMocks();
  jest.useFakeTimers();
  jest.spyOn(console, 'error').mockImplementation(() => {});
  api = { listUnfinished: jest.fn(async () => []), listProcessing: jest.fn(async () => []), process: jest.fn(async () => ({ upload_id: 'p1' })), abort: jest.fn(async () => {}) };
  createUploadApi.mockReturnValue(api);
  uploadFiles.mockResolvedValue(['u1']);
  onNote = jest.fn();
  onIndexed = jest.fn();
});
afterEach(() => { jest.useRealTimers(); });

const start = async () => {
  const view = renderHook(() => useUploads({ chatId: 'c', onNote, onIndexed }));
  await waitFor(() => expect(api.listUnfinished).toHaveBeenCalled());
  return view;
};
const tick = (ms) => act(async () => { jest.advanceTimersByTime(ms); });

test('an upload is followed until it is indexed, then leaves the queue', async () => {
  axios.get.mockResolvedValueOnce(job('indexing')).mockResolvedValueOnce(job('completed'));
  const { result } = await start();
  await act(async () => { result.current.upload([pdf('a.pdf')]); });
  await waitFor(() => expect(result.current.queue[0].status).toBe('indexing'));
  await tick(500);
  expect(onNote).toHaveBeenCalledWith('c', 'system', 'Successfully processed 1 document');
  expect(onIndexed).toHaveBeenCalledWith('c');
  await tick(3000);
  expect(result.current.queue).toEqual([]);
  expect(axios.get).toHaveBeenCalledTimes(2);
});

test('a slow answer is waited for: no second question is asked meanwhile', async () => {
  let answer;
  axios.get.mockReturnValueOnce(new Promise((resolve) => { answer = resolve; })).mockResolvedValue(job('completed'));
  const { result } = await start();
  await act(async () => { result.current.upload([pdf('a.pdf')]); });
  await tick(5000);
  expect(axios.get).toHaveBeenCalledTimes(1);
  await act(async () => { answer(job('indexing')); });
  await tick(500);
  expect(onNote).toHaveBeenCalledTimes(1);
});

test('files that are not PDFs are refused by name, and the same file is not sent twice at once', async () => {
  uploadFiles.mockReturnValue(new Promise(() => {}));
  const { result } = await start();
  await act(async () => { result.current.upload([pdf('a.pdf'), pdf('notes.txt')]); });
  await act(async () => { result.current.upload([pdf('a.pdf')]); });
  expect(onNote).toHaveBeenCalledWith('c', 'error', 'only pdf files can be uploaded: notes.txt');
  expect(result.current.queue).toHaveLength(1);
});

test('a chat that is busy leaves the upload to be resumed; resuming twice runs once', async () => {
  api.process.mockRejectedValueOnce(Object.assign(new Error('still being processed'), { status: 409 }));
  axios.get.mockResolvedValue(job('indexing'));
  const { result } = await start();
  await act(async () => { result.current.upload([pdf('a.pdf')]); });
  expect(result.current.queue[0]).toMatchObject({ status: 'interrupted', error: 'still being processed' });
  const id = result.current.queue[0].uploadId;
  await act(async () => { result.current.resume(id); result.current.resume(id); });
  expect(uploadFiles).toHaveBeenCalledTimes(2);
  expect(result.current.queue[0].status).toBe('indexing');
});

test('forgetting a chat stops asking about its uploads and says nothing more', async () => {
  axios.get.mockResolvedValue(job('indexing'));
  const { result } = await start();
  await act(async () => { result.current.upload([pdf('a.pdf')]); });
  const asked = axios.get.mock.calls.length;
  act(() => { result.current.forget('c'); });
  await tick(5000);
  expect(axios.get).toHaveBeenCalledTimes(asked);
  expect(result.current.queue).toEqual([]);
  expect(onNote).not.toHaveBeenCalled();
});

// An upload that goes on until it is aborted, like the real one
const sending = () => {
  const runs = [];
  uploadFiles.mockImplementation((files, options) => new Promise((resolve, reject) => {
    runs.push({ options, resolve });
    options.signal.addEventListener('abort', () => reject(Object.assign(new Error('stopped'), { name: 'AbortError' })));
  }));
  return runs;
};
const state = (status, extra = {}) => ({ ...job(status, extra).data, stopping: null, stoppable: true });

describe('while the files are being sent', () => {
  test('pausing keeps what was sent, and resuming sends the same files again from there', async () => {
    const runs = sending();
    const { result } = await start();
    await act(async () => { result.current.upload([pdf('a.pdf')]); });
    act(() => { runs[0].options.onSession('u1'); runs[0].options.onProgress({ loaded: 50, total: 100, fileName: 'a.pdf' }); });
    const id = result.current.queue[0].uploadId;
    await act(async () => { result.current.pause(id); });
    act(() => { runs[0].options.onProgress({ loaded: 60, total: 100 }); });      // a late answer doesn't un-pause it
    expect(result.current.queue[0]).toMatchObject({ status: 'paused', progress: 50 });
    expect(api.abort).not.toHaveBeenCalled();
    axios.get.mockResolvedValue(job('indexing'));
    await act(async () => { result.current.resume(id); });
    expect(runs).toHaveLength(2);
    await act(async () => { runs[1].resolve(['u1']); });
    expect(result.current.queue[0]).toMatchObject({ status: 'indexing', processing: true });
  });

  test('pausing and resuming in one go is not lost', async () => {
    const runs = sending();
    const { result } = await start();
    await act(async () => { result.current.upload([pdf('a.pdf')]); });
    const id = result.current.queue[0].uploadId;
    await act(async () => { result.current.pause(id); result.current.resume(id); });
    expect(runs).toHaveLength(2);
    expect(result.current.queue[0].status).toBe('uploading');
  });

  test('cancelling a paused upload throws away what was sent', async () => {
    const runs = sending();
    const { result } = await start();
    await act(async () => { result.current.upload([pdf('a.pdf')]); });
    act(() => { runs[0].options.onSession('u1'); });
    const id = result.current.queue[0].uploadId;
    await act(async () => { result.current.pause(id); });
    await act(async () => { result.current.cancel(id); });
    act(() => { runs[0].options.onSession('u2'); });         // one that was just being opened
    expect(result.current.queue).toEqual([]);
    expect(api.abort.mock.calls).toEqual([['u1'], ['u2']]);
  });

  test.each([['cancel'], ['pause']])('a %s while the server takes the files over reaches the job it started', async (action) => {
    let answer;
    api.process.mockReturnValue(new Promise((resolve) => { answer = resolve; }));
    axios.get.mockResolvedValue(job('converting'));
    controlJob.mockResolvedValue(state(action === 'cancel' ? 'cancelled' : 'paused'));
    const { result } = await start();
    await act(async () => { result.current.upload([pdf('a.pdf')]); });
    await act(async () => { result.current[action](result.current.queue[0].uploadId); });
    await act(async () => { answer({ upload_id: 'p1' }); });
    expect(controlJob).toHaveBeenCalledWith(expect.anything(), 'p1', action);
    expect(result.current.queue.map((row) => row.status)).toEqual(action === 'cancel' ? [] : ['paused']);
    expect(onNote).not.toHaveBeenCalled();
  });
});

describe('while the server is processing', () => {
  const processing = async () => {
    axios.get.mockResolvedValue({ data: state('indexing') });
    const view = await start();
    await act(async () => { view.result.current.upload([pdf('a.pdf')]); });
    return view;
  };

  test('pause, resume and cancel are asked of the server and shown at once', async () => {
    const { result } = await processing();
    controlJob.mockResolvedValueOnce(state('indexing', { stopping: 'pause' }));
    axios.get.mockResolvedValue({ data: state('paused') });
    await act(async () => { result.current.pause('p1'); });
    expect(result.current.queue[0].status).toBe('indexing');
    await tick(500);
    expect(result.current.queue[0].status).toBe('paused');
    const asked = axios.get.mock.calls.length;
    await tick(2500);
    expect(axios.get).toHaveBeenCalledTimes(asked);          // hardly worth asking about while paused

    controlJob.mockResolvedValueOnce(state('converting'));
    axios.get.mockResolvedValue({ data: state('indexing') });
    await act(async () => { result.current.resume('p1'); });
    await tick(500);
    expect(result.current.queue[0].status).toBe('indexing');

    controlJob.mockResolvedValueOnce(state('cancelled'));
    await act(async () => { result.current.cancel('p1'); });
    expect(result.current.queue).toEqual([]);
    expect(controlJob.mock.calls.map((call) => call[2])).toEqual(['pause', 'resume', 'cancel']);
    const after = axios.get.mock.calls.length;
    await tick(5000);
    expect(axios.get).toHaveBeenCalledTimes(after);
    expect(onNote).not.toHaveBeenCalled();
  });

  test('an answer from before the click does not undo it', async () => {
    const { result } = await processing();
    let late;
    axios.get.mockReturnValueOnce(new Promise((resolve) => { late = resolve; }));
    await tick(500);
    controlJob.mockResolvedValue(state('paused'));
    await act(async () => { result.current.pause('p1'); });
    await act(async () => { late({ data: state('indexing') }); });
    expect(result.current.queue[0].status).toBe('paused');
  });

  test('too late to stop: it says so and goes on', async () => {
    const { result } = await processing();
    controlJob.mockRejectedValue(Object.assign(new Error("it's too late to stop"), { status: 409 }));
    await act(async () => { result.current.cancel('p1'); });
    expect(onNote).toHaveBeenCalledWith('c', 'error', "couldn't cancel the upload: it's too late to stop");
    axios.get.mockResolvedValue({ data: state('completed') });
    await tick(0);
    expect(result.current.queue[0].status).toBe('completed');
  });

  test('a reloaded page finds a paused upload again and can resume it', async () => {
    api.listProcessing.mockResolvedValue([{ upload_id: 'p9', ...state('paused') }]);
    axios.get.mockResolvedValue({ data: state('paused') });
    const { result } = await start();
    await waitFor(() => expect(result.current.queue).toHaveLength(1));
    expect(result.current.queue[0]).toMatchObject({ uploadId: 'p9', status: 'paused', processing: true });
    controlJob.mockResolvedValue(state('completed'));
    await act(async () => { result.current.resume('p9'); });
    expect(onIndexed).toHaveBeenCalledWith('c');
    expect(onNote).not.toHaveBeenCalled();
  });
});
