import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import axios from 'axios';
import { API_BASE } from '../api';
import { UploadInterrupted, isAbort, uploadFiles } from '../uploader';
import { controlJob, createUploadApi, sha256Hex, waitForOnline } from '../uploadApi';
import {
  UPLOADING, INTERRUPTED, PAUSED, CONVERTING, COMPLETED, ERROR, CANCELLED, pollFailureOutcome,
} from '../uploadStatus';

const POLL_MS = 500;
const POLL_PAUSED_MS = 3000;     // only another tab could resume it without this page knowing
const SHOW_DONE_MS = 3000;       // how long a finished upload stays in the queue
const SHOW_FAILED_MS = 5000;

const NONE = [];
const sameFile = (a, b) => a.name === b.name && a.size === b.size && a.lastModified === b.lastModified;
const newJobId = () => `job-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;

/**
 * Everything about getting PDFs into chats: sending them in pieces that can be resumed, following the
 * server while it indexes them, pausing and cancelling either, and the uploads a closed tab left unfinished.
 *
 * Uploads belong to a chat and carry on when another one is opened; `queue` and `unfinished` are the
 * open chat's (`chatId`). `onNote(chatId, role, text)` is told what the user should read in the chat, and
 * `onIndexed(chatId)` when its documents have changed.
 */
export function useUploads({ chatId, onNote, onIndexed }) {
  const [queues, setQueues] = useState({});
  const [unfinishedByChat, setUnfinishedByChat] = useState({});

  // Files on their way to the server, by job: { chatId, files, controller, uploadIds, running, paused, cancelled, again }.
  // The files stay here so that an interrupted or paused upload can resume.
  const jobs = useRef({});
  // Processing jobs being followed, by the server's id: { chatId, timer, failures, turn, take, askIn }
  const polls = useRef({});
  const callbacks = useRef({});
  callbacks.current = { onNote, onIndexed };

  const changeQueue = useCallback((chat, change) => {
    setQueues((all) => ({ ...all, [chat]: change(all[chat] || NONE) }));
  }, []);
  const patchRow = useCallback((chat, id, changes) => {
    changeQueue(chat, (rows) => rows.map((row) => (row.uploadId === id ? { ...row, ...changes } : row)));
  }, [changeQueue]);
  const dropRow = useCallback((chat, id) => {
    changeQueue(chat, (rows) => rows.filter((row) => row.uploadId !== id));
  }, [changeQueue]);

  // Uploads the server is holding part of (a closed tab, a crash), so they can be continued
  const refreshUnfinished = useCallback(async (chat) => {
    if (!chat) return;
    try {
      const list = await createUploadApi(API_BASE, chat).listUnfinished();
      setUnfinishedByChat((all) => ({ ...all, [chat]: list }));
    } catch (error) {
      console.error('failed to list unfinished uploads:', error);
    }
  }, []);

  useEffect(() => { refreshUnfinished(chatId); }, [chatId, refreshUnfinished]);

  // Follows a processing job until it ends. One question at a time: the next is asked only once the last
  // was answered, so a slow server isn't piled on and an old answer can't overwrite a newer one.
  // `announce` is false for a job this page didn't start, whose success is said by the page that did.
  const follow = useCallback((chat, id, { announce = true } = {}) => {
    const poll = { chatId: chat, timer: null, failures: 0, turn: 0 };
    polls.current[id] = poll;
    const stop = (showFor) => {
      delete polls.current[id];
      clearTimeout(poll.timer);
      if (showFor) setTimeout(() => dropRow(chat, id), showFor);
      else dropRow(chat, id);
    };

    // What the server says about the job. Returns whether there is more to come.
    poll.take = (data) => {
      patchRow(chat, id, {
        progress: data.progress,
        status: data.status,
        message: data.message,
        currentFile: data.current_file,
        totalFiles: data.total_files,
        processedFiles: data.processed_files,
        files: data.files,
        stopping: data.stopping,
        stoppable: data.stoppable,
      });
      if (data.status === COMPLETED) {
        stop(SHOW_DONE_MS);
        if (announce) {
          callbacks.current.onNote(chat, 'system',
            `Successfully processed ${data.total_files} document${data.total_files === 1 ? '' : 's'}`);
        }
      } else if (data.status === ERROR) {
        stop(SHOW_FAILED_MS);
        callbacks.current.onNote(chat, 'error', `upload failed: ${data.message}`);
      } else if (data.status === CANCELLED) {
        stop(0);
      } else {
        return true;
      }
      callbacks.current.onIndexed(chat);
      return false;
    };

    // Asks again after `ms`, and makes any question still unanswered count for nothing
    poll.askIn = (ms) => {
      clearTimeout(poll.timer);
      poll.turn += 1;
      poll.timer = setTimeout(ask, ms);
    };

    const ask = async () => {
      const turn = poll.turn;
      const outdated = () => polls.current[id] !== poll || poll.turn !== turn;
      let wait = POLL_MS;
      try {
        const { data } = await axios.get(`${API_BASE}/documents/upload/status/${id}`);
        if (outdated()) return;
        poll.failures = 0;
        if (!poll.take(data)) return;
        if (data.status === PAUSED) wait = POLL_PAUSED_MS;
      } catch (error) {
        if (outdated()) return;
        console.error('failed to check on an upload:', error);
        poll.failures += 1;
        const { giveUp, message } = pollFailureOutcome(error, poll.failures);
        if (giveUp) {
          stop(SHOW_DONE_MS);
          callbacks.current.onNote(chat, 'error', message);     // a row that just vanished would look like success
          return;
        }
      }
      poll.askIn(wait);
    };
    ask();
  }, [dropRow, patchRow]);

  // Uploads the server is still working on, or has paused, that this page doesn't know of: it was reloaded,
  // or they were started in another tab
  const findProcessing = useCallback(async (chat) => {
    if (!chat) return;
    try {
      const found = await createUploadApi(API_BASE, chat).listProcessing();
      found.filter((job) => !polls.current[job.upload_id]).forEach((job) => {
        changeQueue(chat, (rows) => [...rows.filter((row) => row.uploadId !== job.upload_id),
          { uploadId: job.upload_id, processing: true, error: null }]);
        follow(chat, job.upload_id, { announce: false });
        polls.current[job.upload_id].take(job);
      });
    } catch (error) {
      console.error('failed to look for uploads being processed:', error);
    }
  }, [changeQueue, follow]);

  useEffect(() => { findProcessing(chatId); }, [chatId, findProcessing]);

  // Pauses, resumes or cancels a job on the server, and shows at once what became of it
  const control = useCallback(async (id, action) => {
    const poll = polls.current[id];
    if (!poll) return;
    if (action !== 'resume') patchRow(poll.chatId, id, { stopping: action });
    try {
      const data = await controlJob(API_BASE, id, action);
      if (polls.current[id] === poll && poll.take(data)) poll.askIn(POLL_MS);
    } catch (error) {
      if (polls.current[id] !== poll) return;
      patchRow(poll.chatId, id, { stopping: null });
      // A job the server doesn't know any more is explained by the next question about it
      if (error.status !== 404) callbacks.current.onNote(poll.chatId, 'error', `couldn't ${action} the upload: ${error.message}`);
      poll.askIn(0);
    }
  }, [patchRow]);

  // Sends a job's files, then hands them to the server to process. Safe to call again on the same job:
  // whatever the server already holds is not sent twice, which is what "resume" is.
  const run = useCallback(async (jobId) => {
    const job = jobs.current[jobId];
    if (!job) return;
    job.paused = false;
    if (job.running) {
      job.again = job.controller.signal.aborted;      // resumed before the last run had finished stopping
      return;
    }
    job.running = true;
    job.again = false;
    const controller = new AbortController();
    job.controller = controller;
    const chat = job.chatId;
    const api = createUploadApi(API_BASE, chat);
    const patch = (changes) => patchRow(chat, jobId, changes);
    let percent = 0;
    patch({ status: UPLOADING, message: 'uploading', error: null });

    try {
      const uploadIds = await uploadFiles(job.files, {
        api,
        signal: controller.signal,
        hashChunk: sha256Hex,
        waitForOnline,
        onSession: (id) => {
          job.uploadIds.add(id);
          if (job.cancelled) api.abort(id).catch(() => {});       // it was being opened when the user cancelled
        },
        onRetry: ({ attempt, retries }) => {
          if (!controller.signal.aborted) patch({ message: `connection problem. retrying (${attempt}/${retries})...` });
        },
        onProgress: (p) => {
          if (controller.signal.aborted) return;
          percent = p.total ? Math.floor((p.loaded * 100) / p.total) : 0;
          patch({
            status: UPLOADING,
            progress: percent,
            bytesLoaded: p.loaded,
            bytesTotal: p.total,
            fileName: p.fileName,
            fileIndex: p.fileIndex,
            fileCount: p.fileCount,
            message: p.resumedFrom > 0 && p.loaded === p.resumedFrom ? `resuming from ${percent}%` : 'uploading',
          });
        },
      });

      // Every byte is stored. From here the server does the work (conversion, indexing).
      const { upload_id: processingId } = await api.process(uploadIds);
      if (job.cancelled) {          // while the server was taking the files over
        await controlJob(API_BASE, processingId, 'cancel').catch(() => {});
        return;
      }
      if (job.forgotten) return;
      delete jobs.current[jobId];
      if (polls.current[processingId]) {
        dropRow(chat, jobId);       // the chat was opened again at that very moment, and found it already
      } else {
        patch({
          uploadId: processingId, processing: true, status: CONVERTING, progress: 0, message: 'queued for processing',
          currentFile: null, processedFiles: 0, stopping: null, stoppable: true,
        });
        follow(chat, processingId);
      }
      if (job.paused) control(processingId, 'pause');
      refreshUnfinished(chat);
    } catch (error) {
      if (isAbort(error) || jobs.current[jobId] !== job) return;

      // A connection that never came back, an upload the server lost track of, or a chat that is busy with
      // other documents: what was sent is still there, so it can be resumed
      if (error instanceof UploadInterrupted || [404, 409, undefined].includes(error.status)) {
        patch({ status: INTERRUPTED, message: `upload interrupted at ${percent}%`, error: error.message });
        return;
      }

      // The server refused the file (not a PDF, too big...): nothing to resume
      delete jobs.current[jobId];
      dropRow(chat, jobId);
      callbacks.current.onNote(chat, 'error', `upload failed: ${error.message}`);
      await Promise.all([...job.uploadIds].map((id) => api.abort(id).catch(() => {})));
      refreshUnfinished(chat);
    } finally {
      job.running = false;
      if (job.again && jobs.current[jobId] === job) run(jobId);
    }
  }, [control, dropRow, follow, patchRow, refreshUnfinished]);

  const upload = useCallback((files) => {
    if (!chatId || !files || files.length === 0) return;
    const all = Array.from(files);
    const pdfs = all.filter((file) => file.name.toLowerCase().endsWith('.pdf'));
    const skipped = all.filter((file) => !pdfs.includes(file)).map((file) => file.name);
    if (skipped.length > 0) callbacks.current.onNote(chatId, 'error', `only pdf files can be uploaded: ${skipped.join(', ')}`);

    // The same file dropped twice while it's still going up would be two writers on one upload
    const going = Object.values(jobs.current).filter((job) => job.chatId === chatId).flatMap((job) => job.files);
    const fresh = pdfs.filter((file) => !going.some((other) => sameFile(other, file)));
    if (fresh.length === 0) return;

    const jobId = newJobId();
    jobs.current[jobId] = { chatId, files: fresh, controller: null, uploadIds: new Set(), running: false };
    changeQueue(chatId, (rows) => [...rows, {
      uploadId: jobId,
      progress: 0,
      status: UPLOADING,
      message: 'uploading',
      currentFile: null,
      totalFiles: fresh.length,
      processedFiles: 0,
      fileName: fresh[0].name,
      fileIndex: 0,
      fileCount: fresh.length,
      bytesLoaded: 0,
      bytesTotal: fresh.reduce((sum, file) => sum + file.size, 0),
      error: null,
    }]);
    run(jobId);
  }, [chatId, changeQueue, run]);

  // Stops an upload where it is. Nothing is lost: what was sent, or worked out by the server, is kept
  const pause = useCallback((id) => {
    const job = jobs.current[id];
    if (!job) { control(id, 'pause'); return; }
    job.paused = true;
    job.again = false;
    job.controller?.abort();
    patchRow(job.chatId, id, { status: PAUSED, message: 'paused', error: null });
  }, [control, patchRow]);

  const resume = useCallback((id) => {
    if (jobs.current[id]) run(id);
    else control(id, 'resume');
  }, [control, run]);

  // Stops an upload and throws away what the server has of it
  const cancel = useCallback(async (id) => {
    const job = jobs.current[id];
    if (!job) { control(id, 'cancel'); return; }
    delete jobs.current[id];
    job.cancelled = true;
    job.controller?.abort();
    dropRow(job.chatId, id);
    const api = createUploadApi(API_BASE, job.chatId);
    await Promise.all([...job.uploadIds].map((uploadId) => api.abort(uploadId).catch(() => {})));
    refreshUnfinished(job.chatId);
  }, [control, dropRow, refreshUnfinished]);

  const discard = useCallback(async (uploadId) => {
    try {
      await createUploadApi(API_BASE, chatId).abort(uploadId);
    } catch (error) {
      console.error('failed to discard the upload:', error);
    }
    refreshUnfinished(chatId);
  }, [chatId, refreshUnfinished]);

  // Stops everything for a chat that no longer exists, or for every chat when none is given
  const stopAll = useCallback((chat) => {
    Object.entries(jobs.current).forEach(([id, job]) => {
      if (chat && job.chatId !== chat) return;
      job.forgotten = true;
      delete jobs.current[id];
      job.controller?.abort();
    });
    Object.entries(polls.current).forEach(([id, poll]) => {
      if (chat && poll.chatId !== chat) return;
      clearTimeout(poll.timer);
      delete polls.current[id];
    });
  }, []);

  const forget = useCallback((chat) => {
    stopAll(chat);
    const without = ({ [chat]: _gone, ...rest }) => rest;
    setQueues(without);
    setUnfinishedByChat(without);
  }, [stopAll]);

  useEffect(() => () => stopAll(), [stopAll]);

  // Unfinished uploads the user can continue, minus the ones this page is already handling
  const queue = queues[chatId] || NONE;
  const held = unfinishedByChat[chatId] || NONE;
  const unfinished = useMemo(() => {
    const mine = new Set(Object.values(jobs.current).filter((job) => job.chatId === chatId).flatMap((job) => [...job.uploadIds]));
    return held.filter((item) => !mine.has(item.upload_id));
  }, [held, chatId, queue]); // eslint-disable-line react-hooks/exhaustive-deps

  return { queue, unfinished, upload, pause, resume, cancel, discard, forget };
}
