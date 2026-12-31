// Changes to a chat's message list, as functions from one list to the next.
//
// The reply being written is found by its `streaming` mark rather than taken to be the last message: an
// upload can finish and add its note while a reply is still coming in.

import { applyStepResult, settleStep } from './steps';

export function findStreaming(messages) {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (messages[i].role === 'assistant' && messages[i].streaming) return i;
  }
  return -1;
}

export const isStreaming = (messages) => findStreaming(messages) !== -1;

const replaceAt = (messages, index, message) => messages.map((m, i) => (i === index ? message : m));

// Changes the reply being written; `patch` is the fields to set, or a function from the reply to the new one
export function patchReply(messages, patch) {
  const at = findStreaming(messages);
  if (at === -1) return messages;
  const reply = messages[at];
  return replaceAt(messages, at, typeof patch === 'function' ? patch(reply) : { ...reply, ...patch });
}

// Steps still marked in-progress when a reply ends never finished (cancelled, or the page was left): they are
// stopped, so they don't look as if they were working forever.
export function settleMessage({ streaming, turn, ...message }) {
  return message.steps ? { ...message, steps: message.steps.map(settleStep) } : message;
}

// The reply is over, as it stands
export const settleReply = (messages, patch = {}) => (
  patchReply(messages, (reply) => ({ ...settleMessage(reply), ...patch }))
);

// The reply failed: an error takes the place of its bubble
export function failReply(messages, error) {
  const at = findStreaming(messages);
  return at === -1 ? [...messages, error] : replaceAt(messages, at, error);
}

// What gets saved: nothing half-done, so a reload never resumes into a bubble nobody is writing
export const forSaving = (messages) => messages.map(settleMessage);

// Changes the step with this id, wherever it is
export const patchStep = (message, stepId, patch) => ({
  ...message,
  steps: (message.steps || []).map((step) => (step.id === stepId ? patch(step) : step)),
});

const joinNotice = (current, added) => (
  !current ? added : current.includes(added) ? current : `${current} ${added}`
);

// Folds one event of the reply stream into the reply. The server does the same to the copy it saves
// (TurnRecorder in app/turns.py), so what is saved is what was watched.
export function applyEvent(reply, event) {
  switch (event.type) {
    case 'chunk':
      return event.content ? { ...reply, content: reply.content + event.content } : reply;
    case 'reset':       // what streamed so far was the agent thinking aloud before using a tool, not the answer
      return { ...reply, content: '' };
    case 'step': {
      const step = { id: event.id, tool: event.tool, args: event.args, thought: event.thought, status: 'running' };
      return { ...reply, steps: [...(reply.steps || []), step] };
    }
    case 'step_result':
      return patchStep(reply, event.id, (step) => applyStepResult(step, event));
    case 'permission_request':
      return patchStep(reply, event.step, (step) => ({
        ...step,
        permission: {
          id: event.id, code: event.code, kind: event.kind || 'code', state: 'pending', can_remember: event.can_remember !== false,
        },
      }));
    case 'permission_decided':      // as the server recorded it; the page sets its own state when you click
      return patchStep(reply, event.step, (step) => (
        step.permission?.id === event.id ? { ...step, permission: { ...step.permission, state: event.state } } : step
      ));
    case 'files':       // every event carries the whole list so far
      return { ...reply, files: event.files };
    case 'trace':       // how the reply was made, shown under it (components/TurnTrace.js)
      return { ...reply, trace: event.trace };
    case 'notice':
      return { ...reply, notice: joinNotice(reply.notice, event.message) };
    case 'sources':
      return event.content ? { ...reply, sources: event.content } : reply;
    default:
      return reply;
  }
}
