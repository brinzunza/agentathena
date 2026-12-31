// Reads a reply as the server streams it: server-sent events, one JSON object per `data:` line.
// Stops at the end of the stream, or as soon as `onEvent` returns false.

export async function readEvents(body, onEvent) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;

    // A network chunk can end mid-line; hold the unfinished tail until the rest of it arrives
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop();

    for (const line of lines) {
      if (!line.startsWith('data: ') || line.trim().length <= 6) continue;
      let event;
      try {
        event = JSON.parse(line.slice(6));
      } catch (error) {
        console.warn('unreadable event in the reply stream:', line);
        continue;
      }
      // Outside the try: an error event makes this throw, and that has to get out
      if (onEvent(event) === false) return;
    }
  }
}

// Asks a question and reports the reply's events to `onEvent`. Resolves when the reply is complete, and
// throws if it fails, ends early, or is stopped through `signal` (an AbortError).
export async function streamReply(url, question, { signal, onEvent }) {
  const response = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ content: question }),
    signal,
  });

  if (!response.ok) {
    let detail;
    try { detail = (await response.json()).detail; } catch (_) { /* no readable body */ }
    throw new Error(typeof detail === 'string' && detail ? detail : `the server returned an error (${response.status})`);
  }

  let completed = false;
  await readEvents(response.body, (event) => {
    if (event.type === 'error') throw Object.assign(new Error(event.message), { errorCode: event.code });
    onEvent(event);
    completed = event.type === 'complete';
    return !completed;
  });
  if (!completed) throw new Error('the response ended before it finished. please try again.');
}
