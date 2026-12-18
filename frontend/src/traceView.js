// How a trace (backend app/turn_trace.py and the "trace" of a search in app/retrieval.py) reads on screen.
// Plain data in, plain data out; components/TurnTrace.js and components/RetrievalTrace.js only lay it out.

const MODE_LABELS = { similarity: 'similarity', mmr: 'MMR', keyword: 'keyword (BM25)', hybrid: 'hybrid' };

export const formatMs = (ms) => {
  if (ms === null || ms === undefined) return '–';
  if (ms >= 10000) return `${(ms / 1000).toFixed(0)} s`;
  if (ms >= 1000) return `${(ms / 1000).toFixed(1)} s`;
  return `${Math.round(ms)} ms`;
};

export const formatCount = (n) => (n >= 10000 ? `${(n / 1000).toFixed(0)}k` : n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n));

const score = (value, digits) => (value === null || value === undefined ? '' : Number(value).toFixed(digits));

// "hybrid: 4 of 31 passages kept from 212 chunks"
export function retrievalHeadline(trace) {
  const mode = MODE_LABELS[trace.mode] || trace.mode;
  const kept = `${trace.kept} of ${trace.considered} considered`;
  const fused = trace.lists_fused ? `, ${trace.lists_fused} result lists fused` : '';
  const calls = (trace.model_calls || []).length;
  const models = calls ? `, ${calls} model ${calls === 1 ? 'call' : 'calls'}` : '';
  return `${mode}: ${kept} from ${trace.chunks_indexed} chunks${fused}${models}`;
}

// The backend already says it in words: "similarity 0.31 is below the minimum 0.40"
export const dropReason = (reason) => reason || '';

// The model calls a search made (rewrite, rerank…): "rerank 840 ms", or what went wrong with it
export function searchModelCalls(trace) {
  return (trace.model_calls || []).map((c, i) => ({
    key: i, text: `${c.kind} ${formatMs(c.ms)}`, error: c.error ? `${c.kind} failed, so it was skipped: ${c.error}` : '',
  }));
}

// The rows of a search table: kept ones first, in rank order, then what was dropped and why
export function candidateRows(trace) {
  return (trace.candidates || []).map((c, i) => ({
    key: `${c.file}:${c.start}:${i}`,
    kept: c.rank !== null && c.rank !== undefined,
    rank: c.rank,
    where: c.start === null || c.start === undefined ? c.file : `${c.file} · ${c.start}–${c.end}`,
    vector: score(c.vector, 3),
    keyword: score(c.keyword, 2),
    fused: score(c.fused, 4),
    preview: c.preview || '',
    why: dropReason(c.dropped),
  }));
}

// Time spent in each stage of a search: "embedding 31 ms · keyword 4 ms · total 52 ms"
export function timingRows(trace) {
  const timings = trace.timings_ms || {};
  const parts = Object.entries(timings).filter(([name]) => name !== 'total').map(([name, ms]) => `${name.replace(/_/g, ' ')} ${formatMs(ms)}`);
  if (timings.total !== undefined) parts.push(`total ${formatMs(timings.total)}`);
  return parts.join(' · ');
}

// The one line under a reply: model, calls, tokens, time
export function turnSummary(trace) {
  if (!trace) return '';
  const parts = [];
  if (trace.model && trace.model.model) parts.push(trace.model.model);
  else if (trace.model && trace.model.provider) parts.push(trace.model.provider);
  const calls = (trace.model_calls || []).length;
  if (calls) parts.push(`${calls} model ${calls === 1 ? 'call' : 'calls'}`);
  const tools = (trace.tools || []).length;
  if (tools) parts.push(`${tools} tool ${tools === 1 ? 'call' : 'calls'}`);
  const searches = (trace.retrievals || []).length;
  if (searches) parts.push(`${searches} ${searches === 1 ? 'search' : 'searches'}`);
  if (trace.tokens) parts.push(`${formatCount(trace.tokens.input)} in · ${formatCount(trace.tokens.output)} out`);
  if (trace.total_ms !== undefined) parts.push(formatMs(trace.total_ms));
  return parts.join(' · ');
}

// The sampling settings that were actually sent, as "temperature 0.7 · seed 7"
export function sentParams(trace) {
  const params = (trace && trace.model && trace.model.params) || {};
  const names = { temperature: 'temperature', top_p: 'top_p', seed: 'seed', stop: 'stop', max_tokens: 'max tokens', num_ctx: 'context', num_predict: 'max tokens' };
  return Object.entries(params).filter(([key]) => names[key]).map(([key, value]) => `${names[key]} ${Array.isArray(value) ? JSON.stringify(value) : value}`);
}

export function toolRows(trace) {
  return ((trace && trace.tools) || []).map((t, i) => ({
    key: `${t.step}:${i}`, step: t.step, tool: t.tool, status: t.status, time: formatMs(t.ms), size: `${formatCount(t.chars)} chars`,
  }));
}

export function modelCallRows(trace) {
  return ((trace && trace.model_calls) || []).map((c, i) => ({
    key: i,
    n: i + 1,
    time: formatMs(c.ms),
    tokens: c.input_tokens !== undefined || c.output_tokens !== undefined ? `${formatCount(c.input_tokens || 0)} in · ${formatCount(c.output_tokens || 0)} out` : '',
    stop: c.stop || '',
    tools: c.tools ? 'tools on' : 'no tools',
    provider: c.provider || '',
  }));
}

// What differs from the defaults, one entry per setting: "temperature = 0.7"
export function changedRows(trace) {
  return Object.entries((trace && trace.changed) || {}).map(([key, value]) => ({
    key, value: Array.isArray(value) ? value.join(', ') || 'none' : typeof value === 'object' && value !== null ? JSON.stringify(value) : String(value),
  }));
}
