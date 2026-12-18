import {
  candidateRows, changedRows, searchModelCalls, formatCount, formatMs, modelCallRows, retrievalHeadline, sentParams, timingRows, toolRows, turnSummary,
} from './traceView';

describe('numbers', () => {
  test('times read at the right scale', () => {
    expect(formatMs(12.4)).toBe('12 ms');
    expect(formatMs(1500)).toBe('1.5 s');
    expect(formatMs(12000)).toBe('12 s');
    expect(formatMs(null)).toBe('–');
    expect(formatMs(undefined)).toBe('–');
  });
  test('counts are shortened past a thousand', () => {
    expect(formatCount(950)).toBe('950');
    expect(formatCount(1200)).toBe('1.2k');
    expect(formatCount(15000)).toBe('15k');
  });
});

describe('a search', () => {
  const trace = {
    mode: 'hybrid', kept: 2, considered: 9, chunks_indexed: 120, lists_fused: 2, model_calls: [{ kind: 'rerank', ms: 840 }],
    timings_ms: { embed: 31.2, keyword: 4, total: 52 },
    candidates: [
      { rank: 1, file: 'policy', start: 0, end: 300, vector: 0.8123, keyword: 3.4567, fused: 0.0328, preview: 'Refunds…' },
      { rank: null, file: 'faq', start: 40, end: 90, vector: 0.2, keyword: null, fused: null, dropped: 'outside the best 2' },
      { rank: null, file: 'faq', start: null, end: null },
    ],
  };
  test('the headline says what happened', () => {
    expect(retrievalHeadline(trace)).toBe('hybrid: 2 of 9 considered from 120 chunks, 2 result lists fused, 1 model call');
    expect(retrievalHeadline({ mode: 'mmr', kept: 1, considered: 4, chunks_indexed: 4 })).toBe('MMR: 1 of 4 considered from 4 chunks');
  });
  test('kept and dropped passages become rows', () => {
    const rows = candidateRows(trace);
    expect(rows[0]).toMatchObject({ kept: true, rank: 1, where: 'policy · 0–300', vector: '0.812', keyword: '3.46', fused: '0.0328', preview: 'Refunds…', why: '' });
    expect(rows[1]).toMatchObject({ kept: false, where: 'faq · 40–90', vector: '0.200', keyword: '', fused: '', why: 'outside the best 2' });
    expect(rows[2].where).toBe('faq');
    expect(new Set(rows.map((r) => r.key)).size).toBe(3);
    expect(candidateRows({})).toEqual([]);
  });
  test('model calls a search made, and the ones that failed', () => {
    expect(searchModelCalls(trace)).toEqual([{ key: 0, text: 'rerank 840 ms', error: '' }]);
    expect(searchModelCalls({ model_calls: [{ kind: 'rewrite', ms: 5, error: 'timeout' }] })[0].error).toBe('rewrite failed, so it was skipped: timeout');
    expect(searchModelCalls({})).toEqual([]);
    expect(retrievalHeadline({ mode: 'similarity', kept: 1, considered: 1, chunks_indexed: 1, model_calls: [] })).toBe('similarity: 1 of 1 considered from 1 chunks');
  });
  test('timings list each stage, then the total', () => {
    expect(timingRows(trace)).toBe('embed 31 ms · keyword 4 ms · total 52 ms');
    expect(timingRows({})).toBe('');
  });
});

describe('a reply', () => {
  const trace = {
    total_ms: 3400, steps: 2,
    model: { provider: 'ollama', model: 'qwen3:8b', params: { temperature: 0.7, top_p: 0.9, seed: 7, stop: ['END'], max_tokens: 800, other: 1 } },
    model_calls: [{ ms: 900, tools: true, input_tokens: 1200, output_tokens: 40, stop: 'stop' }, { ms: 1800, tools: false }],
    tools: [{ step: 1, tool: 'search_documents', status: 'ok', ms: 120, chars: 5400 }, { step: 2, tool: 'nope', status: 'error', ms: null, chars: 30 }],
    retrievals: [{}], tokens: { input: 1200, output: 40 },
    changed: { llm_temperature: 0.7, tools_disabled: ['calculator'], tools_permissions: { run_python: 'ask' }, retrieval_top_k: 8 },
  };
  test('the summary line', () => {
    expect(turnSummary(trace)).toBe('qwen3:8b · 2 model calls · 2 tool calls · 1 search · 1.2k in · 40 out · 3.4 s');
    expect(turnSummary(null)).toBe('');
    expect(turnSummary({ model: { provider: 'openai', model: '' }, model_calls: [{}], total_ms: 800 })).toBe('openai · 1 model call · 800 ms');
  });
  test('the sampling that was sent', () => {
    expect(sentParams(trace)).toEqual(['temperature 0.7', 'top_p 0.9', 'seed 7', 'stop ["END"]', 'max tokens 800']);
    expect(sentParams({})).toEqual([]);
  });
  test('tool and model-call rows', () => {
    expect(toolRows(trace)[0]).toMatchObject({ tool: 'search_documents', time: '120 ms', size: '5.4k chars', status: 'ok' });
    expect(toolRows(trace)[1].time).toBe('–');
    expect(modelCallRows(trace)[0]).toMatchObject({ n: 1, time: '900 ms', tokens: '1.2k in · 40 out', stop: 'stop', tools: 'tools on' });
    expect(modelCallRows(trace)[1]).toMatchObject({ n: 2, tokens: '', tools: 'no tools' });
    expect(toolRows(null)).toEqual([]);
  });
  test('what differed from the defaults', () => {
    expect(changedRows(trace)).toEqual([
      { key: 'llm_temperature', value: '0.7' }, { key: 'tools_disabled', value: 'calculator' },
      { key: 'tools_permissions', value: '{"run_python":"ask"}' }, { key: 'retrieval_top_k', value: '8' },
    ]);
    expect(changedRows({ changed: { tools_disabled: [] } })).toEqual([{ key: 'tools_disabled', value: 'none' }]);
  });
});
