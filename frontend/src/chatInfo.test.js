import {
  readPanelOpen, savePanelOpen, formatTokens, contextCells, contextSummary, documentTotals,
  permissionLabel, toolsOn, branchFacts, exchangeCount, modelLine,
} from './chatInfo';

const usage = (over = {}) => ({
  enabled: true, used_tokens: 1200, budget_tokens: 3000, percent: 40,
  sent_exchanges: 3, total_exchanges: 5, left_out: 2, ...over,
});

describe('contextCells', () => {
  test('older exchanges that are left out come first, then the ones that are sent', () => {
    expect(contextCells(usage()).cells).toEqual(['left', 'left', 'sent', 'sent', 'sent']);
  });

  test('a long chat shows only its latest cells and counts the rest', () => {
    const { cells, hidden } = contextCells(usage({ sent_exchanges: 4, left_out: 40 }), 10);
    expect(cells).toHaveLength(10);
    expect(hidden).toBe(34);
    expect(cells.slice(-4)).toEqual(['sent', 'sent', 'sent', 'sent']);
  });

  test('no cells when context is off or unknown', () => {
    expect(contextCells(usage({ enabled: false })).cells).toEqual([]);
    expect(contextCells(undefined).cells).toEqual([]);
  });
});

describe('contextSummary', () => {
  test('says how full the window is and flags when older exchanges are dropped', () => {
    const s = contextSummary(usage());
    expect(s.percent).toBe(40);
    expect(s.tokens).toBe('1.2k of 3.0k tokens');
    expect(s.full).toBe(true);
    expect(s.note).toBe('2 older exchanges are no longer sent to the model');
  });

  test('is quiet when everything fits', () => {
    const s = contextSummary(usage({ left_out: 0, sent_exchanges: 5 }));
    expect(s.full).toBe(false);
    expect(s.note).toBe('every exchange is sent to the model');
    expect(contextSummary(usage({ left_out: 0, total_exchanges: 0, sent_exchanges: 0 })).note).toBe('nothing remembered yet');
  });

  test('one older exchange reads in the singular, and a percent over 100 stops at 100', () => {
    expect(contextSummary(usage({ left_out: 1 })).note).toBe('1 older exchange is no longer sent to the model');
    expect(contextSummary(usage({ percent: 140 })).percent).toBe(100);
  });

  test('context switched off, or not loaded yet', () => {
    expect(contextSummary(usage({ enabled: false })).tokens).toBe('context is off');
    expect(contextSummary(null)).toBeNull();
  });
});

describe('documents, tools and branches', () => {
  test('documentTotals counts documents and chunks', () => {
    expect(documentTotals([{ chunk_count: 4 }, { chunk_count: 6 }, {}])).toEqual({ count: 3, chunks: 10 });
    expect(documentTotals(undefined)).toEqual({ count: 0, chunks: 0 });
  });

  test('modelLine says which model the chat answers with', () => {
    expect(modelLine(null, 'Claude · haiku')).toBe('Claude · haiku');
    expect(modelLine({}, 'Claude · haiku')).toBe('Claude · haiku');
    expect(modelLine({ llm_provider: 'ollama' }, 'Claude · haiku')).toBe('Ollama · its default model');
    expect(modelLine({ llm_provider: 'ollama', llm_model: 'qwen3:8b' }, 'x')).toBe('Ollama · qwen3:8b');
    expect(modelLine({ llm_model: 'gpt-4o' }, 'x')).toBe('gpt-4o');
    expect(modelLine(null, undefined)).toBe('');
  });

  test('permissionLabel explains each mode', () => {
    expect(permissionLabel('safe')).toMatch(/never runs code/);
    expect(permissionLabel('ask')).toMatch(/ask first/);
    expect(permissionLabel('bypass')).toMatch(/without asking/);
  });

  test('toolsOn follows the chat settings', () => {
    const config = { agent_enabled: true, web_search_enabled: true, permission_mode: 'ask' };
    expect(toolsOn(config)).toEqual(['documents', 'web', 'math', 'code']);
    expect(toolsOn({ ...config, web_search_enabled: false, permission_mode: 'safe' })).toEqual(['documents', 'math']);
    expect(toolsOn({ ...config, agent_enabled: false })).toEqual([]);
    expect(toolsOn(null)).toEqual([]);
  });

  test('branchFacts finds the parent and the branches', () => {
    const chats = [{ id: 'a' }, { id: 'b', parent_id: 'a' }, { id: 'c', parent_id: 'a' }, { id: 'd', parent_id: 'gone' }];
    expect(branchFacts(chats[1], chats)).toEqual({ parent: chats[0], branches: [] });
    expect(branchFacts(chats[0], chats)).toEqual({ parent: null, branches: [chats[1], chats[2]] });
    expect(branchFacts(chats[3], chats).parent).toBeNull();
    expect(branchFacts(undefined, chats)).toEqual({ parent: null, branches: [] });
  });

  test('exchangeCount counts what the user asked', () => {
    expect(exchangeCount([{ role: 'user' }, { role: 'assistant' }, { role: 'user' }, { role: 'error' }])).toBe(2);
  });

  test('formatTokens', () => {
    expect(formatTokens(950)).toBe('950');
    expect(formatTokens(3000)).toBe('3.0k');
    expect(formatTokens(undefined)).toBe('0');
  });
});

describe('remembering whether the panel is open', () => {
  beforeEach(() => window.localStorage.clear());

  test('open unless the user closed it', () => {
    expect(readPanelOpen()).toBe(true);
    savePanelOpen(false);
    expect(readPanelOpen()).toBe(false);
    savePanelOpen(true);
    expect(readPanelOpen()).toBe(true);
  });
});
