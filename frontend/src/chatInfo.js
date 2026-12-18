// What the info panel beside the chat shows about a chat. Everything here is plain data in, plain data out;
// the panel itself (components/ChatInfoPanel.js) only lays it out.

const PANEL_KEY = 'athena-info-panel';

export function readPanelOpen() {
  try {
    return window.localStorage.getItem(PANEL_KEY) !== 'closed';      // open unless the user closed it
  } catch (error) {
    return true;
  }
}

export function savePanelOpen(open) {
  try {
    window.localStorage.setItem(PANEL_KEY, open ? 'open' : 'closed');
  } catch (error) {
    // not remembered; it still works for this session
  }
}

export const formatTokens = (n) => (n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n || 0));

// The context window as a row of cells, one per exchange, oldest first: the ones no longer sent to the model, then
// the ones that are. A long chat shows only its latest `max` exchanges, and says how many it left off the left.
export function contextCells(usage, max = 28) {
  if (!usage || !usage.enabled) return { cells: [], hidden: 0 };
  const left = Math.max(0, usage.left_out || 0);
  const sent = Math.max(0, usage.sent_exchanges || 0);
  const all = [...Array(left).fill('left'), ...Array(sent).fill('sent')];
  const hidden = Math.max(0, all.length - max);
  return { cells: all.slice(hidden), hidden };
}

export function contextSummary(usage) {
  if (!usage) return null;
  if (!usage.enabled) return { percent: 0, tokens: 'context is off', full: false, note: 'earlier messages are not sent to the model' };
  const note = usage.left_out > 0
    ? `${usage.left_out} older ${usage.left_out === 1 ? 'exchange is' : 'exchanges are'} no longer sent to the model`
    : usage.total_exchanges > 0 ? 'every exchange is sent to the model' : 'nothing remembered yet';
  return {
    percent: Math.min(100, usage.percent || 0),
    tokens: `${formatTokens(usage.used_tokens)} of ${formatTokens(usage.budget_tokens)} tokens`,
    full: (usage.percent || 0) >= 100 || usage.left_out > 0,
    note,
  };
}

export function documentTotals(documents) {
  const list = documents || [];
  return { count: list.length, chunks: list.reduce((sum, doc) => sum + (doc.chunk_count || 0), 0) };
}

const PERMISSION_LABELS = {
  safe: 'safe: never runs code',
  ask: 'ask first before running code',
  bypass: 'bypass: runs code without asking',
};

// The model a chat answers with: what its settings name, else the provider it chose, else the app's active one
export function modelLine(config, fallback) {
  if (!config) return fallback || '';
  const providers = { openai: 'OpenAI', anthropic: 'Claude', ollama: 'Ollama' };
  const provider = providers[config.llm_provider] || '';
  if (config.llm_model) return provider ? `${provider} · ${config.llm_model}` : config.llm_model;
  if (provider) return `${provider} · its default model`;
  return fallback || '';
}

export const permissionLabel = (mode) => PERMISSION_LABELS[mode] || mode || '';

// The tools the agent has in this chat, from its settings
export function toolsOn(config) {
  if (!config) return [];
  if (!config.agent_enabled) return [];
  const tools = ['documents'];
  if (config.web_search_enabled) tools.push('web');
  tools.push('math');
  if (config.permission_mode !== 'safe') tools.push('code');
  return tools;
}

// How this chat relates to the others: the chat it branched from, and the branches made from it
export function branchFacts(chat, chats) {
  if (!chat) return { parent: null, branches: [] };
  const list = chats || [];
  return {
    parent: chat.parent_id ? list.find((c) => c.id === chat.parent_id) || null : null,
    branches: list.filter((c) => c.parent_id === chat.id),
  };
}

export function exchangeCount(messages) {
  return (messages || []).filter((m) => m.role === 'user').length;
}

export function formatCreated(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  return d.toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' });
}
