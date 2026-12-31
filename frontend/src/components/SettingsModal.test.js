import React from 'react';
import { render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import axios from 'axios';
import SettingsModal from './SettingsModal';

jest.mock('axios', () => ({ __esModule: true, default: { get: jest.fn(), put: jest.fn(), post: jest.fn(), delete: jest.fn() } }));
jest.mock('../api', () => ({ ...jest.requireActual('../api'), API_BASE: 'http://api' }));

const schema = {
  groups: [
    { key: 'model', label: 'model', help: 'Which model answers.' },
    { key: 'retrieval', label: 'retrieval', help: 'How passages are found.' },
    { key: 'chunking', label: 'chunking', help: 'How documents are cut up.' },
  ],
  fields: [
    { key: 'llm_temperature', group: 'model', type: 'float', default: 0, label: 'temperature', help: 'Randomness.', min: 0, max: 2, step: 0.05, providers: ['openai', 'ollama'], unsupported_reason: "Claude doesn't accept this" },
    { key: 'retrieval_mode', group: 'retrieval', type: 'choice', default: 'similarity', label: 'method', help: 'How candidates are found.',
      choices: [{ value: 'similarity', label: 'similarity' }, { value: 'mmr', label: 'MMR' }] },
    { key: 'retrieval_top_k', group: 'retrieval', type: 'int', default: 4, label: 'passages', help: 'How many.', min: 1, max: 30, unit: 'passages' },
    { key: 'retrieval_mmr_lambda', group: 'retrieval', type: 'float', default: 0.5, label: 'MMR balance', help: 'Variety.', min: 0, max: 1, step: 0.05, requires: { retrieval_mode: ['mmr'] } },
    { key: 'retrieval_rrf_k', group: 'retrieval', type: 'int', default: 60, label: 'RRF k', help: 'Fusion constant.', min: 1, max: 200, advanced: true },
    { key: 'chunk_size', group: 'chunking', type: 'int', default: 1200, label: 'chunk size', help: 'Characters.', min: 200, max: 8000, reindex: true },
  ],
  tools: [],
};
const config = { llm_temperature: 0, retrieval_mode: 'similarity', retrieval_top_k: 4, retrieval_mmr_lambda: 0.5, retrieval_rrf_k: 60, chunk_size: 1200 };

function backend({ put } = {}) {
  axios.get.mockImplementation((url) => {
    if (url.endsWith('/settings/schema')) return Promise.resolve({ data: schema });
    if (url.endsWith('/config')) return Promise.resolve({ data: config });
    if (url.endsWith('/settings/defaults')) return Promise.resolve({ data: { saved: false } });
    if (url.endsWith('/settings/ollama-models')) return Promise.resolve({ data: { models: [{ name: 'qwen3:8b' }] } });
    if (url.endsWith('/index')) return Promise.resolve({ data: { built: [], stale: [], chunks: 0, estimate: { chunks: 0, model_calls: 0 }, rebuilding: false } });
    if (url.endsWith('/prompt')) return Promise.resolve({ data: { system_prompt: 'You are Athena', chars: 14, tools: [] } });
    return Promise.reject(new Error(`unexpected GET ${url}`));
  });
  axios.put.mockImplementation((url, body) => (put ? put(url, body) : Promise.resolve({ data: { ...config, ...body } })));
  axios.post.mockImplementation((url, body) => Promise.resolve({ data: { ...config } }));
}

beforeEach(() => {
  jest.resetAllMocks();
  // the schema is fetched once per page load; each test gets a fresh module
  jest.isolateModules(() => {});
});

const open = async (props = {}) => {
  render(<SettingsModal chatId="c1" onClose={() => {}} onChanged={() => {}} defaultProvider="ollama" {...props} />);
  await screen.findByRole('tab', { name: /model/ });
};

describe('the settings screen', () => {
  test('shows the first group and lets you move between groups', async () => {
    backend();
    await open();
    expect(screen.getByText('temperature')).toBeTruthy();
    expect(screen.queryByLabelText('passages')).toBeNull();
    fireEvent.click(screen.getByRole('tab', { name: /retrieval/ }));
    expect(screen.getByLabelText('passages')).toBeTruthy();
    expect(screen.queryByText('temperature')).toBeNull();
  });

  test('a number is saved when its box loses focus, and only that setting is sent', async () => {
    backend();
    const onChanged = jest.fn();
    await open({ onChanged });
    fireEvent.click(screen.getByRole('tab', { name: /retrieval/ }));
    const box = screen.getByDisplayValue('4');
    fireEvent.change(box, { target: { value: '9' } });
    expect(axios.put).not.toHaveBeenCalled();
    fireEvent.blur(box);
    await waitFor(() => expect(axios.put).toHaveBeenCalledWith('http://api/chats/c1/config', { retrieval_top_k: 9 }));
    await waitFor(() => expect(onChanged).toHaveBeenCalledWith(expect.objectContaining({ retrieval_top_k: 9 })));
  });

  test('an out-of-range number is refused on the spot and nothing is sent', async () => {
    backend();
    await open();
    fireEvent.click(screen.getByRole('tab', { name: /retrieval/ }));
    const box = screen.getByDisplayValue('4');
    fireEvent.change(box, { target: { value: '99' } });
    fireEvent.blur(box);
    expect((await screen.findByRole('alert')).textContent).toBe('at most 30');
    expect(axios.put).not.toHaveBeenCalled();
  });

  test('when the server refuses a value, the screen goes back and says why', async () => {
    backend({ put: () => Promise.reject({ response: { data: { detail: [{ field: 'retrieval_top_k', message: 'must be at most 30' }] } } }) });
    await open();
    fireEvent.click(screen.getByRole('tab', { name: /retrieval/ }));
    const box = screen.getByDisplayValue('4');
    fireEvent.change(box, { target: { value: '9' } });
    fireEvent.blur(box);
    expect(await screen.findByText('must be at most 30')).toBeTruthy();
    expect(await screen.findByDisplayValue('4')).toBeTruthy();
  });

  test('two quick changes are sent in order, and one that is refused does not undo the other', async () => {
    const waiting = [];
    backend({ put: (url, body) => new Promise((resolve, reject) => { waiting.push({ body, resolve, reject }); }) });
    await open();
    fireEvent.click(screen.getByRole('tab', { name: /retrieval/ }));
    const box = screen.getByDisplayValue('4');
    fireEvent.change(box, { target: { value: '9' } });
    fireEvent.blur(box);
    fireEvent.click(screen.getByRole('radio', { name: 'MMR' }));
    expect(screen.getByRole('radio', { name: 'MMR' }).getAttribute('aria-checked')).toBe('true');
    await waitFor(() => expect(waiting).toHaveLength(1));
    waiting[0].reject({ response: { data: { detail: 'busy' } } });
    await waitFor(() => expect(waiting).toHaveLength(2));
    expect(await screen.findByDisplayValue('4')).toBeTruthy();
    expect(screen.getByRole('radio', { name: 'MMR' }).getAttribute('aria-checked')).toBe('true');
    expect(waiting[1].body).toEqual({ retrieval_mode: 'mmr' });
    waiting[1].resolve({ data: { ...config, retrieval_mode: 'mmr' } });
    await waitFor(() => expect(screen.getByRole('radio', { name: 'MMR' }).getAttribute('aria-checked')).toBe('true'));
  });

  test('a changed setting shows a dot that puts it back to its default', async () => {
    backend();
    await open();
    fireEvent.click(screen.getByRole('tab', { name: /retrieval/ }));
    expect(screen.queryByLabelText('reset passages to its default')).toBeNull();
    fireEvent.click(screen.getByRole('radio', { name: 'MMR' }));
    await waitFor(() => expect(axios.put).toHaveBeenCalledWith('http://api/chats/c1/config', { retrieval_mode: 'mmr' }));
    axios.get.mockImplementation((url) => (url.endsWith('/config') ? Promise.resolve({ data: { ...config, retrieval_mode: 'mmr' } }) : Promise.resolve({ data: {} })));
    fireEvent.click(await screen.findByLabelText('reset method to its default'));
    await waitFor(() => expect(axios.post).toHaveBeenCalledWith('http://api/chats/c1/config/reset', { keys: ['retrieval_mode'] }));
  });

  test('a setting that waits on another is dimmed and says what it waits for', async () => {
    backend();
    await open();
    fireEvent.click(screen.getByRole('tab', { name: /retrieval/ }));
    expect(screen.getByText('only when method is MMR')).toBeTruthy();
    /* eslint-disable testing-library/no-node-access */
    expect(document.querySelector('[data-setting="retrieval_mmr_lambda"]').className).toContain('inactive');
    expect(document.querySelector('[data-setting="retrieval_top_k"]').className).not.toContain('inactive');
    /* eslint-enable testing-library/no-node-access */
  });

  test('advanced settings stay out of the way until asked for', async () => {
    backend();
    await open();
    fireEvent.click(screen.getByRole('tab', { name: /retrieval/ }));
    expect(screen.queryByText('RRF k')).toBeNull();
    fireEvent.click(screen.getByText('show 1 advanced setting'));
    expect(screen.getByText('RRF k')).toBeTruthy();
  });

  test('the filter searches every group', async () => {
    backend();
    await open();
    fireEvent.change(screen.getByLabelText('filter settings'), { target: { value: 'chunk' } });
    expect(screen.getByText('chunk size')).toBeTruthy();
    expect(screen.queryByText('temperature')).toBeNull();
    expect(screen.getByText(/1 setting matches/)).toBeTruthy();
  });

  test('a setting the provider ignores says so', async () => {
    backend();
    await open({ defaultProvider: 'anthropic' });
    expect(screen.getByText("not used here: Claude doesn't accept this")).toBeTruthy();
  });

  test('chunking changes wait for apply, because they mean re-indexing', async () => {
    backend();
    await open();
    fireEvent.click(screen.getByRole('tab', { name: /chunking/ }));
    const box = screen.getByDisplayValue('1200');
    fireEvent.change(box, { target: { value: '800' } });
    fireEvent.blur(box);
    expect(await screen.findByText('1 change is not applied')).toBeTruthy();
    expect(axios.put).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'apply' }));
    await waitFor(() => expect(axios.put).toHaveBeenCalledWith('http://api/chats/c1/config', { chunk_size: 800 }));
    await waitFor(() => expect(screen.queryByText(/not applied/)).toBeNull());
  });

  test('discarding a pending change puts the old value back', async () => {
    backend();
    await open();
    fireEvent.click(screen.getByRole('tab', { name: /chunking/ }));
    const box = screen.getByDisplayValue('1200');
    fireEvent.change(box, { target: { value: '800' } });
    fireEvent.blur(box);
    fireEvent.click(await screen.findByRole('button', { name: 'discard' }));
    expect(screen.getByDisplayValue('1200')).toBeTruthy();
    expect(axios.put).not.toHaveBeenCalled();
  });

  test('"try changes without saving" holds retrieval changes back for a search', async () => {
    backend();
    await open();
    fireEvent.click(screen.getByRole('tab', { name: /retrieval/ }));
    fireEvent.click(screen.getByLabelText(/try changes without saving/));
    fireEvent.click(screen.getByRole('radio', { name: 'MMR' }));
    expect(axios.put).not.toHaveBeenCalled();
    expect(screen.getByText('1 change is not applied')).toBeTruthy();
    fireEvent.change(screen.getByLabelText('search query'), { target: { value: 'refunds' } });
    axios.post.mockResolvedValue({ data: { draft: { query: 'refunds', trace: { mode: 'mmr', kept: 0, considered: 0, chunks_indexed: 0, candidates: [] }, context: '', chars: 0, pieces: [] }, changed: ['retrieval_mode'] } });
    fireEvent.click(screen.getByRole('button', { name: 'search' }));
    await waitFor(() => expect(axios.post).toHaveBeenCalledWith('http://api/chats/c1/retrieval/preview', { query: 'refunds', settings: { retrieval_mode: 'mmr' }, compare: false }));
  });

  test('use for new chats saves the current settings as the defaults', async () => {
    backend();
    axios.put.mockResolvedValue({ data: {} });
    await open();
    fireEvent.click(screen.getByRole('button', { name: 'use for new chats' }));
    await waitFor(() => expect(axios.put).toHaveBeenCalledWith('http://api/settings/defaults', config));
    expect(await screen.findByText('new chats will start with these settings')).toBeTruthy();
  });

  test('reset this tab resets only that tab\'s settings', async () => {
    backend();
    await open();
    fireEvent.click(screen.getByRole('tab', { name: /retrieval/ }));
    fireEvent.click(screen.getByRole('radio', { name: 'MMR' }));
    await waitFor(() => expect(axios.put).toHaveBeenCalled());
    fireEvent.click(await screen.findByRole('button', { name: 'reset this tab' }));
    await waitFor(() => expect(axios.post).toHaveBeenCalledWith('http://api/chats/c1/config/reset',
      { keys: ['retrieval_mode', 'retrieval_top_k', 'retrieval_mmr_lambda', 'retrieval_rrf_k'] }));
  });

  test('Escape closes it', async () => {
    backend();
    const onClose = jest.fn();
    await open({ onClose });
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(onClose).toHaveBeenCalled();
  });

  test('the prompt can be shown', async () => {
    backend();
    await open();
    fireEvent.click(screen.getByRole('button', { name: 'show the prompt' }));
    expect(await screen.findByText('You are Athena')).toBeTruthy();
    expect(within(document.body).getByText(/14 characters/)).toBeTruthy();
  });
});
