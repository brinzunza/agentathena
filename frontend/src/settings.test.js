import {
  ALL_TABS, advancedCount, changedSummary, errorsByField, exportPayload, fieldsByGroup, formatValue, indexVerdict, inputText,
  isActive, isModified, mapValue, matchesFilter, modifiedCounts, parseImport, parseInput, rebuildCost, reindexChanges,
  requirementNote, sameValue, setMapValue, toggleTool, toolIsOn, unsupportedReason, valueOf, visibleFields,
} from './settings';

const schema = {
  groups: [{ key: 'model', label: 'model' }, { key: 'retrieval', label: 'retrieval' }, { key: 'chunking', label: 'chunking' }, { key: 'tools', label: 'tools' }],
  fields: [
    { key: 'llm_temperature', group: 'model', type: 'float', default: 0, label: 'temperature', help: 'Randomness of the reply.', min: 0, max: 2, step: 0.05, providers: ['openai', 'ollama'], unsupported_reason: "Claude doesn't accept this" },
    { key: 'llm_model', group: 'model', type: 'str', default: '', label: 'model', help: 'Model name.', max_length: 10 },
    { key: 'llm_system_prompt', group: 'model', type: 'text', default: '', label: 'instructions', help: 'Added to the prompt.', max_length: 20 },
    { key: 'retrieval_mode', group: 'retrieval', type: 'choice', default: 'similarity', label: 'method', help: 'How candidates are found.',
      choices: [{ value: 'similarity', label: 'similarity', help: 'nearest in meaning' }, { value: 'mmr', label: 'MMR', help: 'varied' }, { value: 'hybrid', label: 'hybrid' }] },
    { key: 'retrieval_top_k', group: 'retrieval', type: 'int', default: 4, label: 'passages', help: 'How many.', min: 1, max: 30, unit: 'passages' },
    { key: 'retrieval_mmr_lambda', group: 'retrieval', type: 'float', default: 0.5, label: 'MMR balance', help: 'Variety.', min: 0, max: 1, requires: { retrieval_mode: ['mmr'] } },
    { key: 'retrieval_rrf_k', group: 'retrieval', type: 'int', default: 60, label: 'RRF k', help: 'Fusion constant.', min: 1, max: 200, advanced: true, requires: { retrieval_mode: ['hybrid'] } },
    { key: 'retrieval_dedupe', group: 'retrieval', type: 'bool', default: false, label: 'drop near-duplicates', help: 'Repeats.', advanced: true },
    { key: 'retrieval_files', group: 'retrieval', type: 'list', default: [], label: 'only these documents', help: 'Scope.', max_items: 3, max_item_length: 8 },
    { key: 'chunk_size', group: 'chunking', type: 'int', default: 1200, label: 'chunk size', help: 'Characters.', min: 200, max: 8000, reindex: true },
    { key: 'chunk_summary_line', group: 'chunking', type: 'bool', default: true, label: 'summary line', help: 'A model call per chunk.', reindex: true },
    { key: 'tools_disabled', group: 'tools', type: 'multichoice', default: [], label: 'turned off', help: 'Tools.', inverted: true,
      choices: [{ value: 'calculator', label: 'calculator' }, { value: 'run_python', label: 'run_python' }, { value: 'web_search', label: 'web_search' }] },
    { key: 'tools_permissions', group: 'tools', type: 'map', default: {}, label: 'permission per tool', help: 'Overrides.', keys: ['run_python', 'save_code'],
      choices: [{ value: 'inherit', label: 'inherit' }, { value: 'ask', label: 'ask' }] },
  ],
};
const field = (key) => schema.fields.find((f) => f.key === key);

describe('grouping', () => {
  test('groups come in the schema order, each with its own fields', () => {
    const groups = fieldsByGroup(schema);
    expect(groups.map((g) => g.key)).toEqual(['model', 'retrieval', 'chunking', 'tools']);
    expect(groups[1].fields.map((f) => f.key)).toContain('retrieval_top_k');
    expect(groups.flatMap((g) => g.fields)).toHaveLength(schema.fields.length);
  });
  test('no schema yet is no groups', () => expect(fieldsByGroup(null)).toEqual([]));
});

describe('what counts as changed', () => {
  test('values compare by content', () => {
    expect(sameValue([], [])).toBe(true);
    expect(sameValue(['a', 'b'], ['a', 'b'])).toBe(true);
    expect(sameValue(['a'], ['b'])).toBe(false);
    expect(sameValue({}, { run_python: 'ask' })).toBe(false);
    expect(sameValue({ a: 'x' }, { a: 'x' })).toBe(true);
    expect(sameValue(0, 0.0)).toBe(true);
    expect(sameValue('', null)).toBe(false);
  });
  test('a setting missing from the values is at its default', () => {
    expect(valueOf(field('retrieval_top_k'), {})).toBe(4);
    expect(isModified(field('retrieval_top_k'), {})).toBe(false);
    expect(isModified(field('retrieval_top_k'), { retrieval_top_k: 8 })).toBe(true);
    expect(isModified(field('tools_disabled'), { tools_disabled: ['calculator'] })).toBe(true);
    expect(isModified(field('tools_permissions'), { tools_permissions: {} })).toBe(false);
  });
  test('counts changes per group and in all', () => {
    const counts = modifiedCounts(schema, { retrieval_top_k: 8, retrieval_mode: 'mmr', llm_temperature: 0.7, chunk_size: 1200 });
    expect(counts).toEqual({ [ALL_TABS]: 3, retrieval: 2, model: 1 });
  });
});

describe('dependencies', () => {
  test('a setting is active only while what it needs holds', () => {
    expect(isActive(field('retrieval_mmr_lambda'), { retrieval_mode: 'mmr' })).toBe(true);
    expect(isActive(field('retrieval_mmr_lambda'), { retrieval_mode: 'similarity' })).toBe(false);
    expect(isActive(field('retrieval_top_k'), {})).toBe(true);
  });
  test('a missing value is not a match', () => expect(isActive(field('retrieval_mmr_lambda'), {})).toBe(false));
  test('says what a setting is waiting on, in the other setting\'s words', () => {
    expect(requirementNote(field('retrieval_mmr_lambda'), schema)).toBe('only when method is MMR');
    expect(requirementNote(field('retrieval_top_k'), schema)).toBe('');
  });
  test('says why a provider ignores a setting', () => {
    expect(unsupportedReason(field('llm_temperature'), 'anthropic')).toBe("Claude doesn't accept this");
    expect(unsupportedReason(field('llm_temperature'), 'openai')).toBe('');
    expect(unsupportedReason(field('llm_temperature'), '')).toBe('');
    expect(unsupportedReason(field('retrieval_top_k'), 'anthropic')).toBe('');
  });
});

describe('what a tab shows', () => {
  const keys = (fields) => fields.map((f) => f.key);
  test('only its own group, with advanced settings tucked away', () => {
    expect(keys(visibleFields(schema, {}, { tab: 'retrieval' }))).toEqual(['retrieval_mode', 'retrieval_top_k', 'retrieval_mmr_lambda', 'retrieval_files']);
    expect(advancedCount(schema, {}, 'retrieval')).toBe(2);
  });
  test('advanced settings appear when asked for', () => {
    expect(keys(visibleFields(schema, {}, { tab: 'retrieval', showAdvanced: true }))).toContain('retrieval_rrf_k');
  });
  test('a changed advanced setting is never hidden', () => {
    expect(keys(visibleFields(schema, { retrieval_dedupe: true }, { tab: 'retrieval' }))).toContain('retrieval_dedupe');
    expect(advancedCount(schema, { retrieval_dedupe: true }, 'retrieval')).toBe(1);
  });
  test('filtering searches every tab, advanced settings included', () => {
    expect(keys(visibleFields(schema, {}, { tab: 'model', filter: 'rrf' }))).toEqual(['retrieval_rrf_k']);
  });
  test('the filter reads the key, label, help and choices, all words required', () => {
    expect(matchesFilter(field('retrieval_mode'), 'MMR')).toBe(true);
    expect(matchesFilter(field('retrieval_mode'), 'nearest meaning')).toBe(true);
    expect(matchesFilter(field('retrieval_mode'), 'nearest banana')).toBe(false);
    expect(matchesFilter(field('retrieval_top_k'), 'retrieval_top')).toBe(true);
    expect(matchesFilter(field('retrieval_top_k'), '   ')).toBe(true);
  });
});

describe('reading what was typed', () => {
  test('numbers are checked against their range', () => {
    expect(parseInput(field('retrieval_top_k'), '8')).toEqual({ value: 8 });
    expect(parseInput(field('retrieval_top_k'), ' 8 ')).toEqual({ value: 8 });
    expect(parseInput(field('retrieval_top_k'), '0')).toEqual({ error: 'at least 1' });
    expect(parseInput(field('retrieval_top_k'), '31')).toEqual({ error: 'at most 30' });
    expect(parseInput(field('retrieval_top_k'), '2.5')).toEqual({ error: 'enter a whole number' });
    expect(parseInput(field('retrieval_top_k'), '')).toEqual({ error: 'enter a number' });
    expect(parseInput(field('retrieval_top_k'), 'abc')).toEqual({ error: 'enter a number' });
    expect(parseInput(field('llm_temperature'), '0.7')).toEqual({ value: 0.7 });
    expect(parseInput(field('llm_temperature'), '2.1')).toEqual({ error: 'at most 2' });
  });
  test('text is trimmed and length-checked; a prompt keeps its line breaks', () => {
    expect(parseInput(field('llm_model'), '  gpt-4o  ')).toEqual({ value: 'gpt-4o' });
    expect(parseInput(field('llm_model'), 'x'.repeat(11))).toEqual({ error: 'at most 10 characters' });
    expect(parseInput(field('llm_system_prompt'), 'a\nb')).toEqual({ value: 'a\nb' });
    expect(parseInput(field('llm_system_prompt'), 'x'.repeat(25))).toEqual({ error: '25 of 20 characters' });
  });
  test('a list is one item per line, without blanks or repeats', () => {
    expect(parseInput(field('retrieval_files'), 'a\n\n b \na')).toEqual({ value: ['a', 'b'] });
    expect(parseInput(field('retrieval_files'), 'a\nb\nc\nd')).toEqual({ error: 'at most 3 lines' });
    expect(parseInput(field('retrieval_files'), 'waytoolongname')).toEqual({ error: 'each line at most 8 characters' });
    expect(inputText(field('retrieval_files'), { retrieval_files: ['a', 'b'] })).toBe('a\nb');
    expect(inputText(field('retrieval_top_k'), {})).toBe('4');
  });
});

describe('tools', () => {
  const off = field('tools_disabled');
  test('the screen shows what is on, the setting stores what is off', () => {
    expect(toolIsOn(off, { tools_disabled: ['calculator'] }, 'calculator')).toBe(false);
    expect(toolIsOn(off, {}, 'calculator')).toBe(true);
  });
  test('switching a tool off and on keeps the list in the schema order', () => {
    const first = toggleTool(off, { tools_disabled: ['web_search'] }, 'calculator', false);
    expect(first).toEqual(['calculator', 'web_search']);
    expect(toggleTool(off, { tools_disabled: first }, 'web_search', true)).toEqual(['calculator']);
    expect(toggleTool(off, {}, 'calculator', true)).toEqual([]);
  });
  test('a permission left at inherit is not stored', () => {
    const map = field('tools_permissions');
    expect(mapValue(map, {}, 'run_python')).toBe('inherit');
    const asked = setMapValue(map, {}, 'run_python', 'ask');
    expect(asked).toEqual({ run_python: 'ask' });
    expect(mapValue(map, { tools_permissions: asked }, 'run_python')).toBe('ask');
    expect(setMapValue(map, { tools_permissions: asked }, 'run_python', 'inherit')).toEqual({});
  });
});

describe('the index', () => {
  test('which chunking settings need a rebuild', () => {
    const changed = reindexChanges(schema, { chunk_size: 1200 }, { chunk_size: 800, retrieval_top_k: 9 });
    expect(changed.map((f) => f.key)).toEqual(['chunk_size']);
    expect(reindexChanges(schema, {}, { chunk_size: 1200 })).toEqual([]);
  });
  test('says how the index compares', () => {
    expect(indexVerdict(null)).toBeNull();
    expect(indexVerdict({ rebuilding: true, built: [], stale: [] }).state).toBe('busy');
    expect(indexVerdict({ built: [], stale: [] }).state).toBe('empty');
    expect(indexVerdict({ built: [{ name: 'a' }], stale: [] })).toEqual({ state: 'ok', text: 'the index matches these settings' });
    const stale = indexVerdict({ built: [{}, {}, {}, {}, {}], stale: ['a', 'b', 'c', 'd', 'e'].map((name) => ({ name })) });
    expect(stale.state).toBe('stale');
    expect(stale.text).toBe('5 of 5 documents were indexed with other chunking (a, b, c and 2 more)');
  });
  test('says what a rebuild costs', () => {
    expect(rebuildCost({ estimate: { chunks: 40, model_calls: 40 } })).toBe('about 40 chunks to embed, 40 model calls for summary lines');
    expect(rebuildCost({ estimate: { chunks: 12, model_calls: 0 } })).toBe('about 12 chunks to embed');
    expect(rebuildCost(null)).toBe('');
  });
});

describe('export and import', () => {
  test('an export reads back', () => {
    const text = JSON.stringify(exportPayload({ retrieval_top_k: 8 }));
    expect(parseImport(text, schema)).toEqual({ settings: { retrieval_top_k: 8 }, ignored: [] });
  });
  test('unknown settings are reported, not applied', () => {
    const text = JSON.stringify(exportPayload({ retrieval_top_k: 8, nonsense: 1 }));
    expect(parseImport(text, schema)).toEqual({ settings: { retrieval_top_k: 8 }, ignored: ['nonsense'] });
  });
  test.each([['{broken', 'that is not a JSON file'], ['[]', 'that is not an exported Athena settings file'],
    ['{"settings": {}}', 'that is not an exported Athena settings file'], ['{"athena_settings":1,"settings":[1]}', 'that is not an exported Athena settings file'],
    ['null', 'that is not an exported Athena settings file']])('%s is refused', (text, error) => {
    expect(parseImport(text, schema)).toEqual({ error });
  });
});

describe('showing values', () => {
  test('server errors are keyed by setting', () => {
    expect(errorsByField([{ field: 'retrieval_top_k', message: 'too big' }, { field: '', message: 'x' }])).toEqual({ retrieval_top_k: 'too big' });
    expect(errorsByField('boom')).toEqual({});
  });
  test('values read as words', () => {
    expect(formatValue(field('retrieval_mode'), 'mmr')).toBe('MMR');
    expect(formatValue(field('retrieval_top_k'), 8)).toBe('8 passages');
    expect(formatValue(field('retrieval_dedupe'), true)).toBe('on');
    expect(formatValue(field('tools_disabled'), ['calculator', 'run_python'])).toBe('calculator, run_python');
    expect(formatValue(field('tools_disabled'), [])).toBe('none');
    expect(formatValue(field('tools_permissions'), { run_python: 'ask' })).toBe('run_python: ask');
    expect(formatValue(field('llm_model'), '')).toBe('default');
  });
  test('the info panel lists what differs', () => {
    expect(changedSummary(schema, { retrieval_top_k: 8, llm_temperature: 0.7, chunk_size: 1200 })).toEqual([
      { key: 'llm_temperature', label: 'temperature', value: '0.7', group: 'model' },
      { key: 'retrieval_top_k', label: 'passages', value: '8 passages', group: 'retrieval' },
    ]);
    expect(changedSummary(null, {})).toEqual([]);
  });
});
