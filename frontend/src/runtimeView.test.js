import {
  buildSpec, caseToForm, cellTone, checkSummary, describeOverrides, formToCase, money, parseValues, passGrid, percent, points,
  progressPercent, seconds, splitLines, statusText, tableRows, toggleDimensionValue, tokens, variableFields, verdictLabel, weightsInWords,
} from './runtimeView';

describe('formatting', () => {
  test('money keeps the digits that matter at each size', () => {
    expect(money(null)).toBe('—');
    expect(money(0)).toBe('$0');
    expect(money(0.00123)).toBe('$0.0012');
    expect(money(0.0234)).toBe('$0.023');
    expect(money(2.5)).toBe('$2.50');
  });

  test('seconds, percent, points and tokens', () => {
    expect(seconds(2.345)).toBe('2.3 s');
    expect(seconds(14.6)).toBe('15 s');
    expect(seconds(undefined)).toBe('—');
    expect(percent(0.756)).toBe('76%');
    expect(percent(null)).toBe('—');
    expect(points(0.51234)).toBe('0.512');
    expect(tokens(1234)).toBe('1.2k');
    expect(tokens(87.4)).toBe('87');
  });

  test('a verdict is a word and a tone', () => {
    expect(verdictLabel('better')).toEqual({ text: 'better', tone: 'good' });
    expect(verdictLabel('worse').tone).toBe('bad');
    expect(verdictLabel('not enough runs').text).toBe('too few runs to tell');
    expect(verdictLabel(undefined).text).toBe('');
  });

  test('progress and status read plainly', () => {
    expect(progressPercent({ done: 3, total: 12 })).toBe(25);
    expect(progressPercent({ done: 0, total: 0 })).toBe(0);
    expect(progressPercent(null)).toBe(0);
    const progress = { done: 3, total: 12 };
    expect(statusText({ status: 'running', progress })).toBe('running · 3 of 12 runs');
    expect(statusText({ status: 'done', progress })).toBe('finished · 3 runs');
    expect(statusText({ status: 'stopped', progress, stop_reason: 'the cost budget of $0.50 was reached' })).toBe('stopped · the cost budget of $0.50 was reached');
    expect(statusText({ status: 'cancelled', progress })).toBe('stopped by you · 3 of 12 runs');
    expect(statusText({ status: 'error', progress, stop_reason: 'boom' })).toBe('failed · boom');
  });

  test('weights are explained in points of success', () => {
    expect(weightsInWords(10, 0.01)).toBe('a cent per question counts as 10 points of success, a second counts as 1');
    expect(weightsInWords(0, 0)).toBe('only the score counts');
    expect(weightsInWords(2.5, 0)).toBe('a cent per question counts as 2.5 points of success');
  });
});

describe('the question editor', () => {
  const item = { id: 'a1', question: 'when?', rubric: 'explains', note: '',
    checks: { contains: ['morning', 'email'], not_contains: ['tomorrow'], regex: '\\d+', max_steps: 3, cites: ['guide'] } };

  test('a case round-trips through the form', () => {
    const form = caseToForm(item);
    expect(form.contains).toBe('morning\nemail');
    expect(form.maxSteps).toBe('3');
    expect(formToCase(form)).toEqual({ id: 'a1', question: 'when?', rubric: 'explains', note: '', checks: item.checks });
  });

  test('empty fields leave no checks behind', () => {
    const form = { ...caseToForm({ question: '  hi  ' }), contains: '\n  \n', maxSteps: '', regex: '  ' };
    expect(formToCase(form)).toEqual({ question: 'hi', checks: {}, rubric: '', note: '' });
    expect(splitLines(' a \n\n b ')).toEqual(['a', 'b']);
  });

  test('a case is summarised in words', () => {
    expect(checkSummary(item)).toEqual(['includes 2 phrases', 'avoids 1 phrase', 'matches a pattern', 'cites guide', 'at most 3 steps', 'graded against a rubric']);
    expect(checkSummary({ question: 'q', checks: {} })).toEqual(['only has to be answered']);
  });
});

describe('what to vary', () => {
  const schema = { fields: [
    { key: 'retrieval_mode', type: 'choice', choices: [{ value: 'similarity', label: 'similarity' }, { value: 'hybrid', label: 'hybrid' }] },
    { key: 'retrieval_top_k', type: 'int', min: 1, max: 30 },
    { key: 'llm_temperature', type: 'float', min: 0, max: 2 },
    { key: 'retrieval_dedupe', type: 'bool' },
    { key: 'chunk_size', type: 'int', reindex: true },
    { key: 'permission_mode', type: 'choice', choices: [] },
    { key: 'llm_stop', type: 'list' },
    { key: 'llm_model', type: 'str' },
  ] };

  test('only settings that can be compared are offered', () => {
    expect(variableFields(schema).map((f) => f.key)).toEqual(['retrieval_mode', 'retrieval_top_k', 'llm_temperature', 'retrieval_dedupe', 'llm_model']);
    expect(variableFields(null)).toEqual([]);
  });

  test('typed values become the kind the setting takes', () => {
    const [mode, topK, temp, dedupe, model] = variableFields(schema);
    expect(parseValues(mode, 'hybrid, similarity, hybrid')).toEqual({ values: ['hybrid', 'similarity'] });
    expect(parseValues(topK, '3, 6')).toEqual({ values: [3, 6] });
    expect(parseValues(temp, '0.2, 1')).toEqual({ values: [0.2, 1] });
    expect(parseValues(dedupe, 'true, off')).toEqual({ values: [true, false] });
    expect(parseValues(model, 'a-model, b-model')).toEqual({ values: ['a-model', 'b-model'] });
  });

  test('a value that wouldn\'t be accepted is explained', () => {
    const [mode, topK, , dedupe] = variableFields(schema);
    expect(parseValues(mode, 'psychic').error).toMatch(/isn't one of similarity, hybrid/);
    expect(parseValues(topK, '2.5').error).toMatch(/whole number/);
    expect(parseValues(topK, '99').error).toMatch(/above 30/);
    expect(parseValues(topK, '0').error).toMatch(/below 1/);
    expect(parseValues(dedupe, 'maybe').error).toMatch(/true or false/);
    expect(parseValues(topK, ' , ').error).toMatch(/at least one/);
  });

  test('values toggle on and off, and an emptied dimension goes away', () => {
    let dims = toggleDimensionValue([], 'retrieval_mode', 'hybrid');
    dims = toggleDimensionValue(dims, 'retrieval_mode', 'mmr');
    expect(dims).toEqual([{ key: 'retrieval_mode', values: ['hybrid', 'mmr'] }]);
    dims = toggleDimensionValue(dims, 'retrieval_mode', 'hybrid');
    expect(dims[0].values).toEqual(['mmr']);
    expect(toggleDimensionValue(dims, 'retrieval_mode', 'mmr')).toEqual([]);
  });

  test('overrides are described', () => {
    expect(describeOverrides({ retrieval_mode: 'hybrid', retrieval_top_k: 6 })).toBe('retrieval_mode hybrid · retrieval_top_k 6');
    expect(describeOverrides({})).toBe('the chat as it is');
  });
});

describe('the spec', () => {
  const form = { name: ' modes ', mode: 'tune', repeats: '2', lambda: '5', mu: '', maxCost: '0.5', maxRuns: '', web: false,
    dimensions: [{ key: 'retrieval_mode', values: ['hybrid'] }, { key: 'x', values: [] }], cases: ['a'] };

  test('the form becomes a request', () => {
    expect(buildSpec(form)).toEqual({
      name: 'modes', mode: 'tune', repeats: 2, objective: { lambda: 5, mu: 0.01 }, budget: { max_cost: 0.5 },
      base: { web_search_enabled: false }, dimensions: [{ key: 'retrieval_mode', values: ['hybrid'] }], judge: true, cases: ['a'],
    });
  });

  test('web access is left as the chat has it only when asked for, and bad numbers fall back', () => {
    const spec = buildSpec({ ...form, web: true, repeats: 'x', lambda: '-3', cases: [], maxRuns: '40', name: '' });
    expect(spec.base).toEqual({});
    expect(spec.repeats).toBe(1);
    expect(spec.objective.lambda).toBe(0);
    expect(spec.budget).toEqual({ max_cost: 0.5, max_runs: 40 });
    expect(spec.name).toBe('experiment');
    expect(spec.cases).toBeUndefined();
  });
});

describe('results', () => {
  const experiment = {
    case_questions: { a: 'first', b: 'second' },
    variants: [
      { name: 'current', runs: [{ case_id: 'a', grade: { passed: true } }, { case_id: 'a', grade: { passed: false } }, { case_id: 'b', grade: { passed: false } }] },
      { name: 'hybrid', runs: [{ case_id: 'a', grade: { passed: true } }, { case_id: 'b', grade: { passed: true } }] },
    ],
  };

  test('the grid counts passes per question and variant', () => {
    const grid = passGrid(experiment);
    expect(grid.cases).toEqual([{ id: 'a', question: 'first' }, { id: 'b', question: 'second' }]);
    expect(grid.variants).toEqual(['current', 'hybrid']);
    expect(grid.cells.a.current).toMatchObject({ passed: 1, total: 2 });
    expect(cellTone(grid.cells.a.current)).toBe('mixed');
    expect(cellTone(grid.cells.b.current)).toBe('fail');
    expect(cellTone(grid.cells.b.hybrid)).toBe('pass');
    expect(cellTone(undefined)).toBe('none');
  });

  test('table rows mark the baseline, the best and the recommended variant', () => {
    const rows = tableRows({ variants: [{ name: 'current' }, { name: 'hybrid' }, { name: 'mmr' }], best: 'mmr', recommended: 'hybrid' });
    expect(rows.map((r) => [r.baseline, r.best, r.recommended])).toEqual([[true, false, false], [false, false, true], [false, true, false]]);
    expect(tableRows(null)).toEqual([]);
  });
});
