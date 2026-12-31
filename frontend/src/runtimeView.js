// How the experiments screen reads and writes what the runtime sends: formatting, the question editor's form, an
// experiment's spec, and the grid of which question passed under which settings. Pure, so it is tested without a screen.

export const FIXED_SETTINGS = ['permission_mode', 'agent_enabled'];     // evaluation sets these itself (see agent_runtime.FORCED)

export function money(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  if (value === 0) return '$0';
  if (value >= 1) return `$${value.toFixed(2)}`;
  if (value >= 0.01) return `$${value.toFixed(3)}`;
  return `$${value.toFixed(4)}`;
}

export function seconds(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  return value < 10 ? `${value.toFixed(1)} s` : `${Math.round(value)} s`;
}

export function percent(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  return `${Math.round(value * 100)}%`;
}

export function points(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  return value.toFixed(3);
}

export function tokens(value) {
  if (value === null || value === undefined || Number.isNaN(value)) return '—';
  return value >= 1000 ? `${(value / 1000).toFixed(1)}k` : `${Math.round(value)}`;
}

const VERDICTS = {
  better: { text: 'better', tone: 'good' },
  worse: { text: 'worse', tone: 'bad' },
  'within noise': { text: 'within noise', tone: 'quiet' },
  'not enough runs': { text: 'too few runs to tell', tone: 'quiet' },
  same: { text: 'the same', tone: 'quiet' },
};

export const verdictLabel = (verdict) => VERDICTS[verdict] || { text: verdict || '', tone: 'quiet' };

export function progressPercent(progress) {
  if (!progress || !progress.total) return 0;
  return Math.min(100, Math.round((progress.done / progress.total) * 100));
}

export function statusText(experiment) {
  const { status, progress, stop_reason: reason } = experiment;
  const counts = progress ? `${progress.done} of ${progress.total} runs` : '';
  if (status === 'running') return `running · ${counts}`;
  if (status === 'done') return `finished · ${progress?.done ?? 0} runs`;
  if (status === 'stopped') return `stopped · ${reason || 'budget reached'}`;
  if (status === 'cancelled') return `stopped by you · ${counts}`;
  if (status === 'interrupted') return `interrupted · ${counts}`;
  if (status === 'error') return `failed · ${reason || ''}`.trim();
  return status || '';
}

export const isActiveRun = (experiment) => experiment?.status === 'running';

// --- the question editor ---

export const splitLines = (text) => (text || '').split('\n').map((line) => line.trim()).filter(Boolean);
export const joinLines = (list) => (Array.isArray(list) ? list.join('\n') : '');

const LIST_FIELDS = ['contains', 'contains_any', 'not_contains', 'cites', 'tools_used', 'tools_avoided'];

export function caseToForm(item) {
  const checks = item.checks || {};
  const form = { id: item.id, question: item.question || '', regex: checks.regex || '', rubric: item.rubric || '',
    maxSteps: checks.max_steps === undefined || checks.max_steps === null ? '' : String(checks.max_steps), note: item.note || '' };
  LIST_FIELDS.forEach((key) => { form[key] = joinLines(checks[key]); });
  return form;
}

export function formToCase(form) {
  const checks = {};
  LIST_FIELDS.forEach((key) => {
    const list = splitLines(form[key]);
    if (list.length) checks[key] = list;
  });
  if (form.regex && form.regex.trim()) checks.regex = form.regex.trim();
  const steps = String(form.maxSteps ?? '').trim();
  if (steps !== '' && !Number.isNaN(Number(steps))) checks.max_steps = Number(steps);
  const item = { question: (form.question || '').trim(), checks, rubric: (form.rubric || '').trim(), note: (form.note || '').trim() };
  if (form.id) item.id = form.id;
  return item;
}

export function checkSummary(item) {
  const checks = item.checks || {};
  const parts = [];
  const count = (key, singular, plural) => {
    const n = (checks[key] || []).length;
    if (n) parts.push(`${singular} ${n} ${n === 1 ? plural[0] : plural[1]}`);
  };
  count('contains', 'includes', ['phrase', 'phrases']);
  count('contains_any', 'includes one of', ['phrase', 'phrases']);
  count('not_contains', 'avoids', ['phrase', 'phrases']);
  if (checks.regex) parts.push('matches a pattern');
  if ((checks.cites || []).length) parts.push(`cites ${checks.cites.join(', ')}`);
  if ((checks.tools_used || []).length) parts.push(`uses ${checks.tools_used.join(', ')}`);
  if ((checks.tools_avoided || []).length) parts.push(`avoids ${checks.tools_avoided.join(', ')}`);
  if (checks.max_steps !== undefined) parts.push(`at most ${checks.max_steps} steps`);
  if (item.rubric) parts.push('graded against a rubric');
  return parts.length ? parts : ['only has to be answered'];
}

// --- what to vary ---

export function variableFields(schema) {
  if (!schema) return [];
  return schema.fields.filter((f) => !f.reindex && !FIXED_SETTINGS.includes(f.key)
    && ['bool', 'choice', 'int', 'float', 'str'].includes(f.type));
}

// The values typed for a setting ("hybrid, mmr", "3, 6, 10", "true, false") as the kind it takes.
// Returns { values } or { error }.
export function parseValues(field, text) {
  const parts = (text || '').split(',').map((p) => p.trim()).filter((p) => p !== '');
  if (!parts.length) return { error: 'enter at least one value' };
  const values = [];
  for (const part of parts) {
    if (field.type === 'bool') {
      const lowered = part.toLowerCase();
      if (['true', 'on', 'yes'].includes(lowered)) values.push(true);
      else if (['false', 'off', 'no'].includes(lowered)) values.push(false);
      else return { error: `${part} isn't true or false` };
    } else if (field.type === 'int' || field.type === 'float') {
      const n = Number(part);
      if (Number.isNaN(n) || (field.type === 'int' && !Number.isInteger(n))) return { error: `${part} isn't ${field.type === 'int' ? 'a whole number' : 'a number'}` };
      if (field.min !== undefined && n < field.min) return { error: `${part} is below ${field.min}` };
      if (field.max !== undefined && n > field.max) return { error: `${part} is above ${field.max}` };
      values.push(n);
    } else if (field.type === 'choice') {
      const choice = (field.choices || []).find((c) => c.value === part || String(c.label).toLowerCase() === part.toLowerCase());
      if (!choice) return { error: `${part} isn't one of ${(field.choices || []).map((c) => c.value).join(', ')}` };
      values.push(choice.value);
    } else {
      values.push(part);
    }
  }
  return { values: values.filter((v, i) => values.indexOf(v) === i) };
}

export const describeOverrides = (overrides) => {
  const entries = Object.entries(overrides || {});
  return entries.length ? entries.map(([k, v]) => `${k} ${String(v)}`).join(' · ') : 'the chat as it is';
};

// A dimension's chosen values, toggled on or off
export function toggleDimensionValue(dimensions, key, value) {
  const found = dimensions.find((d) => d.key === key);
  if (!found) return [...dimensions, { key, values: [value] }];
  const has = found.values.includes(value);
  const values = has ? found.values.filter((v) => v !== value) : [...found.values, value];
  return values.length ? dimensions.map((d) => (d.key === key ? { ...d, values } : d)) : dimensions.filter((d) => d.key !== key);
}

const number = (text, fallback) => {
  const n = Number(text);
  return text === '' || text === null || text === undefined || Number.isNaN(n) ? fallback : n;
};

// The request body for planning or starting an experiment, from the form
export function buildSpec(form) {
  const spec = {
    name: (form.name || '').trim() || 'experiment',
    mode: form.mode,
    repeats: Math.max(1, Math.round(number(form.repeats, 1))),
    objective: { lambda: Math.max(0, number(form.lambda, 10)), mu: Math.max(0, number(form.mu, 0.01)) },
    budget: {},
    base: form.web ? {} : { web_search_enabled: false },
    dimensions: form.dimensions.filter((d) => d.values.length).map((d) => ({ key: d.key, values: d.values })),
    judge: true,
  };
  const cost = number(form.maxCost, 0);
  const runs = number(form.maxRuns, 0);
  if (cost > 0) spec.budget.max_cost = cost;
  if (runs > 0) spec.budget.max_runs = Math.round(runs);
  if (form.cases && form.cases.length) spec.cases = form.cases;
  return spec;
}

// --- results ---

export function tableRows(summary) {
  if (!summary) return [];
  return summary.variants.map((v, index) => ({
    ...v, baseline: index === 0, recommended: v.name === summary.recommended, best: v.name === summary.best,
  }));
}

// For each question and variant: how many of its runs passed
export function passGrid(experiment) {
  const questions = experiment.case_questions || {};
  const ids = Object.keys(questions);
  const cells = {};
  experiment.variants.forEach((variant) => {
    variant.runs.forEach((run) => {
      const row = (cells[run.case_id] = cells[run.case_id] || {});
      const cell = (row[variant.name] = row[variant.name] || { passed: 0, total: 0, runs: [] });
      cell.total += 1;
      cell.passed += run.grade.passed ? 1 : 0;
      cell.runs.push(run);
    });
  });
  return { cases: ids.map((id) => ({ id, question: questions[id] })), variants: experiment.variants.map((v) => v.name), cells };
}

export const cellTone = (cell) => {
  if (!cell) return 'none';
  if (cell.passed === cell.total) return 'pass';
  return cell.passed === 0 ? 'fail' : 'mixed';
};

// Weights in words, so λ and μ mean something. Success is a share of questions, so a weight is also a number of
// percentage points: with λ = 10 an extra cent per question costs 10 points of success, with μ = 0.01 a second costs 1.
const trim = (n) => (Number.isInteger(n) ? String(n) : n.toFixed(n < 1 ? 2 : 1));

export function weightsInWords(lambda, mu) {
  const parts = [];
  if (lambda > 0) parts.push(`a cent per question counts as ${trim(lambda)} points of success`);
  if (mu > 0) parts.push(`a second counts as ${trim(mu * 100)}`);
  return parts.length ? parts.join(', ') : 'only the score counts';
}
