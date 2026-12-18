// Helpers for the settings screen. The backend's schema (GET /settings/schema) says what every setting is: its
// type, default, range, help and what it depends on. Everything here is plain data in, plain data out, so the
// rules (what is shown, what counts as changed, what is valid) can be tested without drawing anything.

export const ALL_TABS = 'all';

// Groups in the order the schema lists them, each with its fields
export function fieldsByGroup(schema) {
  if (!schema) return [];
  return schema.groups.map((group) => ({ ...group, fields: schema.fields.filter((f) => f.group === group.key) }));
}

// Same value, whatever shape: lists and maps are compared by content, numbers by value
export function sameValue(a, b) {
  if (a === b) return true;
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((item, i) => sameValue(item, b[i]));
  if (a && b && typeof a === 'object' && typeof b === 'object' && !Array.isArray(a) && !Array.isArray(b)) {
    const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
    return [...keys].every((key) => sameValue(a[key], b[key]));
  }
  return false;
}

export const valueOf = (field, values) => (values && values[field.key] !== undefined ? values[field.key] : field.default);

export const isModified = (field, values) => !sameValue(valueOf(field, values), field.default);

export const modifiedFields = (schema, values) => (schema ? schema.fields.filter((f) => isModified(f, values)) : []);

// How many settings in each group (and in all) differ from the defaults
export function modifiedCounts(schema, values) {
  const counts = { [ALL_TABS]: 0 };
  modifiedFields(schema, values).forEach((f) => {
    counts[f.group] = (counts[f.group] || 0) + 1;
    counts[ALL_TABS] += 1;
  });
  return counts;
}

// A setting that only matters while another has a certain value is hidden otherwise (requires: {key: [values]})
export function isActive(field, values) {
  if (!field.requires) return true;
  return Object.entries(field.requires).every(([key, allowed]) => {
    const current = values && values[key] !== undefined ? values[key] : undefined;
    return allowed.includes(current);
  });
}

// Which setting a dependent one is waiting on, in words: "needs method: mmr"
export function requirementNote(field, schema) {
  if (!field.requires) return '';
  return Object.entries(field.requires).map(([key, allowed]) => {
    const other = schema.fields.find((f) => f.key === key);
    const name = other ? other.label : key;
    const labels = allowed.map((value) => {
      const choice = (other?.choices || []).find((c) => c.value === value);
      if (choice) return choice.label;
      if (value === true) return 'on';
      if (value === false) return 'off';
      return String(value);
    });
    return `only when ${name} is ${labels.join(' or ')}`;
  }).join(', ');
}

// Why a setting has no effect with the model provider in use, or '' when it does
export function unsupportedReason(field, provider) {
  if (!field.providers || !provider) return '';
  return field.providers.includes(provider) ? '' : field.unsupported_reason || 'not used with this provider';
}

export function matchesFilter(field, text) {
  const needle = (text || '').trim().toLowerCase();
  if (!needle) return true;
  const haystack = [field.key, field.label, field.help, ...(field.choices || []).map((c) => `${c.label} ${c.help || ''}`)]
    .join(' ').toLowerCase();
  return needle.split(/\s+/).every((word) => haystack.includes(word));
}

// What a tab shows: fields in its group (or all of them while filtering), filtered, with the advanced ones only
// when asked for or when they have been changed (a changed setting is never hidden)
export function visibleFields(schema, values, { tab, filter = '', showAdvanced = false }) {
  const filtering = !!(filter || '').trim();
  return schema.fields.filter((f) => {
    if (!filtering && f.group !== tab) return false;
    if (!matchesFilter(f, filter)) return false;
    if (f.advanced && !showAdvanced && !filtering && !isModified(f, values)) return false;
    return true;
  });
}

export const advancedCount = (schema, values, tab) => (
  schema.fields.filter((f) => f.group === tab && f.advanced && !isModified(f, values)).length
);

// --- reading what was typed ---

export const listToText = (list) => (Array.isArray(list) ? list.join('\n') : '');
export const textToList = (text) => (text || '').split('\n').map((line) => line.trim()).filter(Boolean);

const rangeText = (field) => {
  const unit = field.unit ? ` ${field.unit}` : '';
  if (field.min !== undefined && field.max !== undefined) return `${field.min} to ${field.max}${unit}`;
  return '';
};
export { rangeText };

// Turn what is in a field's input into its value, or say why it can't be. `raw` is a string for text and number
// inputs. Nothing here replaces the server's check; it only saves a round trip for the obvious mistakes.
export function parseInput(field, raw) {
  if (field.type === 'int' || field.type === 'float') {
    const trimmed = String(raw).trim();
    if (trimmed === '' || Number.isNaN(Number(trimmed))) return { error: 'enter a number' };
    const value = Number(trimmed);
    if (field.type === 'int' && !Number.isInteger(value)) return { error: 'enter a whole number' };
    if (field.min !== undefined && value < field.min) return { error: `at least ${field.min}` };
    if (field.max !== undefined && value > field.max) return { error: `at most ${field.max}` };
    return { value };
  }
  if (field.type === 'str') {
    const value = String(raw).trim();
    if (field.max_length && value.length > field.max_length) return { error: `at most ${field.max_length} characters` };
    return { value };
  }
  if (field.type === 'text') {
    const value = String(raw);
    if (field.max_length && value.length > field.max_length) return { error: `${value.length} of ${field.max_length} characters` };
    return { value };
  }
  if (field.type === 'list') {
    const value = textToList(raw);
    if (field.max_items && value.length > field.max_items) return { error: `at most ${field.max_items} lines` };
    const long = field.max_item_length && value.find((item) => item.length > field.max_item_length);
    if (long) return { error: `each line at most ${field.max_item_length} characters` };
    return { value: [...new Set(value)] };
  }
  return { value: raw };
}

// The text a field's input starts with
export function inputText(field, values) {
  const value = valueOf(field, values);
  if (field.type === 'list') return listToText(value);
  return value === undefined || value === null ? '' : String(value);
}

// --- tools ---

// "turned off" is stored as the tools that are off; the screen shows which are on
export const toolIsOn = (field, values, tool) => !valueOf(field, values).includes(tool);

export function toggleTool(field, values, tool, on) {
  const off = new Set(valueOf(field, values));
  if (on) off.delete(tool);
  else off.add(tool);
  return field.choices.map((c) => c.value).filter((name) => off.has(name));
}

export function setMapValue(field, values, key, choice) {
  const next = { ...valueOf(field, values) };
  if (choice === 'inherit') delete next[key];
  else next[key] = choice;
  return next;
}

export const mapValue = (field, values, key) => valueOf(field, values)[key] || 'inherit';

// --- the index ---

// Settings that only take effect when the documents are indexed again, and have been changed from what is saved
export function reindexChanges(schema, saved, draft) {
  return schema.fields.filter((f) => f.reindex && !sameValue(valueOf(f, saved), valueOf(f, draft)));
}

// How the index compares with the chunking settings, in a sentence
export function indexVerdict(report) {
  if (!report) return null;
  if (report.rebuilding) return { state: 'busy', text: 'documents are being processed' };
  if (!report.built || report.built.length === 0) return { state: 'empty', text: 'nothing is indexed yet' };
  if (report.stale.length === 0) return { state: 'ok', text: 'the index matches these settings' };
  const names = report.stale.map((s) => s.name);
  const shown = names.length > 3 ? `${names.slice(0, 3).join(', ')} and ${names.length - 3} more` : names.join(', ');
  return { state: 'stale', text: `${report.stale.length} of ${report.built.length} documents were indexed with other chunking (${shown})` };
}

export function rebuildCost(report) {
  if (!report || !report.estimate) return '';
  const { chunks, model_calls: calls } = report.estimate;
  const parts = [`about ${chunks} chunks to embed`];
  if (calls) parts.push(`${calls} model calls for summary lines`);
  return parts.join(', ');
}

// --- saving, exporting, importing ---

export function exportPayload(values) {
  return { athena_settings: 1, settings: values };
}

// Read an exported file. Keeps the keys the schema knows and says which it didn't recognise.
export function parseImport(text, schema) {
  let data;
  try {
    data = JSON.parse(text);
  } catch (error) {
    return { error: 'that is not a JSON file' };
  }
  const settings = data && typeof data === 'object' && data.athena_settings === 1 ? data.settings : null;
  if (!settings || typeof settings !== 'object' || Array.isArray(settings)) {
    return { error: 'that is not an exported Athena settings file' };
  }
  const known = new Set(schema.fields.map((f) => f.key));
  const accepted = {};
  const ignored = [];
  Object.entries(settings).forEach(([key, value]) => {
    if (known.has(key)) accepted[key] = value;
    else ignored.push(key);
  });
  return { settings: accepted, ignored };
}

// Server errors ([{field, message}]) as { field: message }
export function errorsByField(detail) {
  if (!Array.isArray(detail)) return {};
  return Object.fromEntries(detail.filter((e) => e && e.field).map((e) => [e.field, e.message]));
}

export function formatValue(field, value) {
  if (value === '' || value === undefined || value === null) return 'default';
  if (Array.isArray(value)) return value.length ? value.join(', ') : 'none';
  if (typeof value === 'object') return Object.entries(value).map(([k, v]) => `${k}: ${v}`).join(', ') || 'none';
  if (typeof value === 'boolean') return value ? 'on' : 'off';
  const choice = (field.choices || []).find((c) => c.value === value);
  if (choice) return choice.label;
  return field.unit ? `${value} ${field.unit}` : String(value);
}

// The settings that differ from the defaults, for the info panel: "temperature 0.7"
export function changedSummary(schema, values) {
  return modifiedFields(schema, values).map((f) => ({ key: f.key, label: f.label, value: formatValue(f, valueOf(f, values)), group: f.group }));
}
