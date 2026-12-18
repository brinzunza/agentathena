import { highlightParts } from './sourceHighlight';

const text = 'abcdefghijklmnopqrstuvwxyz';

const joined = (parts) => parts.before + parts.lead + parts.chunk + parts.trail + parts.after;

describe('highlightParts', () => {
  test('marks the chunk alone when there is no section', () => {
    const parts = highlightParts(text, 10, 4);
    expect(parts).toEqual({ before: 'abcdefghij', lead: '', chunk: 'klmn', trail: '', after: 'opqrstuvwxyz', hasSection: false });
  });

  test('marks the section around the chunk as well', () => {
    const parts = highlightParts(text, 10, 4, 6, 20);
    expect(parts.before).toBe('abcdef');
    expect(parts.lead).toBe('ghij');
    expect(parts.chunk).toBe('klmn');
    expect(parts.trail).toBe('opqrst');
    expect(parts.after).toBe('uvwxyz');
    expect(parts.hasSection).toBe(true);
  });

  test('every piece together is the whole document, in order', () => {
    expect(joined(highlightParts(text, 10, 4, 6, 20))).toBe(text);
    expect(joined(highlightParts(text, 10, 4))).toBe(text);
    expect(joined(highlightParts(text, 20, 50, 0, 100))).toBe(text);
  });

  test('a section that does not contain the chunk is stretched to hold it', () => {
    const parts = highlightParts(text, 10, 4, 12, 20);
    expect(parts.chunk).toBe('klmn');
    expect(parts.lead).toBe('');           // the section now starts at the chunk
    expect(parts.trail).toBe('opqrst');
    expect(parts.hasSection).toBe(true);
    expect(joined(parts)).toBe(text);
  });

  test('a section that sits inside the chunk adds nothing to it', () => {
    expect(highlightParts(text, 10, 4, 12, 13).hasSection).toBe(false);
  });

  test('a section that is only the chunk is not drawn as a section', () => {
    expect(highlightParts(text, 10, 4, 10, 14).hasSection).toBe(false);
  });

  test('a section past the end of the document stops at the end', () => {
    const parts = highlightParts(text, 20, 3, 18, 500);
    expect(parts.trail).toBe('xyz');
    expect(parts.after).toBe('');
  });

  test('an unusable section is ignored, an unusable chunk gives nothing', () => {
    expect(highlightParts(text, 10, 4, 'x', null).hasSection).toBe(false);
    expect(highlightParts(text, 10, 4, 14, 6).hasSection).toBe(false);
    expect(highlightParts(text, undefined, 4)).toBeNull();
    expect(highlightParts(text, 10, 0)).toBeNull();
    expect(highlightParts(text, 99, 4)).toBeNull();
    expect(highlightParts(null, 1, 2)).toBeNull();
  });
});
