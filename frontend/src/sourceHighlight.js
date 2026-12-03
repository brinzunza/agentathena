// What the document viewer marks when a citation is opened.
//
// A citation names the small chunk that matched the question. When the model was also given the larger section
// around it (small-to-big retrieval, app/document_processor.py), the citation carries that section's position too.
// The viewer shows both: the whole section lightly shaded, and the chunk inside it marked more strongly.
//
// `highlightParts` cuts the document into the pieces the viewer renders:
//   before | [ lead | chunk | trail ] | after        (the bracketed part is the section, when there is one)
// It returns null when there is no usable chunk to mark, and then the viewer shows the document plain.

const isPosition = (value) => Number.isInteger(value) && value >= 0;

export function highlightParts(content, startIndex, length, parentStart, parentEnd) {
  if (typeof content !== 'string' || !isPosition(startIndex) || !Number.isInteger(length) || length <= 0) return null;
  const chunkStart = Math.min(startIndex, content.length);
  const chunkEnd = Math.min(startIndex + length, content.length);
  if (chunkEnd <= chunkStart) return null;

  // The section always contains the chunk, even if the two were recorded slightly out of step
  const hasSection = isPosition(parentStart) && Number.isInteger(parentEnd) && parentEnd > parentStart;
  const sectionStart = hasSection ? Math.min(parentStart, chunkStart) : chunkStart;
  const sectionEnd = hasSection ? Math.min(Math.max(parentEnd, chunkEnd), content.length) : chunkEnd;

  return {
    before: content.slice(0, sectionStart),
    lead: content.slice(sectionStart, chunkStart),
    chunk: content.slice(chunkStart, chunkEnd),
    trail: content.slice(chunkEnd, sectionEnd),
    after: content.slice(sectionEnd),
    hasSection: hasSection && (sectionStart < chunkStart || sectionEnd > chunkEnd),
  };
}
