import glob
import logging
import os
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Iterable, List, Optional

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from llm_config import get_llm
from local_embeddings import LocalEmbeddings

log = logging.getLogger(__name__)

_COLLECTION_NAME = "documents"
_ADD_BATCH = 2000          # Chroma refuses more than about 5,000 chunks in one call

# Guards the "check what's already indexed, then add only what's new" sequence
# so two uploads racing each other don't both decide the same file is new and
# redundantly re-summarize it. Chroma's own writes are safe to interleave
# (each add_documents call is a real incremental insert against the shared
# on-disk SQLite store, not a load-mutate-save-the-whole-thing cycle), so this
# lock is about avoiding wasted duplicate work, not about preventing corruption.
_index_lock = threading.Lock()

# Serializes construction of chromadb clients. chromadb caches System
# objects process-wide by path (SharedSystemClient), and building the first
# client for a given identifier isn't safe to race - two uploads calling
# _get_vectorstore for the same path at once (e.g. right after a reset
# empties the cache) can each create a separate System pointed at the same
# sqlite file, corrupting chromadb's client-side state ('RustBindingsAPI'
# object has no attribute 'bindings'). Every client construction and cache
# clear goes through this lock so that never happens.
_vectorstore_lock = threading.Lock()


def _get_vectorstore(chroma_db_path: str) -> Chroma:
    """
    Get a Chroma vectorstore handle. Cheap to call repeatedly - a fresh
    PersistentClient pointed at the same path sees whatever the most recent
    writer persisted, confirmed empirically, so there's no need to cache and
    invalidate a shared client instance across calls.

    Args:
        chroma_db_path: Path where the Chroma database is stored

    Returns:
        Chroma vectorstore instance
    """
    with _vectorstore_lock:
        client = chromadb.PersistentClient(path=chroma_db_path)
        return Chroma(client=client, collection_name=_COLLECTION_NAME, embedding_function=LocalEmbeddings())


def clear_vectorstore_cache() -> None:
    """
    Drop chromadb's process-wide cache of System objects keyed by path.

    Must be called after deleting a chroma_db directory out from under a
    live client (e.g. a reset that shutil.rmtrees it) - chromadb caches the
    System/connection for a given path across "fresh" PersistentClient(...)
    calls, so without this the next client built for that same path reuses
    a connection pointed at the now-deleted file and every write fails with
    "attempt to write a readonly database" (SQLITE_READONLY_DBMOVED).
    """
    with _vectorstore_lock:
        chromadb.api.client.SharedSystemClient.clear_system_cache()


def _text_splitter(markdown: bool = False, **options):
    """The splitter that cuts a document into pieces, at its headings first when `markdown`."""
    # Imported here because it loads torch and nltk: seconds that starting the server shouldn't have to wait for
    from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
    if markdown:
        return RecursiveCharacterTextSplitter.from_language(Language.MARKDOWN, **options)
    return RecursiveCharacterTextSplitter(**options)


def warm_up() -> None:
    """Load what the first search or upload needs, so that one doesn't wait for it."""
    _text_splitter()


def has_documents(chroma_db_path: str) -> bool:
    """
    Whether any documents are currently indexed.

    Args:
        chroma_db_path: Path where the Chroma database is stored

    Returns:
        True if at least one chunk is indexed
    """
    # Opening a Chroma client creates the folder, so a chat with no documents must not get that far
    if not os.path.isdir(chroma_db_path):
        return False
    vectorstore = _get_vectorstore(chroma_db_path)
    return len(vectorstore.get(limit=1, include=[])["ids"]) > 0


def list_documents(chroma_db_path: str, files_path: str) -> List[dict]:
    """
    List indexed documents with their chunk counts and upload dates.

    Args:
        chroma_db_path: Path where the Chroma database is stored
        files_path: Path to the folder containing the cached markdown files

    Returns:
        List of dicts with 'name', 'chunk_count', and 'uploaded_at' keys
    """
    if not os.path.isdir(chroma_db_path):
        return []
    vectorstore = _get_vectorstore(chroma_db_path)
    result = vectorstore.get(include=["metadatas"])

    # By file name, not path: a copied chat's chunks still name the folder they were copied from
    chunk_counts = Counter(os.path.basename(metadata.get('file_name') or 'Unknown') for metadata in result["metadatas"])

    documents = []
    for file_name, count in chunk_counts.items():
        own_file = os.path.join(files_path, file_name)
        uploaded_at = ""
        if os.path.exists(own_file):
            uploaded_at = datetime.fromtimestamp(os.path.getmtime(own_file)).isoformat()
        documents.append({
            'name': _display_name(file_name),
            'chunk_count': count,
            'uploaded_at': uploaded_at
        })

    documents.sort(key=lambda d: d['name'].lower())
    return documents


def delete_document(name: str, chroma_db_path: str, files_path: str) -> bool:
    """
    Delete a single document's chunks from the Chroma collection and remove
    its cached markdown file. Unlike FAISS, an empty collection is a valid
    persisted state, so there's no special-case cleanup needed when the last
    document is removed.

    Args:
        name: Display name of the document (matches what list_documents returns)
        chroma_db_path: Path where the Chroma database is stored
        files_path: Path to the folder containing the cached markdown files

    Returns:
        True if the document was found and deleted, False if it wasn't found
    """
    if not os.path.isdir(chroma_db_path):
        return False
    target_filename = f"{name}.md"
    vectorstore = _get_vectorstore(chroma_db_path)

    # Match by basename rather than a reconstructed full path: a chat cloned
    # via shutil.copytree keeps the source chat's original file_name paths
    # baked into its copied Chroma metadata, so this chat's own files_path
    # never equals what's stored there even though the document is present.
    with _index_lock:
        ids_to_delete = _chunk_ids_of(vectorstore, {target_filename})
        if not ids_to_delete:
            return False

        vectorstore.delete(ids=ids_to_delete)

    target_path = os.path.join(files_path, target_filename)
    if os.path.exists(target_path):
        os.remove(target_path)

    return True


# --- Small-to-big retrieval ---------------------------------------------------------------------------
#
# Chunks are small (about 1200 characters) so the match is precise: a question about one clause finds that
# clause, not a whole chapter. But a small chunk read alone loses where it came from: which section, what
# came just before. So the search runs over the small chunks ("children"), and each hit is then widened to the
# larger piece of the same document it sits in ("parent") before the model reads it.
#
# A parent is not stored. It is worked out from the document's own Markdown file (kept in the chat's files
# folder) by splitting it into sections of about PARENT_CHUNK_SIZE characters, preferring heading and paragraph
# boundaries. A child already records where it starts in that file (`start_index`), which is all that links
# it to its parent. Doing it at query time means chats indexed before this existed get it too, with nothing
# re-embedded, and the index itself is unchanged.

PARENT_CHUNK_SIZE = 3000        # target size of a section, in characters
PARENT_MAX_CHARS = 4000         # the most one result is widened to (a section plus a child that overhangs it)
PARENT_TOTAL_CHARS = 9000       # the most all results together are widened to, so the model's prompt stays bounded

_SPANS_CACHE_LIMIT = 32
_spans_cache: "OrderedDict[tuple, list]" = OrderedDict()
_spans_lock = threading.Lock()


@dataclass
class ParentContext:
    """One piece of context for the model: a parent section, and the matched chunks that led to it."""
    name: str                   # document name, without .md
    text: str
    start: int                  # where `text` starts and ends in the document, in characters
    end: int
    total: int                  # length of the whole document (0 when it could not be read)
    children: list              # the retrieved chunks inside this piece, best match first
    expanded: bool = True       # False: the document couldn't be read, so `text` is just the matched chunk


def _split_into_sections(text: str, size: int = PARENT_CHUNK_SIZE) -> List[tuple]:
    """(start, end) of each section of a Markdown text, in order, without overlap."""
    splitter = _text_splitter(markdown=True, chunk_size=size, chunk_overlap=0, add_start_index=True,
    )
    return [(d.metadata["start_index"], d.metadata["start_index"] + len(d.page_content))
            for d in splitter.create_documents([text])]


def _sections_of(path: str, text: str, size: int = PARENT_CHUNK_SIZE) -> List[tuple]:
    """A document's sections, remembered until the file changes (splitting a long document takes a moment)."""
    try:
        stat = os.stat(path)
        key = (path, stat.st_mtime_ns, stat.st_size, size)
    except OSError:
        return _split_into_sections(text, size)
    with _spans_lock:
        if key in _spans_cache:
            _spans_cache.move_to_end(key)
            return _spans_cache[key]
    sections = _split_into_sections(text, size)
    with _spans_lock:
        _spans_cache[key] = sections
        while len(_spans_cache) > _SPANS_CACHE_LIMIT:
            _spans_cache.popitem(last=False)
    return sections


def _read_markdown(path: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except (OSError, UnicodeDecodeError):
        return None


def _display_name(file_name: str) -> str:
    name = os.path.basename(file_name or "") or "unknown"
    return name[:-3] if name.endswith(".md") else name


def _span_of_chunk(doc, text: str):
    """Where a retrieved chunk sits in the document, or None if the file no longer matches what was indexed."""
    start, length = doc.metadata.get("start_index"), doc.metadata.get("chunk_length")
    if not isinstance(start, int) or not isinstance(length, int) or length <= 0 or start < 0 or start + length > len(text):
        return None
    # The stored chunk is "summary\nchunk text". If the file at these offsets isn't that chunk, it has changed.
    return (start, start + length) if doc.page_content.endswith(text[start:start + length]) else None


def _window(section: tuple, spans: List[tuple], limit: int) -> tuple:
    """
    The part of the document to show for a section: all of it plus any matched chunk that hangs over its edge,
    or, when that is more than `limit`, `limit` characters centred on the best match.
    """
    lo = min([section[0]] + [s for s, _ in spans])
    hi = max([section[1]] + [e for _, e in spans])
    if hi - lo <= limit:
        return lo, hi
    first_start, first_end = spans[0]
    start = (first_start + first_end) // 2 - limit // 2
    start = max(lo, min(start, hi - limit))
    return start, start + limit


def _neighbor_region(span: tuple, spans: List[tuple], count: int) -> tuple:
    """From `count` chunks before the chunk at `span` to `count` chunks after it (all of them in `spans`, in order)."""
    index = next((i for i, (start, _) in enumerate(spans) if start == span[0]), None)
    if index is None:
        return span
    return spans[max(0, index - count)][0], spans[min(len(spans) - 1, index + count)][1]


def expand_to_parents(children: list, files_path: str, parent_max_chars: int = PARENT_MAX_CHARS,
                      total_chars: int = PARENT_TOTAL_CHARS, parent_size: int = PARENT_CHUNK_SIZE,
                      mode: str = "section", neighbors: int = 1, chunk_spans: Optional[dict] = None) -> List[ParentContext]:
    """
    Widen retrieved chunks to the text around them.

    `mode` says how far: "section" (the default) is the section the chunk sits in, "neighbors" is `neighbors` chunks
    either side of it (`chunk_spans` maps each file's name to the (start, end) of all its chunks, in order), and
    "document" is the whole file, as far as `parent_max_chars` allows.

    Results come back in the order of the best chunk in each. Chunks whose surroundings overlap become one result, so
    the model never reads the same passage twice. A chunk whose document can't be read, or has changed since it
    was indexed, comes back as itself (`expanded=False`): widening is a bonus, never a reason to lose a hit.
    """
    texts: dict = {}
    groups: List[dict] = []         # in the order of the best chunk in each
    for child in children:
        name = _display_name(child.metadata.get("file_name"))
        base_name = os.path.basename(child.metadata.get("file_name") or "") or "?"
        path = os.path.join(files_path, base_name)
        if path not in texts:
            texts[path] = _read_markdown(path)
        text = texts[path]
        span = _span_of_chunk(child, text) if text is not None else None
        if span is None:
            groups.append({"name": name, "children": [child], "spans": [], "path": path})
            continue
        if mode == "document":
            region = (0, len(text))
        elif mode == "neighbors" and chunk_spans and base_name in chunk_spans:
            region = _neighbor_region(span, chunk_spans[base_name], neighbors)
        else:
            sections = _sections_of(path, text, parent_size)
            middle = (span[0] + span[1]) // 2
            region = sections[max((i for i, (s, _) in enumerate(sections) if s <= middle), default=0)]
        for group in groups:
            if group["path"] == path and group["spans"] and region[0] < group["section"][1] and group["section"][0] < region[1]:
                group["children"].append(child)
                group["spans"].append(span)
                group["section"] = (min(group["section"][0], region[0]), max(group["section"][1], region[1]))
                break
        else:
            groups.append({"name": name, "children": [child], "spans": [span], "path": path, "section": region})

    results: List[ParentContext] = []
    remaining = total_chars
    for group in groups:
        children_here = group["children"]
        text = texts[group["path"]]
        total = len(text) if text is not None else 0
        if group["spans"]:
            limit = min(parent_max_chars, remaining)
            first_length = group["spans"][0][1] - group["spans"][0][0]
            if limit >= first_length:
                start, end = _window(group["section"], group["spans"], limit)
                results.append(ParentContext(group["name"], text[start:end], start, end, total, children_here))
                remaining -= end - start
                # Remembered on each chunk, so a citation can show the whole section the model read as well as the match
                for child in children_here:
                    child.metadata["parent_start"], child.metadata["parent_end"] = start, end
                continue
        # Not widened: no readable document, or no room left for even the matched chunk
        own = children_here[0].page_content
        results.append(ParentContext(group["name"], own, 0, 0, total, children_here, expanded=False))
        remaining -= min(len(own), 1500)
    return results


def parents_text(contexts: List[ParentContext], location: bool = True) -> str:
    """The widened results as one block of text for a prompt, each labelled with the document and, if `location`, where in it."""
    blocks = []
    for ctx in contexts:
        label = f'From "{ctx.name}"' + (f" (characters {ctx.start}-{ctx.end} of {ctx.total})" if ctx.expanded and location else "")
        blocks.append(f"{label}:\n{ctx.text}")
    return "\n\n".join(blocks)


def index_documents(
    md_folder_path: str,
    chroma_db_path: str = "chroma_db",
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
    progress_callback=None,
    splitter: str = "recursive",
    summary_line: bool = True,
    replace: Iterable[str] = (),
    ask: Optional[Callable[[str], str]] = None,
    vectors: Optional[dict] = None,
    embedding_progress: Optional[Callable[[int, int], None]] = None,
    before_saving: Optional[Callable[[], None]] = None,
):
    """
    Ensure every .md file in md_folder_path is embedded in the Chroma
    collection, adding only whichever files aren't indexed yet.

    The slow part - chunking and per-chunk AI summarization - runs without
    holding any lock, so concurrent chat queries aren't blocked for the whole
    indexing duration.

    Args:
        md_folder_path: Path to the folder containing markdown files
        chroma_db_path: Path where the Chroma database will be stored
        chunk_size: Size of text chunks in characters
        chunk_overlap: Overlap between chunks in characters
        progress_callback: optional callable(current_chunk, total_chunks, file_name)
            invoked after each chunk is summarized, for progress reporting
        splitter: "recursive" cuts at paragraphs, then sentences; "markdown" cuts at headings first
        summary_line: put a model-written summary in front of each chunk (one model call per chunk)
        replace: names of .md files whose text has just changed. They are indexed again even though the
            collection has them, and their old chunks are removed once the new ones are in
        ask: puts a prompt to the model that writes the summaries (default: the app's own provider)
        vectors: if given, the chunks' vectors are worked out into this dict before anything is saved, and those already
            in it are used as they are. Keep it to go on later from where a stopped run got to
        embedding_progress: called as (done, total) before each batch of those vectors
        before_saving: called once, right before the index is changed

    The three callbacks may raise to stop: until the index is changed there is nothing to undo.
    """
    md_files = sorted(glob.glob(os.path.join(md_folder_path, "*.md")))
    if not md_files:
        raise ValueError(f"No .md files found in {md_folder_path}")

    vectorstore = _get_vectorstore(chroma_db_path)
    replace = {os.path.basename(name) for name in replace}

    with _index_lock:
        # By file name, not path: a chat cloned from another (or branched) has
        # chunks that still name the original's folder.
        indexed = {os.path.basename(m.get('file_name') or "") for m in vectorstore.get(include=["metadatas"])["metadatas"]}

    new_files = [f for f in md_files if os.path.basename(f) not in indexed or os.path.basename(f) in replace]
    if not new_files:
        log.info("nothing new to index in %s", md_folder_path)
        return

    log.info("indexing %d file(s): %s", len(new_files), ", ".join(os.path.basename(f) for f in new_files))
    started = time.time()
    texts = _process_markdown_files(new_files, chunk_size, chunk_overlap, progress_callback, splitter, summary_line, ask)
    if not texts:
        raise ValueError("no text was found in " + ", ".join(os.path.basename(f)[:-3] for f in new_files))

    if vectors is not None:
        vectorstore.embeddings.prepare([chunk.page_content for chunk in texts], vectors, embedding_progress)
    if before_saving:
        before_saving()

    with _index_lock:
        outdated = _chunk_ids_of(vectorstore, replace & indexed) if replace & indexed else []
        added: List[str] = []
        try:
            for start in range(0, len(texts), _ADD_BATCH):
                added += vectorstore.add_documents(texts[start:start + _ADD_BATCH]) or []
        except Exception:
            if added:
                vectorstore.delete(ids=added)       # all of it or none of it
            raise
        if outdated:
            vectorstore.delete(ids=outdated)
    log.info("indexed %d chunk(s) in %.1fs", len(texts), time.time() - started)


def _chunk_ids_of(vectorstore, file_names) -> List[str]:
    """The ids of every chunk that came from one of these files (matched by name, see index_documents)."""
    existing = vectorstore.get(include=["metadatas"])
    return [id_ for id_, metadata in zip(existing["ids"], existing["metadatas"])
            if os.path.basename(metadata.get("file_name") or "") in file_names]


def _process_markdown_files(md_files: List[str], chunk_size: int, chunk_overlap: int, progress_callback=None,
                            splitter: str = "recursive", summary_line: bool = True,
                            ask: Optional[Callable[[str], str]] = None) -> List:
    """
    Load, chunk, and contextually summarize a set of markdown files.

    Args:
        md_files: Paths to the .md files to process
        chunk_size: Size of text chunks in characters
        chunk_overlap: Overlap between chunks in characters
        progress_callback: optional callable(current_chunk, total_chunks, file_name)
            invoked after each chunk is summarized

    Returns:
        List of chunked, summary-enhanced Document objects ready to embed
    """
    documents = []
    for md_file in md_files:
        with open(md_file, "r", encoding="utf-8") as f:
            documents.append(Document(page_content=f.read(), metadata={"file_name": md_file}))

    options = {"chunk_size": chunk_size, "chunk_overlap": chunk_overlap, "add_start_index": True}
    texts = _text_splitter(markdown=splitter == "markdown", **options).split_documents(documents)

    # Taken before any summary is added, so a chunk's neighbours are the document's own words
    originals = [(chunk.metadata["file_name"], chunk.page_content) for chunk in texts]
    for i, chunk in enumerate(texts):
        file_name, content = originals[i]
        if summary_line:
            around = originals[max(0, i - 1):i] + originals[i + 1:i + 2]
            surrounding = "\n\n".join(text for name, text in around if name == file_name)
            chunk.page_content = f"{_summarize_chunk(content, surrounding, os.path.basename(file_name), ask)}\n{content}"
        chunk.metadata = {
            'file_name': file_name,
            'word_count': len(content.split()),
            # Preserved so the frontend can highlight the exact source span -
            # start_index comes from RecursiveCharacterTextSplitter(add_start_index=True)
            # and refers to the original (pre-summary) chunk text.
            'start_index': chunk.metadata.get('start_index', 0),
            'chunk_length': len(content),
        }
        log.debug("chunk %d/%d of %s", i + 1, len(texts), os.path.basename(file_name))
        if progress_callback:
            progress_callback(i + 1, len(texts), os.path.basename(file_name))
    return texts


def _summarize_chunk(chunk_text, surrounding_text, file_name, ask=None):
    """
    Generate a summary for a text chunk using the configured LLM.

    Args:
        chunk_text: The text chunk to summarize
        surrounding_text: Text from surrounding chunks for context
        file_name: Name of the source file
        ask: puts a prompt to a model and returns its text (default: the app's own provider)

    Returns:
        Generated summary string
    """
    prompt = f"""
    You are given a text chunk from a document. Below is the chunk content, the surrounding chunks, and the file name.

    Chunk Content:
    {chunk_text}

    Surrounding Chunks:
    {surrounding_text}

    File Name:
    {file_name}

    Please provide a concise summary of the chunk content in the context of the surrounding chunks and the file name. Do not include any additional information or formatting.
    """

    if ask is not None:
        return ask(prompt)

    llm = get_llm(
        temperature=0.1,
        streaming=False,
        num_predict=1000  # Only used by Ollama
    )

    response = llm.invoke(prompt)
    return response.content
