import os
import glob
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

import chromadb
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from langchain_nomic.embeddings import NomicEmbeddings
from llm_config import get_llm

_COLLECTION_NAME = "documents"

# Guards the "check what's already indexed, then add only what's new" sequence
# so two uploads racing each other don't both decide the same file is new and
# redundantly re-summarize it. Chroma's own writes are safe to interleave
# (each add_documents call is a real incremental insert against the shared
# on-disk SQLite store, not a load-mutate-save-the-whole-thing cycle), so this
# lock is about avoiding wasted duplicate work, not about preventing corruption.
_index_lock = threading.Lock()

# Serializes every call into the local embedding model. NomicEmbeddings
# (inference_mode="local") runs on gpt4all's llama.cpp backend, which is not
# safe to call from two threads at once - observed firsthand: a chat query's
# embed_query racing an upload's embed_documents crashed the entire process
# with `GGML_ASSERT: backend_embd != nullptr`, not just raised a Python
# exception. Every embedding call in this app - indexing or retrieval - goes
# through _LockedEmbeddings so that's no longer possible regardless of which
# code path (upload, chat, LangGraph retriever node) triggers it.
_embedding_lock = threading.Lock()


class _LockedEmbeddings(Embeddings):
    """Wraps an embeddings model so embed calls are serialized process-wide."""

    def __init__(self, inner):
        self._inner = inner

    def embed_documents(self, texts):
        with _embedding_lock:
            return self._inner.embed_documents(texts)

    def embed_query(self, text):
        with _embedding_lock:
            return self._inner.embed_query(text)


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
    embedding_model = _LockedEmbeddings(
        NomicEmbeddings(model="nomic-embed-text-v1.5", inference_mode="local")
    )
    with _vectorstore_lock:
        client = chromadb.PersistentClient(path=chroma_db_path)
        return Chroma(client=client, collection_name=_COLLECTION_NAME, embedding_function=embedding_model)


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


def has_documents(chroma_db_path: str) -> bool:
    """
    Whether any documents are currently indexed.

    Args:
        chroma_db_path: Path where the Chroma database is stored

    Returns:
        True if at least one chunk is indexed
    """
    vectorstore = _get_vectorstore(chroma_db_path)
    result = vectorstore.get(include=[])
    return len(result["ids"]) > 0


def list_documents(chroma_db_path: str, files_path: str) -> List[dict]:
    """
    List indexed documents with their chunk counts and upload dates.

    Args:
        chroma_db_path: Path where the Chroma database is stored
        files_path: Path to the folder containing the cached markdown files

    Returns:
        List of dicts with 'name', 'chunk_count', and 'uploaded_at' keys
    """
    vectorstore = _get_vectorstore(chroma_db_path)
    result = vectorstore.get(include=["metadatas"])

    chunk_counts: dict = {}
    for metadata in result["metadatas"]:
        source = metadata.get('file_name', 'Unknown')
        chunk_counts[source] = chunk_counts.get(source, 0) + 1

    documents = []
    for source, count in chunk_counts.items():
        name = os.path.basename(source)
        if name.endswith('.md'):
            name = name[:-3]
        uploaded_at = ""
        if os.path.exists(source):
            uploaded_at = datetime.fromtimestamp(os.path.getmtime(source)).isoformat()
        documents.append({
            'name': name,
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
    target_filename = f"{name}.md"
    vectorstore = _get_vectorstore(chroma_db_path)

    # Match by basename rather than a reconstructed full path: a chat cloned
    # via shutil.copytree keeps the source chat's original file_name paths
    # baked into its copied Chroma metadata, so this chat's own files_path
    # never equals what's stored there even though the document is present.
    with _index_lock:
        existing = vectorstore.get(include=["metadatas"])
        ids_to_delete = [
            id_ for id_, metadata in zip(existing["ids"], existing["metadatas"])
            if os.path.basename(metadata.get("file_name", "")) == target_filename
        ]

        if not ids_to_delete:
            return False

        vectorstore.delete(ids=ids_to_delete)

    target_path = os.path.join(files_path, target_filename)
    if os.path.exists(target_path):
        os.remove(target_path)

    return True


def get_retriever(chroma_db_path: str = "chroma_db", top_k: int = 3):
    """
    Get a retriever over the existing Chroma collection for querying.

    Args:
        chroma_db_path: Path where the Chroma database is stored
        top_k: Number of top documents to retrieve

    Returns:
        Configured retriever instance

    Raises:
        ValueError: if no documents have been indexed yet
    """
    if not has_documents(chroma_db_path):
        raise ValueError(f"No documents found at {chroma_db_path}")

    vectorstore = _get_vectorstore(chroma_db_path)
    return vectorstore.as_retriever(search_kwargs={"k": top_k})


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
    splitter = RecursiveCharacterTextSplitter.from_language(
        Language.MARKDOWN, chunk_size=size, chunk_overlap=0, add_start_index=True,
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
):
    """
    Ensure every .md file in md_folder_path is embedded in the Chroma
    collection, adding only whichever files aren't indexed yet.

    The slow part - chunking and per-chunk AI summarization - runs without
    holding any lock, so concurrent chat queries (get_retriever) aren't
    blocked for the whole indexing duration.

    Args:
        md_folder_path: Path to the folder containing markdown files
        chroma_db_path: Path where the Chroma database will be stored
        chunk_size: Size of text chunks in characters
        chunk_overlap: Overlap between chunks in characters
        progress_callback: optional callable(current_chunk, total_chunks, file_name)
            invoked after each chunk is summarized, for progress reporting
        splitter: "recursive" cuts at paragraphs, then sentences; "markdown" cuts at headings first
        summary_line: put a model-written summary in front of each chunk (one model call per chunk)
    """
    print(f"\n--- INDEX_DOCUMENTS START ---")
    print(f"MD folder path: {md_folder_path}")
    print(f"Chroma DB path: {chroma_db_path}")
    print(f"Chunk size: {chunk_size}, overlap: {chunk_overlap}")

    md_files = glob.glob(os.path.join(md_folder_path, "*.md"))
    print(f"Found {len(md_files)} markdown files: {[os.path.basename(f) for f in md_files]}")

    if not md_files:
        raise ValueError(f"No .md files found in {md_folder_path}")

    vectorstore = _get_vectorstore(chroma_db_path)

    with _index_lock:
        result = vectorstore.get(include=["metadatas"])
        # By file name, not path: a chat cloned from another (or branched) has
        # chunks that still name the original's folder.
        indexed_sources = {os.path.basename(m.get('file_name') or "") for m in result["metadatas"]}

    new_files = [f for f in md_files if os.path.basename(f) not in indexed_sources]

    if not new_files:
        print("No new files to index")
        print(f"--- INDEX_DOCUMENTS END ---\n")
        return

    print(f"Indexing {len(new_files)} new file(s): {[os.path.basename(f) for f in new_files]}")
    texts = _process_markdown_files(new_files, chunk_size, chunk_overlap, progress_callback, splitter, summary_line)

    if not texts:
        raise ValueError("No documents were successfully loaded")

    with _index_lock:
        vectorstore.add_documents(texts)
    print(f"Added {len(texts)} chunks from {len(new_files)} new file(s)")

    print(f"--- INDEX_DOCUMENTS END ---\n")


def _process_markdown_files(md_files: List[str], chunk_size: int, chunk_overlap: int, progress_callback=None,
                            splitter: str = "recursive", summary_line: bool = True) -> List:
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
    all_documents = []

    file_load_start = time.time()
    for i, md_file in enumerate(md_files):
        print(f"Processing file {i+1}/{len(md_files)}: {os.path.basename(md_file)}")
        try:
            loader = TextLoader(md_file, encoding='utf-8')
            documents = loader.load()

            for doc in documents:
                doc_size = len(doc.page_content)
                doc.metadata.update({
                    'file_name': md_file,
                    'source_file': md_file
                })
                print(f"  - Document loaded: {doc_size} characters")

            all_documents.extend(documents)
            print(f"  - Completed: {os.path.basename(md_file)} ({len(documents)} document(s))")

        except Exception as e:
            print(f"  ERROR loading {md_file}: {e}")
            continue

    file_load_time = time.time() - file_load_start
    print(f"All files loaded in {file_load_time:.3f}s (total docs: {len(all_documents)})")

    if not all_documents:
        return []

    print("Splitting documents into chunks...")
    split_start = time.time()
    if splitter == "markdown":
        text_splitter = RecursiveCharacterTextSplitter.from_language(
            Language.MARKDOWN, chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True)
    else:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True
        )
    texts = text_splitter.split_documents(all_documents)
    split_time = time.time() - split_start
    print(f"Document splitting completed in {split_time:.3f}s ({len(texts)} chunks created)")

    print("Enhancing chunks with AI-generated summaries...")
    summary_start = time.time()
    for i, chunk in enumerate(texts):
        surrounding_chunks = texts[max(0, i-1):i] + texts[i+1:i+2]
        surrounding_text = "\n\n".join([c.page_content for c in surrounding_chunks])

        amount = len(texts)
        chunk_start = time.time()
        print(f"Processing chunk {i+1}/{amount} from {os.path.basename(chunk.metadata['source_file'])}")

        summary = _generate_summary_with_ollama(
            chunk.page_content,
            surrounding_text,
            chunk.metadata['source_file']
        ) if summary_line else ""
        chunk_time = time.time() - chunk_start

        original_size = len(chunk.page_content)
        chunk.metadata = {
            'file_name': chunk.metadata.get('source_file', 'Unknown'),
            'word_count': len(chunk.page_content.split()),
            # Preserved so the frontend can highlight the exact source span -
            # start_index comes from RecursiveCharacterTextSplitter(add_start_index=True)
            # and refers to the original (pre-summary) chunk text below.
            'start_index': chunk.metadata.get('start_index', 0),
            'chunk_length': original_size,
        }

        if summary_line:
            chunk.page_content = f"{summary}\n{chunk.page_content}"
        enhanced_size = len(chunk.page_content)
        print(f"  - Summary generated in {chunk_time:.3f}s (size: {original_size} → {enhanced_size} chars)")

        if progress_callback:
            progress_callback(i + 1, amount, os.path.basename(chunk.metadata['file_name']))

    summary_time = time.time() - summary_start
    print(f"All chunk summaries completed in {summary_time:.3f}s")

    return texts


def _generate_summary_with_ollama(chunk_text, surrounding_text, file_name):
    """
    Generate a summary for a text chunk using configured LLM (OpenAI or Ollama).

    Args:
        chunk_text: The text chunk to summarize
        surrounding_text: Text from surrounding chunks for context
        file_name: Name of the source file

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

    llm = get_llm(
        temperature=0.1,
        streaming=False,
        num_predict=1000  # Only used by Ollama
    )

    response = llm.invoke(prompt)
    return response.content
