"""
Finding passages in a chat's documents, with every step a setting.

    question
      -> query transform   (none | rewrite | several phrasings | a made-up answer)
      -> candidates        (vector similarity | MMR | keyword BM25 | hybrid of the two, fused by rank)
      -> minimum score, near-duplicate removal, model rerank, per-document cap
      -> the best `top k`  (the small chunks: what gets cited and highlighted)
      -> assemble          (what the model reads: each chunk's section, its neighbours, or its document)

`retrieve` does the first five lines and returns the chunks plus a trace of what every stage did; `assemble` does the
last. Every optional stage that calls a model fails soft: a rewrite that errors searches with the original question, a
rerank that errors keeps the order it had. Nothing here can make a search fail that would have worked without it.

The trace is plain data, so the same code serves the answer, the developer's view of it and the retrieval playground.
"""

import math
import os
import re
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
from langchain_core.documents import Document

import settings_schema
from document_processor import ParentContext, _get_vectorstore, expand_to_parents

_DEFAULTS = settings_schema.defaults()

BM25_K1 = 1.5
BM25_B = 0.75
RERANK_MAX_CANDIDATES = 30          # how many candidates one rerank call is shown
RERANK_PREVIEW_CHARS = 500          # of each, so the call stays small
TRACE_MAX_CANDIDATES = 60           # how many are listed in a trace (the rest are counted)
TRACE_PREVIEW_CHARS = 160
MAX_QUERIES = 7                     # the question plus at most this many phrasings, whatever a model returns


def _setting(config: Optional[dict], key: str):
    return (config or {}).get(key, _DEFAULTS[key])


# --- keyword index (BM25) -------------------------------------------------------------------------------

_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def tokenize(text: str) -> List[str]:
    """
    Lower-case words, plus the parts of identifiers: `getInvoiceById` is searchable as getinvoicebyid and as
    get, invoice, by, id; `ERR_REFUND_4417` as itself and as err, refund, 4417. Exact names and codes are what
    keyword search is for, and people remember pieces of them.
    """
    tokens: List[str] = []
    for word in re.findall(r"\w+", text or ""):
        tokens.append(word.lower())
        parts = [piece.lower() for chunk in word.split("_") if chunk
                 for piece in (_CAMEL.findall(chunk) if chunk.isascii() else [chunk])]
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


@dataclass
class Corpus:
    """Every indexed chunk of one chat, with an inverted index for keyword search."""
    ids: List[str]
    docs: List[Document]
    postings: Dict[str, List[tuple]]        # term -> [(chunk number, how often it occurs there)]
    lengths: List[int]
    average_length: float
    spans: Dict[str, List[tuple]]           # file name -> (start, end) of each of its chunks, in order
    signature: tuple = ()


_corpus_cache: "OrderedDict[str, Corpus]" = OrderedDict()
_corpus_lock = threading.Lock()
_CORPUS_CACHE_LIMIT = 8


def _build_corpus(ids, documents, metadatas, signature) -> Corpus:
    postings: Dict[str, List[tuple]] = {}
    lengths = []
    docs = []
    spans: Dict[str, List[tuple]] = {}
    for number, (text, meta) in enumerate(zip(documents, metadatas)):
        meta = meta or {}
        docs.append(Document(page_content=text or "", metadata=dict(meta)))
        tokens = tokenize(text or "")
        lengths.append(len(tokens))
        for term, count in Counter(tokens).items():
            postings.setdefault(term, []).append((number, count))
        start, length = meta.get("start_index"), meta.get("chunk_length")
        if isinstance(start, int) and isinstance(length, int) and length > 0:
            spans.setdefault(_base_name(meta.get("file_name")), []).append((start, start + length))
    for found in spans.values():
        found.sort()
    average = (sum(lengths) / len(lengths)) if lengths else 0.0
    return Corpus(list(ids), docs, postings, lengths, average, spans, signature)


def corpus_of(chroma_db_path: str) -> Corpus:
    """
    The chat's chunks as a keyword index, built once and reused until the index changes. Chunk ids are unique per
    chunk, so any change to what is indexed (an upload, a delete, a re-index) changes the signature and the index is
    rebuilt on the next search. No one has to remember to invalidate it.
    """
    store = _get_vectorstore(chroma_db_path)
    ids = store.get(include=[])["ids"]
    signature = (len(ids), hash(frozenset(ids)))
    with _corpus_lock:
        cached = _corpus_cache.get(chroma_db_path)
        if cached is not None and cached.signature == signature:
            _corpus_cache.move_to_end(chroma_db_path)
            return cached
    found = store.get(include=["documents", "metadatas"])
    corpus = _build_corpus(found["ids"], found["documents"], found["metadatas"], signature)
    with _corpus_lock:
        _corpus_cache[chroma_db_path] = corpus
        while len(_corpus_cache) > _CORPUS_CACHE_LIMIT:
            _corpus_cache.popitem(last=False)
    return corpus


def clear_corpus_cache() -> None:
    with _corpus_lock:
        _corpus_cache.clear()


def bm25_search(corpus: Corpus, query: str, limit: int, allowed: Optional[set] = None) -> List[tuple]:
    """(chunk number, score) of the best matches, best first. Okapi BM25 with the usual k1=1.5, b=0.75."""
    n = len(corpus.docs)
    if not n or limit <= 0:
        return []
    scores: Dict[int, float] = {}
    for term in set(tokenize(query)):
        found = corpus.postings.get(term)
        if not found:
            continue
        idf = math.log(1 + (n - len(found) + 0.5) / (len(found) + 0.5))
        for number, count in found:
            if allowed is not None and number not in allowed:
                continue
            norm = 1 - BM25_B + BM25_B * corpus.lengths[number] / (corpus.average_length or 1)
            scores[number] = scores.get(number, 0.0) + idf * count * (BM25_K1 + 1) / (count + BM25_K1 * norm)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]


# --- candidates ---------------------------------------------------------------------------------------------

@dataclass
class Candidate:
    id: str
    doc: Document
    vector: Optional[float] = None          # cosine similarity to the question (0-1, higher is closer)
    keyword: Optional[float] = None         # BM25 score
    vector_rank: Optional[int] = None
    keyword_rank: Optional[int] = None
    fused: Optional[float] = None
    embedding: Optional[np.ndarray] = field(default=None, repr=False)
    dropped: Optional[str] = None           # why it didn't make it, if it didn't

    @property
    def file(self) -> str:
        return _base_name(self.doc.metadata.get("file_name"))


def _base_name(file_name) -> str:
    return os.path.basename(file_name or "") or "?"


def _display(file_name: str) -> str:
    return file_name[:-3] if file_name.endswith(".md") else file_name


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return max(0.0, min(1.0, float(np.dot(a, b)) / denominator)) if denominator else 0.0


@dataclass
class RetrievalResult:
    children: List[Document]                # the chunks kept, best first
    candidates: List[Candidate]             # everything considered, in the order the pipeline left it
    trace: dict


class _Clock:
    """Milliseconds spent in each stage, for the trace."""

    def __init__(self):
        self.ms: Dict[str, float] = {}

    def run(self, stage: str, func, *args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            self.ms[stage] = round(self.ms.get(stage, 0.0) + (time.perf_counter() - start) * 1000, 1)


# --- query transforms and rerank (model calls that fail soft) -----------------------------------------------

_REWRITE = ("Rewrite the search query below as one short, specific query for finding passages in a collection of "
            "documents. Keep exact identifiers, names, error codes and numbers as written. Output only the query.\n\n"
            "Query: {query}")
_MULTI = ("Write {n} different search queries that would find passages answering the question below. Vary the wording "
          "and the angle. Keep exact identifiers, names, error codes and numbers as written. Output one query per line "
          "and nothing else.\n\nQuestion: {query}")
_HYDE = ("Write a short passage (three to five sentences) of the kind that would appear in a document answering the "
         "question below. Use plausible specifics. Output only the passage.\n\nQuestion: {query}")
_RERANK = ("Rank the passages below by how well they help answer the question. Output the numbers of the relevant "
           "passages, best first, separated by commas, and nothing else.\n\nQuestion: {query}\n\nPassages:\n{passages}")


def utility_llm(config: Optional[dict]) -> Callable[[str], str]:
    """A function that asks the chat's utility model one question and returns its text."""
    def ask(prompt: str) -> str:
        from langchain_core.messages import HumanMessage
        import llm_prompts          # not at import: it reads the provider settings
        reply = llm_prompts._chat_llm(config=config, role="utility").invoke([HumanMessage(content=prompt)])
        content = reply.content
        if isinstance(content, list):
            content = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
        return (content or "").strip()
    return ask


def without_list_marker(line: str) -> str:
    """A line without the bullet or number a model put before it. "3.5 GHz limits" is not item 3."""
    return re.sub(r"^\s*(?:[-*•](?!\*)|\d+[.)](?!\d))\s*", "", line).strip()


def _clean_lines(text: str, limit: int) -> List[str]:
    lines = []
    for line in (text or "").splitlines():
        line = without_list_marker(line).strip('"').strip()
        if line and line.lower() not in (item.lower() for item in lines):
            lines.append(line)
    return lines[:limit]


def parse_ranking(text: str, count: int) -> List[int]:
    """Candidate numbers (1-based) a rerank reply names, in its order, each once, ignoring anything out of range."""
    seen: List[int] = []
    for number in re.findall(r"\d+", text or ""):
        value = int(number)
        if 1 <= value <= count and value not in seen:
            seen.append(value)
    return seen


# --- the pipeline -----------------------------------------------------------------------------------------

def _pool_size(config) -> int:
    top_k = _setting(config, "retrieval_top_k")
    pool = _setting(config, "retrieval_candidates") or min(max(top_k * 3, 10), 200)
    if _setting(config, "retrieval_mode") == "mmr":
        pool = max(pool, 20)
    return max(pool, top_k)


def _scoped_names(config) -> List[str]:
    return [re.sub(r"(?i)\.md$", "", name).strip().lower() for name in _setting(config, "retrieval_files") if name.strip()]


def retrieve(chroma_db_path: str, query: str, config: Optional[dict] = None,
             llm: Optional[Callable[[str], str]] = None) -> RetrievalResult:
    """
    Find the chunks that answer `query`, as `config` says (see settings_schema, "retrieval").

    `llm` asks the utility model a question; it is only used by the stages that need one, and built from the config
    when not given. Raises ValueError if nothing is indexed.
    """
    clock = _Clock()
    started = time.perf_counter()
    mode = _setting(config, "retrieval_mode")
    top_k = _setting(config, "retrieval_top_k")
    pool = _pool_size(config)
    transform = _setting(config, "retrieval_query_transform")
    notes: List[str] = []
    model_calls: List[dict] = []

    corpus = clock.run("index", corpus_of, chroma_db_path)
    if not corpus.docs:
        raise ValueError(f"No documents found at {chroma_db_path}")

    # Which chunks may be searched: all of them, or just the named files
    allowed: Optional[set] = None
    wanted = _scoped_names(config)
    if wanted:
        allowed = {n for n, doc in enumerate(corpus.docs)
                   if _display(_base_name(doc.metadata.get("file_name"))).lower() in wanted}
        if not allowed:
            notes.append("none of the documents named in 'only these documents' exist in this chat")

    def ask(kind: str, prompt: str) -> Optional[str]:
        """One question to the utility model. A failure is noted and answered with None, never raised."""
        nonlocal llm
        start = time.perf_counter()
        try:
            if llm is None:
                llm = utility_llm(config)
            reply = llm(prompt)
            model_calls.append({"kind": kind, "ms": round((time.perf_counter() - start) * 1000, 1)})
            return reply
        except Exception as error:
            model_calls.append({"kind": kind, "ms": round((time.perf_counter() - start) * 1000, 1), "error": str(error)[:200]})
            notes.append(f"{kind} failed ({str(error)[:120]}); searched without it")
            return None

    # 1. The queries to search with
    queries = [query]
    hypothetical: Optional[str] = None
    if transform != "none" and query.strip():
        if transform == "rewrite":
            lines = _clean_lines(clock.run("transform", ask, "rewrite", _REWRITE.format(query=query)) or "", 1)
            if lines:
                queries = [lines[0]]
        elif transform == "multi_query":
            count = _setting(config, "retrieval_multi_query_n")
            lines = _clean_lines(clock.run("transform", ask, "multi-query", _MULTI.format(n=count, query=query)) or "", count + 1)
            queries = [query] + [line for line in lines if line.lower() != query.lower()][:min(count, MAX_QUERIES)]
        elif transform == "hyde":
            text = clock.run("transform", ask, "hyde", _HYDE.format(query=query))
            hypothetical = text or None

    # 2. Candidates, one ranked list per (query, method)
    store = _get_vectorstore(chroma_db_path) if mode != "keyword" else None
    found: "OrderedDict[str, Candidate]" = OrderedDict()
    lists: List[tuple] = []         # (weight, ids best first, "vector" | "keyword")
    weight = _setting(config, "retrieval_hybrid_weight")
    nothing_to_search = allowed is not None and not allowed
    question_vector: Optional[np.ndarray] = None

    if store is not None:
        embed = store._embedding_function
        collection = store._collection
        question_vector = np.array(clock.run("embed", embed.embed_query, query), dtype=float)
        where = None
        if allowed:
            where = {"file_name": {"$in": sorted({corpus.docs[n].metadata.get("file_name") for n in allowed})}}
        # What is embedded to search with: the phrasings, or a made-up answer (which is embedded as a document is)
        searches = [(hypothetical, True)] if hypothetical else [(text, False) for text in queries]
        for text, as_document in ([] if nothing_to_search else searches):
            if as_document:
                vector = np.array(clock.run("embed", embed.embed_documents, [text]), dtype=float)[0]
            elif text == query:
                vector = question_vector
            else:
                vector = np.array(clock.run("embed", embed.embed_query, text), dtype=float)
            reply = clock.run("vector", collection.query, query_embeddings=[vector.tolist()],
                              n_results=max(1, min(pool, len(corpus.docs))), where=where,
                              include=["documents", "metadatas", "embeddings"])
            ranked = []
            for key, content, meta, embedding in zip(reply["ids"][0], reply["documents"][0], reply["metadatas"][0],
                                                     reply["embeddings"][0]):
                if key not in found:
                    found[key] = Candidate(key, Document(page_content=content, metadata=dict(meta or {})))
                found[key].embedding = np.array(embedding, dtype=float)
                ranked.append(key)
            lists.append((weight if mode == "hybrid" else 1.0, ranked, "vector"))

    if mode in ("keyword", "hybrid") and not nothing_to_search:
        for text in ([query] if hypothetical else queries):
            ranked = []
            for number, score in clock.run("keyword", bm25_search, corpus, text, pool, allowed):
                key = corpus.ids[number]
                if key not in found:
                    # A copy: the corpus is shared between searches, and each one writes its ranks on what it returns
                    doc = corpus.docs[number]
                    found[key] = Candidate(key, Document(page_content=doc.page_content, metadata=dict(doc.metadata)))
                found[key].keyword = max(score, found[key].keyword or 0.0)
                ranked.append(key)
            lists.append((1.0 - weight if mode == "hybrid" else 1.0, ranked, "keyword"))

    # Every candidate gets a similarity to the question, whichever list it came from: that is what a minimum
    # score and MMR compare, and what the trace shows
    if store is not None and found:
        missing = [key for key, cand in found.items() if cand.embedding is None]
        if missing:
            have = clock.run("vector", store._collection.get, ids=missing, include=["embeddings"])
            for key, embedding in zip(have["ids"], have["embeddings"]):
                found[key].embedding = np.array(embedding, dtype=float)
        for cand in found.values():
            if cand.embedding is not None:
                cand.vector = _cosine(question_vector, cand.embedding)

    # 3. One order. A single list keeps its own; several are fused by rank (reciprocal rank fusion)
    rrf_k = _setting(config, "retrieval_rrf_k")
    for _, ranked, kind in lists:
        for rank, key in enumerate(ranked, 1):
            attribute = "vector_rank" if kind == "vector" else "keyword_rank"
            current = getattr(found[key], attribute)
            setattr(found[key], attribute, rank if current is None else min(rank, current))

    if len(lists) <= 1:
        order = list(lists[0][1]) if lists else []
        if mode == "similarity" and queries == [query] and not hypothetical:
            # Chroma's index is approximate, so put it in exact order. Not when something other than the question was
            # searched with: sorting by similarity to the question would undo the rewrite
            order.sort(key=lambda key: -(found[key].vector or 0.0))
    else:
        fused: Dict[str, float] = {}
        for list_weight, ranked, _ in lists:
            for rank, key in enumerate(ranked, 1):
                fused[key] = fused.get(key, 0.0) + list_weight / (rrf_k + rank)
        for key, value in fused.items():
            found[key].fused = round(value, 6)
        order = sorted(fused, key=lambda key: (-fused[key], key))

    if mode == "mmr" and order:
        order = clock.run("mmr", _mmr_order, [found[key] for key in order], _setting(config, "retrieval_mmr_lambda"))

    ordered = [found[key] for key in order]

    # 4. Filters and reordering
    minimum = _setting(config, "retrieval_min_score")
    if minimum > 0 and mode != "keyword":
        for cand in ordered:
            if cand.dropped is None and cand.vector is not None and cand.vector < minimum:
                cand.dropped = f"similarity {cand.vector:.2f} is below the minimum {minimum:.2f}"
    if _setting(config, "retrieval_dedupe"):
        kept: List[Candidate] = []
        for cand in ordered:
            if cand.dropped is not None:
                continue
            twin = next((other for other in kept if _near_duplicate(cand, other)), None)
            if twin is not None:
                cand.dropped = f"overlaps a better match from the same place in {_display(twin.file)}"
            else:
                kept.append(cand)

    live = [cand for cand in ordered if cand.dropped is None]
    if _setting(config, "retrieval_rerank") == "llm" and len(live) > 1:
        window = live[:RERANK_MAX_CANDIDATES]
        passages = "\n\n".join(f"[{i}] {cand.doc.page_content[:RERANK_PREVIEW_CHARS]}" for i, cand in enumerate(window, 1))
        reply = clock.run("rerank", ask, "rerank", _RERANK.format(query=query, passages=passages))
        if reply is not None:
            ranking = parse_ranking(reply, len(window))
            if ranking:
                first = [window[i - 1] for i in ranking]
                rest = [cand for cand in window if cand not in first]
                live = first + rest + live[RERANK_MAX_CANDIDATES:]
            else:
                notes.append("the reranking reply named no passages; kept the order it had")

    cap = _setting(config, "retrieval_max_per_file")
    if cap:
        counts: Counter = Counter()
        capped = []
        for cand in live:
            if counts[cand.file] >= cap:
                cand.dropped = f"{_display(cand.file)} already has {cap}"
            else:
                counts[cand.file] += 1
                capped.append(cand)
        live = capped

    chosen = live[:top_k]
    for cand in live[top_k:]:
        cand.dropped = f"outside the best {top_k}"
    for rank, cand in enumerate(chosen, 1):
        cand.doc.metadata["retrieval_rank"] = rank
        if cand.vector is not None:
            cand.doc.metadata["retrieval_score"] = round(cand.vector, 4)

    trace = _trace(config, query, queries, hypothetical, mode, pool, chosen, ordered, clock, started, notes, model_calls, corpus,
                   lists_count=len(lists))
    return RetrievalResult([cand.doc for cand in chosen], chosen + [c for c in ordered if c.dropped], trace)


def _mmr_order(candidates: List[Candidate], balance: float) -> List[str]:
    """
    All candidates in maximal-marginal-relevance order: each next pick is the one that scores best on
    `balance` * similarity to the question - (1 - balance) * its similarity to what is already picked.
    """
    usable = [c for c in candidates if c.embedding is not None and c.vector is not None]
    rest = [c.id for c in candidates if c.embedding is None or c.vector is None]
    chosen: List[Candidate] = []
    remaining = list(range(len(usable)))
    redundancy = [0.0] * len(usable)            # each one's similarity to the closest already picked
    while remaining:
        best = max(remaining, key=lambda i: (balance * usable[i].vector - (1 - balance) * redundancy[i], usable[i].vector))
        chosen.append(usable[best])
        remaining.remove(best)
        for i in remaining:
            redundancy[i] = max(redundancy[i], _cosine(usable[i].embedding, usable[best].embedding))
    return [c.id for c in chosen] + rest


def _near_duplicate(a: Candidate, b: Candidate) -> bool:
    """The same text, or two chunks of one file that mostly cover the same characters (chunks overlap by design)."""
    if a.doc.page_content == b.doc.page_content:
        return True
    if a.file != b.file:
        return False
    span = lambda c: (c.doc.metadata.get("start_index"), c.doc.metadata.get("chunk_length"))
    (sa, la), (sb, lb) = span(a), span(b)
    if not all(isinstance(v, int) for v in (sa, la, sb, lb)) or la <= 0 or lb <= 0:
        return False
    overlap = min(sa + la, sb + lb) - max(sa, sb)
    return overlap > 0.5 * min(la, lb)


def _trace(config, query, queries, hypothetical, mode, pool, chosen, ordered, clock, started, notes, model_calls, corpus, lists_count):
    def row(cand: Candidate, rank: Optional[int]) -> dict:
        meta = cand.doc.metadata
        length = meta.get("chunk_length")
        # The chunk's own text is the end of what is stored (a summary line may come before it)
        text = cand.doc.page_content[-length:] if isinstance(length, int) and 0 < length <= len(cand.doc.page_content) else cand.doc.page_content
        entry = {"rank": rank, "file": _display(cand.file), "start": meta.get("start_index"),
                 "end": (meta.get("start_index") + meta.get("chunk_length"))
                 if isinstance(meta.get("start_index"), int) and isinstance(meta.get("chunk_length"), int) else None,
                 "vector": None if cand.vector is None else round(cand.vector, 4),
                 "keyword": None if cand.keyword is None else round(cand.keyword, 3),
                 "vector_rank": cand.vector_rank, "keyword_rank": cand.keyword_rank, "fused": cand.fused,
                 "preview": " ".join(text.split())[:TRACE_PREVIEW_CHARS]}
        if cand.dropped:
            entry["dropped"] = cand.dropped
        return entry

    rows = [row(c, i) for i, c in enumerate(chosen, 1)]
    dropped = [c for c in ordered if c.dropped]
    rows += [row(c, None) for c in dropped[:max(0, TRACE_MAX_CANDIDATES - len(rows))]]
    return {
        "query": query,
        "queries": queries if queries != [query] else [],
        "hypothetical": hypothetical,
        "mode": mode,
        "pool": pool,
        "chunks_indexed": len(corpus.docs),
        "lists_fused": lists_count if lists_count > 1 else 0,
        "kept": len(chosen),
        "considered": len(ordered),
        "candidates": rows,
        "not_listed": max(0, len(dropped) - (len(rows) - len(chosen))),
        "model_calls": model_calls,
        "timings_ms": {**clock.ms, "total": round((time.perf_counter() - started) * 1000, 1)},
        "notes": notes,
        "settings": {key: _setting(config, key) for key in _TRACE_SETTINGS},
    }


_TRACE_SETTINGS = [f["key"] for f in settings_schema.FIELDS if f["key"].startswith("retrieval_")]


# --- what the model reads -----------------------------------------------------------------------------------

def assemble(children: List[Document], files_path: str, config: Optional[dict] = None,
             chroma_db_path: Optional[str] = None) -> List[ParentContext]:
    """
    The text the model is given for the chunks that matched: each one's section, neighbouring chunks or document
    (see `retrieval_expand`), within the character limits, in the order asked for.
    """
    expand = _setting(config, "retrieval_expand")
    if expand == "off":
        contexts = [ParentContext(_display(_base_name(c.metadata.get("file_name"))), c.page_content, 0, 0, 0, [c], expanded=False)
                    for c in children]
    else:
        spans = None
        if expand == "neighbors" and chroma_db_path:
            spans = corpus_of(chroma_db_path).spans
        contexts = expand_to_parents(
            children, files_path,
            parent_max_chars=_setting(config, "retrieval_parent_max_chars"),
            total_chars=_setting(config, "retrieval_total_chars"),
            parent_size=_setting(config, "retrieval_parent_size"),
            mode=expand, neighbors=_setting(config, "retrieval_neighbors"), chunk_spans=spans)
    if _setting(config, "retrieval_order") == "document":
        contexts = sorted(contexts, key=lambda ctx: (ctx.name.lower(), ctx.start))
    return contexts


def context_text(children: List[Document], files_path: str, config: Optional[dict] = None,
                 chroma_db_path: Optional[str] = None) -> str:
    """What the model reads for these chunks, as one block of text (see assemble)."""
    from document_processor import parents_text
    return parents_text(assemble(children, files_path, config, chroma_db_path), location=_setting(config, "retrieval_location_header"))


class ConfiguredRetriever:
    """A retriever for the classic pipeline that searches the way a chat's settings say. Keeps the last trace."""

    def __init__(self, chroma_db_path: str, config: Optional[dict] = None, llm: Optional[Callable[[str], str]] = None):
        self.chroma_db_path = chroma_db_path
        self.config = config
        self.llm = llm
        self.last: Optional[RetrievalResult] = None

    def invoke(self, query: str, *args, **kwargs) -> List[Document]:
        self.last = retrieve(self.chroma_db_path, query, self.config, self.llm)
        return self.last.children

    get_relevant_documents = invoke


# --- trying a search without answering ----------------------------------------------------------------------

def preview(chroma_db_path: str, files_path: str, query: str, config: Optional[dict] = None,
            llm: Optional[Callable[[str], str]] = None) -> dict:
    """
    Run a search the way a reply would and say what the model would read: the trace, the text, how much of it, and
    where each piece sits. Nothing is answered, saved or added to the chat. Raises ValueError if nothing is indexed.
    """
    result = retrieve(chroma_db_path, query, config, llm)
    contexts = assemble(result.children, files_path, config, chroma_db_path)
    from document_processor import parents_text
    text = parents_text(contexts, location=_setting(config, "retrieval_location_header"))
    return {
        "query": query,
        "trace": result.trace,
        "context": text,
        "chars": len(text),
        "pieces": [{"name": c.name, "start": c.start, "end": c.end, "total": c.total, "chars": len(c.text),
                    "expanded": c.expanded, "matches": len(c.children)} for c in contexts],
    }
