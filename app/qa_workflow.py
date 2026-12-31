"""
The classic pipeline: retrieve, keep the chunks that are relevant, answer from them.

Used when a chat's agent is switched off, or its model can't call tools. The agent (agent.py) shares the citation
format with it.
"""

import logging
import os
import time
from typing import Iterator, List

import chat_manager
import context_manager
from document_processor import has_documents
from llm_prompts import chain_args, get_generator, get_relevance_checker, parse_relevance_verdict
from repetition import LOOP_NOTICE, LoopGuard
from retrieval import ConfiguredRetriever, context_text

log = logging.getLogger(__name__)


def filter_relevant_documents(question: str, documents: List, relevance_checker) -> List:
    """
    Keep only the retrieved documents individually judged relevant to the
    question, using the relevance-gate chain from llm_prompts.

    Checking chunk by chunk - rather than one combined check over every
    retrieved chunk concatenated together - was the difference between a
    reliable gate and a flaky one in testing. Retrieved chunks are each
    prefixed with an AI-generated summary, and several unrelated summaries
    stacked together push a small local model to a needle-in-haystack miss
    it doesn't make when it only has to look for a fact in one chunk at a
    time; the same input, asked as one combined judgment, would flip
    between "relevant" and "not relevant" from run to run on this app's
    default local model (Ollama/llama3.2). This is also strictly more
    precise: a question that only one of three retrieved chunks actually
    answers now surfaces just that one, both to the generator and in the
    sources shown to the user, instead of an include-everything-or-nothing
    verdict.

    Args:
        question: The user's question
        documents: Retrieved document objects to filter
        relevance_checker: A relevance-gate chain from get_relevance_checker()

    Returns:
        The subset of documents judged relevant, in their original order
    """
    relevant = []
    for doc in documents:
        response = relevance_checker.invoke({"question": question, "document": doc.page_content})
        if parse_relevance_verdict(response):
            relevant.append(doc)
    return relevant


def get_sources_metadata(documents) -> List[dict]:
    """
    Build structured per-chunk source metadata for citation highlighting.

    There is one entry per retrieved
    chunk (not deduplicated by file) so the frontend can cite - and highlight
    the exact span of - every chunk that was actually used, even when
    multiple chunks come from different documents or the same one.

    Args:
        documents: List of document objects with metadata

    Returns:
        List of {name, start_index, length} dicts, one per chunk, plus parent_start and parent_end when the model
        read the larger section around it
    """
    if not documents:
        return []

    sources = []
    for doc in documents:
        file_path = doc.metadata.get('file_name', 'Unknown File')
        name = os.path.basename(file_path)
        if name.endswith('.md'):
            name = name[:-3]
        source = {
            'name': name,
            'start_index': doc.metadata.get('start_index', 0),
            'length': doc.metadata.get('chunk_length', 0),
        }
        # The larger section the model was given around the chunk (see document_processor.expand_to_parents),
        # so the viewer can show it too. Absent when the chunk was read alone.
        if isinstance(doc.metadata.get('parent_start'), int) and isinstance(doc.metadata.get('parent_end'), int):
            source['parent_start'] = doc.metadata['parent_start']
            source['parent_end'] = doc.metadata['parent_end']
        sources.append(source)
    return sources


def classic_events(chat_id: str, question: str, history, chroma_db_path: str, files_path: str) -> Iterator[dict]:
    """Answer one message, as a stream of event dicts. With no documents indexed it just chats."""
    start_time = time.time()
    config = chat_manager.get_config(chat_id)

    # Retrieval returns its nearest neighbours even when none of them is relevant (a "hello" still matches
    # *something* in a homework PDF), so each chunk is checked before it can reach the answer or the sources.
    docs = []
    if has_documents(chroma_db_path):
        found = ConfiguredRetriever(chroma_db_path, config).invoke(question)
        docs = filter_relevant_documents(question, found, get_relevance_checker(**chain_args(config))) if found else []
        log.info("%d of %d retrieved chunk(s) judged relevant", len(docs), len(found))

    # The matched chunks are what get cited; the model reads the larger section around each one
    answer = ""
    guard = LoopGuard()
    stream = get_generator(**chain_args(config)).stream({
        "conversation_history": history,
        "document": context_text(docs, files_path, config, chroma_db_path),
        "question": question,
    })
    for chunk in stream:
        if chunk:
            answer += chunk
            yield {"type": "chunk", "content": chunk}
            unstuck = guard.feed(chunk)
            if unstuck is not None:
                stream.close()
                answer = unstuck
                yield {"type": "reset"}
                yield {"type": "chunk", "content": answer}
                yield {"type": "notice", "message": LOOP_NOTICE}
                break

    # Only a finished answer joins the context: a reply the user cancels never gets here. A failure to save it
    # shouldn't cost them the answer they just watched stream in.
    if answer.strip():
        try:
            context_manager.record_turn(chat_id, question, answer)
        except Exception as error:
            log.warning("couldn't record the exchange in the chat's context: %s", error)

    sources = get_sources_metadata(docs)
    if sources:
        yield {"type": "sources", "content": sources}
    if context_manager.maybe_auto_compact(chat_id):
        yield {"type": "notice", "message": "older messages were folded into the context summary."}
    yield {"type": "complete", "response_time": time.time() - start_time}
