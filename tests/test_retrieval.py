"""
The retrieval engine: every method, filter and transform, against a real Chroma index built with a small
deterministic embedder (so which chunk is "near" which is known, and no model is downloaded or called).
"""

import re
import zlib

import numpy as np
import pytest
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

import agent_tools
import document_processor as dp
import retrieval
import settings_schema as schema

# Words in the same group mean the same thing to the fake embedder; every other word lands in its own spot
CONCEPTS = [
    {"refund", "money", "back", "returns", "reimbursed"},
    {"error", "code", "rejected", "failed", "err"},
    {"ship", "shipping", "parcels", "delivery", "orders"},
    {"card", "payment", "tokenized"},
]


def embed(text: str) -> list:
    vector = np.zeros(40)
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        for number, group in enumerate(CONCEPTS):
            if word in group:
                vector[number] += 1
                break
        else:
            vector[8 + zlib.crc32(word.encode()) % 32] += 0.2
    norm = np.linalg.norm(vector)
    return (vector / norm if norm else vector).tolist()


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [embed(t) for t in texts]

    def embed_query(self, text):
        return embed(text)


def open_store(path):
    import chromadb
    return Chroma(client=chromadb.PersistentClient(path=path), collection_name=dp._COLLECTION_NAME,
                  embedding_function=FakeEmbeddings())


@pytest.fixture
def make_index(tmp_path, monkeypatch):
    """Index `{file name: [chunk, ...]}`; the Markdown files are the chunks joined by blank lines, so offsets are real."""
    monkeypatch.setattr(retrieval, "_get_vectorstore", open_store)
    monkeypatch.setattr(dp, "_get_vectorstore", open_store)
    retrieval.clear_corpus_cache()

    def build(files, name="index"):
        chroma = str(tmp_path / name / "chroma")
        folder = tmp_path / name / "files"
        folder.mkdir(parents=True, exist_ok=True)
        store = open_store(chroma)
        for file_name, chunks in files.items():
            text, spans, at = "", [], 0
            for chunk in chunks:
                spans.append((at, len(chunk)))
                text += chunk + "\n\n"
                at += len(chunk) + 2
            (folder / f"{file_name}.md").write_text(text, encoding="utf-8")
            store.add_texts(
                texts=[f"Summary.\n{chunk}" for chunk in chunks],
                metadatas=[{"file_name": f"somewhere/else/{file_name}.md", "start_index": start, "chunk_length": length}
                           for start, length in spans])
        return chroma, str(folder)
    return build


def cfg(**changes):
    return {**schema.defaults(), **changes}


POLICY = "Refund policy: customers get their money back within thirty days. Refund requests are reimbursed to the card."
ERRORS = "Error ERR_REFUND_4417: payment processor rejected the request. Support retries it from the admin panel."
SHIPPING = "Shipping: orders ship within two days. Parcels carry tracking numbers. Delivery takes up to a week."
SECURITY = "Security: every card is tokenized. Payment data is never stored."

BILLING = {"billing": [POLICY, ERRORS, SHIPPING, SECURITY]}


def previews(result):
    return [c["preview"][:12] for c in result.trace["candidates"] if c["rank"]]


# --- keyword search ---

def test_identifiers_are_searchable_whole_and_in_parts():
    assert retrieval.tokenize("getInvoiceById") == ["getinvoicebyid", "get", "invoice", "by", "id"]
    assert retrieval.tokenize("ERR_REFUND_4417") == ["err_refund_4417", "err", "refund", "4417"]
    assert retrieval.tokenize("HTTPServer2 v1.2") == ["httpserver2", "http", "server", "2", "v1", "v", "1", "2"]
    assert retrieval.tokenize("plain words") == ["plain", "words"]
    assert retrieval.tokenize("niño año") == ["niño", "año"]
    assert retrieval.tokenize("") == [] and retrieval.tokenize(None) == []


def test_bm25_prefers_the_rare_term(make_index):
    chroma, _ = make_index(BILLING)
    corpus = retrieval.corpus_of(chroma)
    best = retrieval.bm25_search(corpus, "refund 4417", 4)
    assert corpus.docs[best[0][0]].page_content.endswith(ERRORS)
    assert [score for _, score in best] == sorted((score for _, score in best), reverse=True)
    assert retrieval.bm25_search(corpus, "zzzznotthere", 4) == []
    assert retrieval.bm25_search(corpus, "", 4) == []
    assert retrieval.bm25_search(corpus, "refund", 0) == []


def test_bm25_can_be_limited_to_some_chunks(make_index):
    chroma, _ = make_index(BILLING)
    corpus = retrieval.corpus_of(chroma)
    assert retrieval.bm25_search(corpus, "refund", 4, allowed=set()) == []
    only_policy = {n for n, d in enumerate(corpus.docs) if d.page_content.endswith(POLICY)}
    assert [corpus.docs[n].page_content.endswith(POLICY) for n, _ in retrieval.bm25_search(corpus, "refund", 4, only_policy)] == [True]


def test_the_keyword_index_is_reused_and_rebuilt_when_the_index_changes(make_index, monkeypatch):
    chroma, _ = make_index(BILLING)
    first = retrieval.corpus_of(chroma)
    assert retrieval.corpus_of(chroma) is first
    open_store(chroma).add_texts(["Brand new chunk about refunds."], [{"file_name": "x/new.md", "start_index": 0, "chunk_length": 10}])
    second = retrieval.corpus_of(chroma)
    assert second is not first and len(second.docs) == len(first.docs) + 1


def test_chunk_spans_are_kept_per_file_in_order(make_index):
    chroma, _ = make_index({"a": [POLICY, ERRORS], "b": [SHIPPING]})
    spans = retrieval.corpus_of(chroma).spans
    assert set(spans) == {"a.md", "b.md"}
    assert spans["a.md"] == sorted(spans["a.md"]) and len(spans["a.md"]) == 2


# --- the methods ---

def test_similarity_is_the_nearest_in_meaning(make_index):
    chroma, _ = make_index(BILLING)
    result = retrieval.retrieve(chroma, "refund money back", cfg(retrieval_top_k=2))
    assert [d.page_content.split("\n", 1)[1] for d in result.children][0] == POLICY
    scores = [d.metadata["retrieval_score"] for d in result.children]
    assert scores == sorted(scores, reverse=True) and 0 <= scores[-1] <= scores[0] <= 1
    assert [d.metadata["retrieval_rank"] for d in result.children] == [1, 2]
    assert result.trace["mode"] == "similarity" and result.trace["kept"] == 2


def test_top_k_is_how_many_come_back(make_index):
    chroma, _ = make_index(BILLING)
    for k in (1, 3, 4):
        assert len(retrieval.retrieve(chroma, "refund", cfg(retrieval_top_k=k)).children) == k
    assert len(retrieval.retrieve(chroma, "refund", cfg(retrieval_top_k=20)).children) == 4      # only 4 exist


def test_keyword_finds_the_exact_identifier_that_meaning_misses(make_index):
    chroma, _ = make_index(BILLING)
    query = "refund 4417"
    by_meaning = retrieval.retrieve(chroma, query, cfg(retrieval_top_k=1))
    by_words = retrieval.retrieve(chroma, query, cfg(retrieval_mode="keyword", retrieval_top_k=1))
    assert by_meaning.children[0].page_content.endswith(POLICY)
    assert by_words.children[0].page_content.endswith(ERRORS)
    assert by_words.trace["candidates"][0]["keyword"] > 0 and by_words.trace["candidates"][0]["vector"] is None


def test_keyword_search_needs_no_embeddings(make_index, monkeypatch):
    chroma, _ = make_index(BILLING)
    monkeypatch.setattr(FakeEmbeddings, "embed_query", lambda self, text: pytest.fail("embedded a keyword search"))
    assert retrieval.retrieve(chroma, "4417", cfg(retrieval_mode="keyword")).children


def test_keyword_search_with_no_matching_word_finds_nothing(make_index):
    chroma, _ = make_index(BILLING)
    assert retrieval.retrieve(chroma, "xylophone", cfg(retrieval_mode="keyword")).children == []


def test_hybrid_fuses_both_rankings_and_the_weight_decides(make_index):
    chroma, _ = make_index(BILLING)
    toward_words = retrieval.retrieve(chroma, "refund 4417", cfg(retrieval_mode="hybrid", retrieval_top_k=1, retrieval_hybrid_weight=0.3))
    toward_meaning = retrieval.retrieve(chroma, "refund 4417", cfg(retrieval_mode="hybrid", retrieval_top_k=1, retrieval_hybrid_weight=0.9))
    assert toward_words.children[0].page_content.endswith(ERRORS)
    assert toward_meaning.children[0].page_content.endswith(POLICY)
    row = toward_words.trace["candidates"][0]
    assert row["vector_rank"] and row["keyword_rank"] == 1 and row["fused"] > 0
    assert toward_words.trace["lists_fused"] == 2


def test_hybrid_scores_a_chunk_only_the_keywords_found(make_index):
    chroma, _ = make_index(BILLING)
    result = retrieval.retrieve(chroma, "4417", cfg(retrieval_mode="hybrid", retrieval_top_k=4, retrieval_candidates=4))
    for row in result.trace["candidates"]:
        assert row["vector"] is not None            # every candidate has a similarity, whichever list it came from


def test_mmr_trades_a_repeat_for_something_different(make_index):
    chunks = [POLICY, POLICY.replace("thirty", "30"), POLICY.replace("thirty", "twenty"), SHIPPING]
    chroma, _ = make_index({"billing": chunks})
    plain = retrieval.retrieve(chroma, "refund money back", cfg(retrieval_top_k=2))
    varied = retrieval.retrieve(chroma, "refund money back", cfg(retrieval_mode="mmr", retrieval_top_k=2, retrieval_mmr_lambda=0.3))
    kept = lambda r: [d.page_content.split("\n", 1)[1][:8] for d in r.children]
    assert kept(plain) == ["Refund p", "Refund p"]
    assert "Shipping" in kept(varied)[1] or kept(varied) != kept(plain)
    assert any(d.page_content.endswith(SHIPPING) for d in varied.children)
    assert varied.children[0].page_content.endswith(POLICY) or "Refund" in varied.children[0].page_content


def test_mmr_with_full_weight_on_relevance_is_plain_similarity(make_index):
    chroma, _ = make_index(BILLING)
    a = retrieval.retrieve(chroma, "refund money", cfg(retrieval_top_k=3))
    b = retrieval.retrieve(chroma, "refund money", cfg(retrieval_mode="mmr", retrieval_top_k=3, retrieval_mmr_lambda=1.0))
    assert [d.page_content for d in a.children] == [d.page_content for d in b.children]


# --- filters ---

def test_a_minimum_score_can_leave_nothing(make_index):
    chroma, _ = make_index(BILLING)
    result = retrieval.retrieve(chroma, "refund money back", cfg(retrieval_min_score=0.99))
    assert result.children == []
    assert all("below the minimum" in row["dropped"] for row in result.trace["candidates"])
    some = retrieval.retrieve(chroma, "refund money back", cfg(retrieval_min_score=0.5))
    assert 0 < len(some.children) < 4
    assert all(d.metadata["retrieval_score"] >= 0.5 for d in some.children)


def test_documents_can_be_named(make_index):
    chroma, _ = make_index({"billing": [POLICY, ERRORS], "shipping": [SHIPPING, SECURITY]})
    result = retrieval.retrieve(chroma, "refund", cfg(retrieval_files=["shipping"], retrieval_top_k=4))
    assert {d.metadata["file_name"].rsplit("/", 1)[1] for d in result.children} == {"shipping.md"}
    with_suffix = retrieval.retrieve(chroma, "refund", cfg(retrieval_files=["Shipping.MD"], retrieval_top_k=4))
    assert len(with_suffix.children) == 2
    keyword = retrieval.retrieve(chroma, "refund", cfg(retrieval_files=["billing"], retrieval_mode="keyword"))
    assert {d.metadata["file_name"].rsplit("/", 1)[1] for d in keyword.children} == {"billing.md"}
    hybrid = retrieval.retrieve(chroma, "refund", cfg(retrieval_files=["billing"], retrieval_mode="hybrid", retrieval_top_k=4))
    assert {d.metadata["file_name"].rsplit("/", 1)[1] for d in hybrid.children} == {"billing.md"}


def test_naming_a_document_that_isnt_there_says_so(make_index):
    chroma, _ = make_index(BILLING)
    for mode in ("similarity", "keyword", "hybrid", "mmr"):
        result = retrieval.retrieve(chroma, "refund", cfg(retrieval_files=["nope"], retrieval_mode=mode))
        assert result.children == [] and any("none of the documents named" in n for n in result.trace["notes"])


def test_one_document_cannot_crowd_out_the_rest(make_index):
    chroma, _ = make_index({"a": [POLICY, POLICY + " More.", POLICY + " Again."], "b": [SHIPPING]})
    crowded = retrieval.retrieve(chroma, "refund money", cfg(retrieval_top_k=3))
    assert [d.metadata["file_name"][-4:] for d in crowded.children].count("a.md") == 3
    capped = retrieval.retrieve(chroma, "refund money", cfg(retrieval_top_k=3, retrieval_max_per_file=1))
    names = [d.metadata["file_name"].rsplit("/", 1)[1] for d in capped.children]
    assert sorted(names) == ["a.md", "b.md"]
    assert any("already has 1" in (row.get("dropped") or "") for row in capped.trace["candidates"])


def test_overlapping_chunks_can_be_dropped(make_index, tmp_path):
    chroma, _ = make_index({"a": [POLICY, SHIPPING]}, name="plain")
    store = open_store(chroma)
    # a chunk that covers the same characters as the first one (chunks overlap by design)
    store.add_texts(["Summary.\n" + POLICY[:90]], [{"file_name": "x/a.md", "start_index": 0, "chunk_length": 90}])
    kept = retrieval.retrieve(chroma, "refund money back", cfg(retrieval_top_k=3))
    assert len(kept.children) == 3
    deduped = retrieval.retrieve(chroma, "refund money back", cfg(retrieval_top_k=3, retrieval_dedupe=True))
    assert len(deduped.children) == 2
    assert any("overlaps a better match" in (row.get("dropped") or "") for row in deduped.trace["candidates"])
    # chunks of different files are never duplicates of each other by position
    same_text = {"a": [POLICY], "b": [POLICY]}
    chroma2, _ = make_index(same_text, name="twins")
    assert len(retrieval.retrieve(chroma2, "refund", cfg(retrieval_dedupe=True, retrieval_top_k=2)).children) == 1


# --- model-assisted stages ---

class Asked:
    """A stand-in for the utility model that records what it was asked."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_rerank_puts_the_models_choice_first(make_index):
    chroma, _ = make_index(BILLING)
    ask = Asked("3, 1")
    plain = retrieval.retrieve(chroma, "refund 4417", cfg(retrieval_top_k=3), ask)
    assert ask.prompts == []                                       # nothing is asked unless it is switched on
    result = retrieval.retrieve(chroma, "refund 4417", cfg(retrieval_top_k=3, retrieval_rerank="llm"), ask)
    window = plain.children
    ordered = [d.page_content for d in result.children]
    assert ordered[0] == window[2].page_content and ordered[1] == window[0].page_content
    assert len(ask.prompts) == 1 and "Question: refund 4417" in ask.prompts[0] and "[1] " in ask.prompts[0]
    assert result.trace["model_calls"][0]["kind"] == "rerank"


def test_a_failed_rerank_keeps_the_order_it_had(make_index):
    chroma, _ = make_index(BILLING)
    base = [d.page_content for d in retrieval.retrieve(chroma, "refund", cfg(retrieval_top_k=3)).children]
    for reply in (RuntimeError("quota"), "no idea", "99, 0, 77"):
        result = retrieval.retrieve(chroma, "refund", cfg(retrieval_top_k=3, retrieval_rerank="llm"), Asked(reply))
        assert [d.page_content for d in result.children] == base
        assert result.trace["notes"]


def test_parse_ranking():
    assert retrieval.parse_ranking("3, 1, 3, 2", 3) == [3, 1, 2]
    assert retrieval.parse_ranking("Best: [2] then [1]", 5) == [2, 1]
    assert retrieval.parse_ranking("0 9 12", 5) == []
    assert retrieval.parse_ranking("", 5) == []


def test_rewriting_searches_with_the_models_query(make_index):
    chroma, _ = make_index(BILLING)
    ask = Asked('"error code 4417 payment rejected"\nsecond line is ignored')
    result = retrieval.retrieve(chroma, "why did it fail", cfg(retrieval_query_transform="rewrite", retrieval_top_k=1, retrieval_mode="keyword"), ask)
    assert result.trace["queries"] == ["error code 4417 payment rejected"]
    assert result.children[0].page_content.endswith(ERRORS)
    assert "why did it fail" in ask.prompts[0]


def test_several_phrasings_are_searched_and_fused(make_index):
    chroma, _ = make_index(BILLING)
    ask = Asked("1. shipping parcels delivery\n- card payment tokenized\n3) refund money\n4. returns reimbursed")
    result = retrieval.retrieve(chroma, "refund money", cfg(retrieval_query_transform="multi_query", retrieval_multi_query_n=3,
                                                              retrieval_top_k=4), ask)
    assert result.trace["queries"][0] == "refund money" and len(result.trace["queries"]) == 4   # the original isn't repeated, and no more than asked for
    assert result.trace["lists_fused"] == 4
    assert {d.page_content.split("\n", 1)[1][:8] for d in result.children} >= {"Refund p", "Shipping", "Security"}


def test_a_made_up_answer_is_what_gets_embedded(make_index, monkeypatch):
    chroma, _ = make_index(BILLING)
    embedded = []
    real = FakeEmbeddings.embed_documents
    monkeypatch.setattr(FakeEmbeddings, "embed_documents", lambda self, texts: embedded.append(texts) or real(self, texts))
    ask = Asked("Parcels ship within two days and delivery takes a week.")
    result = retrieval.retrieve(chroma, "when does it arrive", cfg(retrieval_query_transform="hyde", retrieval_top_k=1), ask)
    assert result.children[0].page_content.endswith(SHIPPING)
    assert embedded == [["Parcels ship within two days and delivery takes a week."]]
    assert result.trace["hypothetical"].startswith("Parcels ship")


@pytest.mark.parametrize("transform", ["rewrite", "multi_query", "hyde"])
def test_a_failed_transform_searches_with_the_question(make_index, transform):
    chroma, _ = make_index(BILLING)
    plain = retrieval.retrieve(chroma, "refund money", cfg(retrieval_top_k=2))
    failed = retrieval.retrieve(chroma, "refund money", cfg(retrieval_query_transform=transform, retrieval_top_k=2),
                                Asked(RuntimeError("boom")))
    assert [d.page_content for d in failed.children] == [d.page_content for d in plain.children]
    assert failed.trace["notes"] and failed.trace["model_calls"][0]["error"] == "boom"


def test_nothing_is_asked_of_a_model_by_default(make_index, monkeypatch):
    chroma, _ = make_index(BILLING)
    monkeypatch.setattr(retrieval, "utility_llm", lambda config: pytest.fail("asked a model"))
    for mode in ("similarity", "mmr", "keyword", "hybrid"):
        retrieval.retrieve(chroma, "refund", cfg(retrieval_mode=mode))


# --- trace, errors, adapters ---

def test_the_trace_says_what_happened(make_index):
    chroma, _ = make_index(BILLING)
    trace = retrieval.retrieve(chroma, "refund", cfg(retrieval_top_k=2)).trace
    assert trace["query"] == "refund" and trace["chunks_indexed"] == 4 and trace["kept"] == 2 and trace["considered"] >= 2
    assert trace["timings_ms"]["total"] >= 0 and "vector" in trace["timings_ms"]
    assert trace["settings"]["retrieval_top_k"] == 2 and trace["settings"]["retrieval_mode"] == "similarity"
    kept = [r for r in trace["candidates"] if r["rank"]]
    dropped = [r for r in trace["candidates"] if not r["rank"]]
    assert [r["rank"] for r in kept] == [1, 2] and all(r["dropped"] == "outside the best 2" for r in dropped)
    assert all(r["file"] == "billing" and isinstance(r["start"], int) and r["end"] > r["start"] and r["preview"] for r in trace["candidates"])


def test_a_trace_is_capped(make_index):
    many = {"big": [f"Refund note number {i} about money back." for i in range(120)]}
    chroma, _ = make_index(many)
    trace = retrieval.retrieve(chroma, "refund", cfg(retrieval_top_k=2, retrieval_candidates=100)).trace
    assert len(trace["candidates"]) <= retrieval.TRACE_MAX_CANDIDATES
    assert trace["considered"] == 100 and trace["not_listed"] > 0


def test_the_candidate_pool_defaults_to_three_times_the_passages():
    assert retrieval._pool_size(cfg(retrieval_top_k=4)) == 12
    assert retrieval._pool_size(cfg(retrieval_top_k=1)) == 10
    assert retrieval._pool_size(cfg(retrieval_top_k=4, retrieval_candidates=30)) == 30
    assert retrieval._pool_size(cfg(retrieval_top_k=30)) == 90
    assert retrieval._pool_size(cfg(retrieval_top_k=2, retrieval_mode="mmr")) == 20


def test_searching_nothing_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, "_get_vectorstore", open_store)
    retrieval.clear_corpus_cache()
    with pytest.raises(ValueError):
        retrieval.retrieve(str(tmp_path / "empty"), "anything", cfg())


def test_the_classic_pipelines_retriever(make_index):
    chroma, _ = make_index(BILLING)
    retriever = retrieval.ConfiguredRetriever(chroma, cfg(retrieval_top_k=2))
    docs = retriever.invoke("refund money")
    assert len(docs) == 2 and retriever.last.trace["kept"] == 2
    assert [d.page_content for d in retriever.get_relevant_documents("refund money")] == [d.page_content for d in docs]


def test_missing_settings_mean_the_defaults(make_index):
    chroma, _ = make_index(BILLING)
    assert len(retrieval.retrieve(chroma, "refund", None).children) == 4
    assert len(retrieval.retrieve(chroma, "refund", {}).children) == 4


# --- what the model reads ---

DOC = ["Alpha " * 40, "Bravo " * 40, "Charlie " * 40, "Delta " * 40, "Echo " * 40]


def chunk_for(chroma, word):
    return next(d for d in retrieval.corpus_of(chroma).docs if word in d.page_content)


def test_the_passage_alone(make_index):
    chroma, files = make_index({"doc": DOC})
    [ctx] = retrieval.assemble([chunk_for(chroma, "Charlie")], files, cfg(retrieval_expand="off"))
    assert not ctx.expanded and ctx.name == "doc" and "Charlie" in ctx.text and "Bravo" not in ctx.text


def test_neighbouring_passages(make_index):
    chroma, files = make_index({"doc": DOC})
    [one] = retrieval.assemble([chunk_for(chroma, "Charlie")], files, cfg(retrieval_expand="neighbors", retrieval_neighbors=1), chroma)
    assert "Bravo" in one.text and "Charlie" in one.text and "Delta" in one.text
    assert "Alpha" not in one.text and "Echo" not in one.text
    [two] = retrieval.assemble([chunk_for(chroma, "Charlie")], files, cfg(retrieval_expand="neighbors", retrieval_neighbors=2), chroma)
    assert "Alpha" in two.text and "Echo" in two.text
    [edge] = retrieval.assemble([chunk_for(chroma, "Alpha")], files, cfg(retrieval_expand="neighbors", retrieval_neighbors=1), chroma)
    assert edge.text.startswith("Alpha") and "Bravo" in edge.text and "Charlie" not in edge.text


def test_neighbours_that_overlap_become_one_passage(make_index):
    chroma, files = make_index({"doc": DOC})
    found = retrieval.assemble([chunk_for(chroma, "Bravo"), chunk_for(chroma, "Charlie")], files,
                               cfg(retrieval_expand="neighbors", retrieval_neighbors=1), chroma)
    assert len(found) == 1 and len(found[0].children) == 2
    far = retrieval.assemble([chunk_for(chroma, "Alpha"), chunk_for(chroma, "Echo")], files,
                             cfg(retrieval_expand="neighbors", retrieval_neighbors=1), chroma)
    assert len(far) == 2


def test_the_whole_document_up_to_the_limit(make_index):
    chroma, files = make_index({"doc": DOC})
    [whole] = retrieval.assemble([chunk_for(chroma, "Charlie")], files, cfg(retrieval_expand="document", retrieval_parent_max_chars=60000), chroma)
    assert all(word in whole.text for word in ("Alpha", "Bravo", "Charlie", "Delta", "Echo")) and whole.start == 0
    [limited] = retrieval.assemble([chunk_for(chroma, "Charlie")], files, cfg(retrieval_expand="document", retrieval_parent_max_chars=600), chroma)
    assert len(limited.text) <= 600 and "Charlie" in limited.text


def test_the_character_limits_are_settings(make_index):
    chroma, files = make_index({"doc": DOC, "other": ["Zulu " * 100]})
    children = [chunk_for(chroma, "Charlie"), chunk_for(chroma, "Zulu")]
    roomy = retrieval.assemble(children, files, cfg(retrieval_expand="document", retrieval_parent_max_chars=60000, retrieval_total_chars=120000), chroma)
    assert sum(len(c.text) for c in roomy) > 1200
    tight = retrieval.assemble(children, files, cfg(retrieval_expand="document", retrieval_parent_max_chars=60000, retrieval_total_chars=1000), chroma)
    assert sum(len(c.text) for c in tight if c.expanded) <= 1000 + 1500


def test_a_section_is_as_big_as_asked(make_index):
    text = "\n\n".join(f"# Part {i}\n\n" + ("word " * 100) for i in range(8))
    chroma, files = make_index({"doc": [text[i:i + 300] for i in range(0, 2400, 300)]})
    child = sorted(retrieval.corpus_of(chroma).docs, key=lambda d: d.metadata["start_index"])[3]
    small = retrieval.assemble([child], files, cfg(retrieval_expand="section", retrieval_parent_size=600))
    large = retrieval.assemble([child], files, cfg(retrieval_expand="section", retrieval_parent_size=6000, retrieval_parent_max_chars=20000))
    assert len(small[0].text) < len(large[0].text)


def test_passages_can_be_read_in_document_order(make_index):
    chroma, files = make_index({"b": ["Bee " * 50], "a": ["Ant " * 50, "Aphid " * 50]})
    children = [chunk_for(chroma, "Bee"), chunk_for(chroma, "Aphid"), chunk_for(chroma, "Ant ")]
    relevance = retrieval.assemble(children, files, cfg(retrieval_expand="off"))
    document = retrieval.assemble(children, files, cfg(retrieval_expand="off", retrieval_order="document"))
    assert [c.name for c in relevance] == ["b", "a", "a"]
    assert [c.name for c in document] == ["a", "a", "b"]
    assert [c.start for c in document[:2]] == sorted(c.start for c in document[:2])


def test_where_each_passage_is_can_be_left_out(make_index):
    chroma, files = make_index({"doc": DOC})
    child = chunk_for(chroma, "Charlie")
    with_location = retrieval.context_text([child], files, cfg(), chroma)
    without = retrieval.context_text([child], files, cfg(retrieval_location_header=False), chroma)
    assert "characters" in with_location and "characters" not in without and without.startswith('From "doc":')


# --- through the agent's search tool ---

def test_search_documents_follows_the_chats_settings(chat_id, make_index, monkeypatch):
    chroma, files = make_index(BILLING)
    box = agent_tools.ToolBox(chat_id, cfg(retrieval_mode="keyword", retrieval_top_k=1, retrieval_expand="off", retrieval_location_header=False))
    box.chroma_db_path, box.files_path = chroma, files
    monkeypatch.setattr(agent_tools, "has_documents", lambda path: True)
    result = box.search_documents("4417")
    assert result.startswith('[1] from "billing":') and "ERR_REFUND_4417" in result and "[2]" not in result
    assert box.retrievals[0]["mode"] == "keyword" and box.retrievals[0]["kept"] == 1
    assert [d.page_content.endswith(ERRORS) for d in box.retrieved_docs] == [True]
    assert box.search_documents("xylophone") == "no matching excerpts found"


def test_the_utility_model_answers_for_the_search_stages(monkeypatch):
    import llm_prompts
    from langchain_core.messages import AIMessage
    built = []

    class Model:
        def __init__(self, content):
            self.content = content

        def invoke(self, messages):
            built.append(messages[0].content)
            return AIMessage(content=self.content)

    config = cfg(llm_utility_model="small")
    monkeypatch.setattr(llm_prompts, "_chat_llm", lambda **kw: built.append(kw) or Model("  reply  "))
    assert retrieval.utility_llm(config)("a question") == "reply"
    assert built[0] == {"config": config, "role": "utility"} and built[1] == "a question"
    monkeypatch.setattr(llm_prompts, "_chat_llm", lambda **kw: Model([{"type": "text", "text": "a"}, "b"]))
    assert retrieval.utility_llm(config)("q") == "ab"


# --- trying a search without answering ---

def test_a_preview_shows_what_the_model_would_read(make_index):
    chroma, files = make_index({"policy": [POLICY, "Shipping: parcels leave the warehouse in two days."]})
    result = retrieval.preview(chroma, files, "money back", cfg(retrieval_top_k=1, retrieval_expand="off"))
    assert result["query"] == "money back" and result["trace"]["kept"] == 1
    assert "Refund policy" in result["context"] and result["chars"] == len(result["context"])
    assert result["pieces"][0]["name"] == "policy" and result["pieces"][0]["matches"] == 1 and result["pieces"][0]["expanded"] is False


def test_a_preview_follows_the_expansion_setting(make_index):
    chroma, files = make_index({"policy": [POLICY, "Shipping: parcels leave the warehouse in two days."]})
    narrow = retrieval.preview(chroma, files, "money back", cfg(retrieval_top_k=1, retrieval_expand="off"))
    wide = retrieval.preview(chroma, files, "money back", cfg(retrieval_top_k=1, retrieval_expand="document"))
    assert wide["chars"] > narrow["chars"] and "Shipping" in wide["context"]
    bare = retrieval.preview(chroma, files, "money back", cfg(retrieval_top_k=1, retrieval_location_header=False))
    assert bare["chars"] < wide["chars"] + 1 and "characters" not in bare["context"].split("\n")[0]
