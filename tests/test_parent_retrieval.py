"""
Small-to-big retrieval: the search matches small chunks, and the model is given the larger section of the document
each one sits in. These tests build chunks the way indexing does (the same splitter, a summary in front) over a real
Markdown file, so the offsets that link a chunk to its section are the real ones.
"""

import os

import pytest
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import agent_tools as tools
import document_processor as dp
from fakes import retrieving


def make_document(sections=6, words_per_section=420):
    """A Markdown document of several headed sections, each a few thousand characters long."""
    parts = []
    for n in range(1, sections + 1):
        body = " ".join(f"s{n}w{i}" for i in range(words_per_section))
        parts.append(f"# Section {n}\n\n{body}")
    return "\n\n".join(parts)


def index_children(text, file_name):
    """The chunks indexing would store for this text: 1200 characters, a summary line in front of each."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200, add_start_index=True)
    children = []
    for chunk in splitter.create_documents([text]):
        children.append(Document(
            page_content=f"A summary of the chunk.\n{chunk.page_content}",
            metadata={"file_name": file_name, "start_index": chunk.metadata["start_index"], "chunk_length": len(chunk.page_content)},
        ))
    return children


@pytest.fixture
def library(tmp_path):
    files = tmp_path / "files"
    files.mkdir()
    text = make_document()
    (files / "report.md").write_text(text, encoding="utf-8")
    # The chunks name the folder they were indexed from, which need not be this one (a copied chat, a branch)
    children = index_children(text, "chats/some-other-chat/files/report.md")
    return {"files": str(files), "text": text, "children": children}


def child_containing(library, marker):
    return next(c for c in library["children"] if marker in c.page_content)


def test_a_matched_chunk_is_widened_to_the_section_around_it(library):
    child = child_containing(library, "s3w200")
    [found] = dp.expand_to_parents([child], library["files"])
    assert found.expanded and found.name == "report"
    assert len(found.text) > len(child.page_content) * 1.5          # wider than the chunk
    assert child.page_content.split("\n", 1)[1] in found.text      # and still contains the chunk itself
    assert "# Section 3" in found.text                              # including where it starts
    assert found.text == library["text"][found.start:found.end] and found.total == len(library["text"])


def test_the_widened_text_stays_within_the_limit_for_one_result(library):
    for child in library["children"]:
        [found] = dp.expand_to_parents([child], library["files"])
        assert found.expanded and len(found.text) <= dp.PARENT_MAX_CHARS


def test_chunks_in_the_same_section_become_one_result(library):
    a, b = child_containing(library, "s2w10 "), child_containing(library, "s2w350 ")
    assert a is not b
    [found] = dp.expand_to_parents([a, b], library["files"])
    assert found.children == [a, b]
    assert a.page_content.split("\n", 1)[1] in found.text and b.page_content.split("\n", 1)[1] in found.text


def test_chunks_in_different_sections_stay_separate_in_ranked_order(library):
    far, near_start = child_containing(library, "s5w100"), child_containing(library, "s1w100")
    found = dp.expand_to_parents([far, near_start], library["files"])
    assert [f.children for f in found] == [[far], [near_start]]
    assert found[0].start > found[1].start


def test_all_results_together_stay_within_the_total(library):
    spread = [child_containing(library, f"s{n}w200") for n in range(1, 6)]
    found = dp.expand_to_parents(spread, library["files"], total_chars=7000)
    widened = sum(len(f.text) for f in found if f.expanded)
    assert widened <= 7000
    assert found[0].expanded                                        # the best match is always widened first
    assert all(f.children == [spread[i]] for i, f in enumerate(found))      # and no hit is dropped


def test_a_section_longer_than_the_limit_is_trimmed_around_the_best_match(library):
    child = child_containing(library, "s4w300")
    [found] = dp.expand_to_parents([child], library["files"], parent_max_chars=1500)
    assert len(found.text) == 1500
    assert child.page_content.split("\n", 1)[1] in found.text


def test_a_missing_document_gives_back_the_chunk_itself(library, tmp_path):
    child = child_containing(library, "s2w10 ")
    [found] = dp.expand_to_parents([child], str(tmp_path / "nowhere"))
    assert not found.expanded and found.text == child.page_content and found.children == [child]


def test_a_document_that_changed_since_it_was_indexed_gives_back_the_chunk_itself(library):
    child = child_containing(library, "s3w200")
    with open(os.path.join(library["files"], "report.md"), "w", encoding="utf-8") as f:
        f.write("completely different text " * 500)
    [found] = dp.expand_to_parents([child], library["files"])
    assert not found.expanded and found.text == child.page_content


def test_a_chunk_with_no_position_gives_back_itself(library):
    loose = Document(page_content="no position recorded", metadata={"file_name": "report.md"})
    [found] = dp.expand_to_parents([loose], library["files"])
    assert not found.expanded and found.text == "no position recorded"


def test_sections_are_worked_out_once_per_version_of_a_file(library, monkeypatch):
    dp._spans_cache.clear()
    calls = []
    real = dp._split_into_sections
    monkeypatch.setattr(dp, "_split_into_sections", lambda text, size=dp.PARENT_CHUNK_SIZE: calls.append(1) or real(text, size))
    child = child_containing(library, "s2w10 ")
    dp.expand_to_parents([child], library["files"])
    dp.expand_to_parents([child], library["files"])
    assert len(calls) == 1
    path = os.path.join(library["files"], "report.md")
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n\nmore text added later")
    os.utime(path, ns=(10**18, 10**18))                             # a new modification time, whatever the clock says
    dp.expand_to_parents([child], library["files"])
    assert len(calls) == 2


def test_parents_text_labels_each_piece(library):
    child = child_containing(library, "s3w200")
    own = Document(page_content="loose chunk", metadata={"file_name": "x/other.md"})
    text = dp.parents_text(dp.expand_to_parents([child, own], library["files"]))
    assert text.startswith('From "report" (characters ')
    assert '\n\nFrom "other":\nloose chunk' in text


# --- through the agent's search tool ---

def make_box(chat_id, monkeypatch, library, children):
    import chat_manager
    box = tools.ToolBox(chat_id, chat_manager.get_config(chat_id))
    box.files_path = library["files"]
    monkeypatch.setattr(tools, "has_documents", lambda path: True)
    monkeypatch.setattr(tools, "retrieve", retrieving(children))
    return box


def test_search_documents_gives_the_model_the_wider_section_but_cites_the_chunk(chat_id, monkeypatch, library):
    child = child_containing(library, "s3w200")
    box = make_box(chat_id, monkeypatch, library, [child])
    result = box.search_documents("what does section 3 say")
    assert '[1] from "report" (characters ' in result and "# Section 3" in result
    assert len(result) > len(child.page_content) * 1.5
    # What is cited and highlighted is still the small chunk that matched
    assert box.retrieved_docs == [child]


def test_search_documents_still_reads_when_the_document_cannot_be_widened(chat_id, monkeypatch, library):
    child = child_containing(library, "s3w200")
    box = make_box(chat_id, monkeypatch, library, [child])
    box.files_path = library["files"] + "-gone"
    result = box.search_documents("anything")
    assert result.startswith('[1] from "report":') and "s3w200" in result


def test_search_documents_lists_each_section_once_when_several_chunks_hit_it(chat_id, monkeypatch, library):
    a, b = child_containing(library, "s2w10 "), child_containing(library, "s2w350 ")
    box = make_box(chat_id, monkeypatch, library, [a, b])
    result = box.search_documents("section two")
    assert result.count("# Section 2") == 1 and "[2]" not in result
    assert box.retrieved_docs == [a, b]


# --- citations: the chunk that matched, and the section the model read around it ---

def test_a_citation_names_the_section_the_model_read_as_well_as_the_chunk(library):
    from qa_workflow import get_sources_metadata
    child = child_containing(library, "s3w200")
    [found] = dp.expand_to_parents([child], library["files"])
    [source] = get_sources_metadata([child])
    assert source == {"name": "report", "start_index": child.metadata["start_index"], "length": child.metadata["chunk_length"],
                      "parent_start": found.start, "parent_end": found.end}
    assert source["parent_start"] <= source["start_index"] and source["start_index"] + source["length"] <= source["parent_end"]


def test_chunks_in_one_section_share_its_span_in_their_citations(library):
    from qa_workflow import get_sources_metadata
    a, b = child_containing(library, "s2w10 "), child_containing(library, "s2w350 ")
    dp.expand_to_parents([a, b], library["files"])
    first, second = get_sources_metadata([a, b])
    assert (first["parent_start"], first["parent_end"]) == (second["parent_start"], second["parent_end"])
    assert first["start_index"] != second["start_index"]


def test_a_citation_has_no_section_when_the_chunk_was_read_alone(library, tmp_path):
    from qa_workflow import get_sources_metadata
    child = child_containing(library, "s3w200")
    dp.expand_to_parents([child], str(tmp_path / "nowhere"))
    [source] = get_sources_metadata([child])
    assert "parent_start" not in source and "parent_end" not in source
