"""Noticing a model stuck repeating itself (app/repetition.py), without cutting off replies that are merely regular."""

import pytest

import qa_workflow
from repetition import CHECK_EVERY_CHARS, LOOP_NOTICE, LoopGuard, loop_end

VARIANT = "* Ysasi (also appears as a variant of Isunza)\n"
PLACE = "* Ysasi (also appears as a place name)\n"


def kept(text):
    end = loop_end(text)
    return None if end is None else text[:end].rstrip()


@pytest.mark.parametrize("unit", [VARIANT, VARIANT + VARIANT + PLACE, "and so on, ", "A whole paragraph. " * 3 + "Ends.\n\n"])
def test_a_passage_repeated_over_and_over_is_a_loop(unit):
    intro = "The documents mention:\n\n* Isunza\n"
    result = kept(intro + unit * 100)
    assert result.startswith(intro.rstrip()) and len(result) <= len(intro + unit)


def test_the_repeated_line_is_kept_when_the_one_before_it_ends_the_same_way():
    assert kept("* Isasi (also appears as a variant of Isunza)\n" + VARIANT * 40).endswith(VARIANT.strip())


def test_it_is_a_loop_wherever_in_the_passage_the_reply_has_got_to():
    text = "Names:\n" + (VARIANT + VARIANT + PLACE) * 30
    assert all(loop_end(text[:len(text) - cut]) is not None for cut in range(0, 140))


def test_a_loop_in_a_numbered_list_is_one_too():
    text = "Names:\n" + "".join(f"{n}. Ysasi, a variant of Isunza\n" for n in range(1, 60))
    assert kept(text) == "Names:\n1. Ysasi, a variant of Isunza"


@pytest.mark.parametrize("text", [
    "",
    "short",
    VARIANT * 4,                                                                   # a few repeats are not a loop
    "| name | count |\n|---|---|\n" + "".join(f"| item {n} | {n * 7} |\n" for n in range(200)),
    "".join(f"{n}. Name number {n * 13}, found on page {n}\n" for n in range(200)),
    "".join(f"    values[{n}] = 0\n" for n in range(200)),
    "Title\n" + "-" * 3000,
    "a table cell" + " " * 3000,
    " ".join(f"word{n * n}" for n in range(2000)),
])
def test_regular_text_is_not_a_loop(text):
    assert loop_end(text) is None


def test_the_guard_speaks_up_soon_after_the_loop_begins():
    guard, fed = LoopGuard("Names:\n"), 0
    while (result := guard.feed(VARIANT)) is None:
        fed += len(VARIANT)
        assert fed < 1000 + CHECK_EVERY_CHARS
    assert result == "Names:\n" + VARIANT.strip()


def test_the_classic_pipeline_stops_a_loop_too(chat_id, monkeypatch):
    class Generator:
        def stream(self, _):
            yield from ["Names:\n", *[VARIANT] * 500]

    monkeypatch.setattr(qa_workflow, "get_generator", lambda **kw: Generator())
    monkeypatch.setattr(qa_workflow, "has_documents", lambda path: False)
    events = list(qa_workflow.classic_events(chat_id, "names?", "", "db", "files"))
    kinds = [e["type"] for e in events]
    assert kinds[-4:] == ["reset", "chunk", "notice", "complete"] and len(kinds) < 60
    assert events[-3]["content"] == "Names:\n" + VARIANT.strip() and events[-2]["message"] == LOOP_NOTICE


def test_ollama_models_are_kept_from_repeating_themselves():
    import llm_config
    assert llm_config.get_llm(provider="ollama", model="llama3.2:latest").repeat_penalty == llm_config.OLLAMA_REPEAT_PENALTY > 1
