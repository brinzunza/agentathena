"""app/local_embeddings.py: once the model file is here, indexing and searching must not touch the network."""

import sys
import threading
import time
import types

import pytest

import local_embeddings


class FakeModel:
    """Stands in for gpt4all's Embed4All, which asks the network for its catalogue whenever downloading is allowed."""
    made = []
    offline = False
    busy = 0
    overlapped = False

    def __init__(self, name, model_path=None, allow_download=True):
        if allow_download and FakeModel.offline:
            raise ConnectionError("Failed to resolve 'gpt4all.io'")
        FakeModel.made.append({"name": name, "allow_download": allow_download})
        self.calls = []

    def embed(self, texts, **options):
        FakeModel.busy += 1
        FakeModel.overlapped = FakeModel.overlapped or FakeModel.busy > 1
        time.sleep(0.002)
        self.calls.append((len(texts), options["prefix"]))
        FakeModel.busy -= 1
        return [[float(len(text))] for text in texts]


@pytest.fixture(autouse=True)
def fake_model(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "gpt4all", types.SimpleNamespace(Embed4All=FakeModel))
    monkeypatch.setattr(local_embeddings, "MODEL_FOLDER", str(tmp_path / "models"))
    monkeypatch.setattr(local_embeddings, "_model", None)
    monkeypatch.setattr(FakeModel, "made", [])
    monkeypatch.setattr(FakeModel, "offline", False)
    monkeypatch.setattr(FakeModel, "overlapped", False)


def put_model_on_disk(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / local_embeddings.MODEL_FILE).write_bytes(b"gguf")


def test_a_model_already_here_is_used_offline(tmp_path):
    put_model_on_disk(tmp_path)
    FakeModel.offline = True
    embeddings = local_embeddings.LocalEmbeddings()
    assert embeddings.embed_documents(["a", "bbb"]) == [[1.0], [3.0]]
    assert embeddings.embed_query("cc") == [2.0]
    assert [made["allow_download"] for made in FakeModel.made] == [False]      # loaded once, without the network


def test_a_missing_model_is_downloaded():
    assert local_embeddings.LocalEmbeddings().embed_query("cc") == [2.0]
    assert [made["allow_download"] for made in FakeModel.made] == [True]


def test_a_failed_download_says_what_to_do_and_can_be_tried_again():
    FakeModel.offline = True
    with pytest.raises(local_embeddings.EmbeddingModelUnavailable, match="check your internet connection"):
        local_embeddings.LocalEmbeddings().embed_query("cc")
    FakeModel.offline = False
    assert local_embeddings.LocalEmbeddings().embed_query("cc") == [2.0]


def test_documents_and_questions_are_told_apart_and_long_lists_are_split(tmp_path):
    put_model_on_disk(tmp_path)
    embeddings = local_embeddings.LocalEmbeddings()
    assert len(embeddings.embed_documents(["x"] * 130)) == 130
    embeddings.embed_query("q")
    assert local_embeddings._model.calls == [(64, "search_document"), (64, "search_document"), (2, "search_document"), (1, "search_query")]
    assert embeddings.embed_documents([]) == []


def test_two_threads_never_use_the_model_at_once(tmp_path):
    put_model_on_disk(tmp_path)
    threads = [threading.Thread(target=local_embeddings.LocalEmbeddings().embed_documents, args=(["x"] * 200,)) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not FakeModel.overlapped and len(FakeModel.made) == 1


def test_vectors_prepared_beforehand_are_used_and_a_stopped_run_goes_on_where_it_was(tmp_path):
    put_model_on_disk(tmp_path)
    texts = [f"{'x' * (n % 50)}{n}" for n in range(150)]
    vectors = {}

    def stop_at_the_third_batch(done, total):
        if done >= 128:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        local_embeddings.LocalEmbeddings().prepare(texts, vectors, stop_at_the_third_batch)
    assert len(vectors) == 128
    embeddings, seen = local_embeddings.LocalEmbeddings(), []
    embeddings.prepare(texts, vectors, lambda done, total: seen.append((done, total)))
    assert seen == [(128, 150)]
    calls = len(local_embeddings._model.calls)
    assert embeddings.embed_documents(texts) == [[float(len(text))] for text in texts]
    assert len(local_embeddings._model.calls) == calls          # nothing was worked out twice
    assert embeddings.embed_documents(["new", texts[0]]) == [[3.0], [float(len(texts[0]))]]
