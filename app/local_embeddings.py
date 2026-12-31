"""
The embedding model: turns text into the vectors documents are searched by. It always runs on this machine, whichever
provider answers, through gpt4all's copy of llama.cpp.

The network is needed once, to download the model file (274 MB, into ~/.cache/gpt4all). Left to itself, gpt4all also
fetches its catalogue of models from gpt4all.io each time it loads one it already has, so being offline, or their site
being down, failed every upload and search. Here it is told to download only when the file isn't there.
"""

import logging
import os
import threading
from typing import Callable, Dict, List, Optional

import numpy as np
from langchain_core.embeddings import Embeddings

log = logging.getLogger(__name__)

# Changing the model means rebuilding every index: vectors of different models can't be compared
MODEL_FILE = "nomic-embed-text-v1.5.f16.gguf"
MODEL_FOLDER = os.path.join(os.path.expanduser("~"), ".cache", "gpt4all")
_BATCH = 64

# llama.cpp isn't safe to call from two threads at once: a chat's search racing an upload's indexing crashed the whole
# process (`GGML_ASSERT: backend_embd != nullptr`), not just the call. Loading and every call happen under this lock.
_lock = threading.Lock()
_model = None


class EmbeddingModelUnavailable(Exception):
    """The model isn't on this machine and couldn't be downloaded. The message is written for the user."""


def _load():
    """The model, loaded on first use and then kept. Call with the lock held."""
    global _model
    if _model is None:
        from gpt4all import Embed4All
        on_disk = os.path.exists(os.path.join(MODEL_FOLDER, MODEL_FILE))
        os.makedirs(MODEL_FOLDER, exist_ok=True)
        if not on_disk:
            log.info("downloading the embedding model (274 MB, only needed once)")
        try:
            _model = Embed4All(MODEL_FILE, model_path=MODEL_FOLDER, allow_download=not on_disk)
        except Exception as error:
            if on_disk:
                raise
            log.warning("the embedding model could not be downloaded: %s", error)
            raise EmbeddingModelUnavailable(
                "the model that indexes and searches documents isn't on this computer yet, and downloading it (274 MB, "
                "from gpt4all.io) failed. check your internet connection and try again. it is only needed once: after "
                "that, documents work offline.") from error
    return _model


def _embed(texts: List[str], task: str) -> List[List[float]]:
    vectors: List[List[float]] = []
    for start in range(0, len(texts), _BATCH):
        with _lock:         # let go between batches, so a question doesn't wait for a whole document
            # `atlas` and "truncate" are what the indexes made so far were built with
            vectors.extend(_load().embed(texts[start:start + _BATCH], prefix=task, long_text_mode="truncate", atlas=True))
    return vectors


class LocalEmbeddings(Embeddings):
    """The form Chroma wants it in. The model tells stored text from a question by the prefix it is given."""

    def __init__(self):
        self.ready: Dict[str, np.ndarray] = {}      # vectors worked out beforehand (see prepare), by text

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        missing = [text for text in texts if text not in self.ready]
        fresh = iter(_embed(missing, "search_document"))
        return [self.ready[text].tolist() if text in self.ready else next(fresh) for text in texts]

    def prepare(self, texts: List[str], vectors: Dict[str, np.ndarray],
                progress: Optional[Callable[[int, int], None]] = None) -> None:
        """
        Work out the vectors of `texts` now, a batch at a time, so that adding them to a store later is quick. They go
        into `vectors`, and those already in it aren't worked out again. `progress(done, total)` is called before each
        batch and may raise to stop there.
        """
        self.ready = vectors
        missing = [text for text in dict.fromkeys(texts) if text not in vectors]
        done = len(texts) - len(missing)
        for start in range(0, len(missing), _BATCH):
            if progress:
                progress(done + start, len(texts))
            batch = missing[start:start + _BATCH]
            for text, vector in zip(batch, _embed(batch, "search_document")):
                vectors[text] = np.asarray(vector, dtype=np.float32)        # what the model works in, at an eighth of the memory

    def embed_query(self, text: str) -> List[float]:
        return _embed([text], "search_query")[0]
