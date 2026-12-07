"""
embed.py - turns text into vectors so memory is found by MEANING, not by shared words
("exam" finds "the test on friday").

Uses a small English sentence-embedding model on the CPU, so it never takes VRAM from
the chat model:
    pip install sentence-transformers
    (first run downloads sentence-transformers/all-MiniLM-L6-v2, about 90 MB)

If sentence-transformers is not installed, a word-hashing fallback is used instead.
It works, but only matches shared words (like the old memory.py). The console says
which one is active.

Vectors are cached in memory/embcache_<model>.json (keyed by the text), so restarting
does not re-embed everything. Delete that file any time, it is rebuilt.
"""

import hashlib
import math
import os
import re

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")   # Windows without Developer Mode

from .util import read_json, write_json

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, cache_dir, model_name=MODEL_NAME, prefer_model=True):
        self.model = None
        if prefer_model:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(model_name, device="cpu")
                self.name = model_name.split("/")[-1]
                # cosine thresholds: related topic / same event title / same fact
                self.related, self.event_match, self.same = 0.35, 0.6, 0.85
            except Exception as e:                 # not installed / no internet on first run
                print(f"[memory] embedding model unavailable ({type(e).__name__}), using word matching")
        if self.model is None:
            self.name = "wordhash"
            self.related, self.event_match, self.same = 0.2, 0.4, 0.75
        self.cache_path = os.path.join(cache_dir, f"embcache_{self.name}.json")
        self.cache = read_json(self.cache_path, {})
        self._dirty = False

    # --- public ---------------------------------------------------------------

    def vec(self, text):
        return self.vecs([text])[0]

    def vecs(self, texts):
        keys = [_key(t) for t in texts]
        missing = [t for t, k in zip(texts, keys) if k not in self.cache]
        if missing:
            uniq = list(dict.fromkeys(missing))
            for t, v in zip(uniq, self._encode(uniq)):
                self.cache[_key(t)] = v
            self._dirty = True
        return [self.cache[k] for k in keys]

    def known_word(self, word):
        """Is this an ordinary English word (one whole token in the embedding model's vocabulary)?
        Invented names like "mochi" are not. Without the model, everything counts as known."""
        if self.model is None:
            return True
        return word in self.model.tokenizer.vocab

    def save(self):
        if self._dirty:
            write_json(self.cache_path, self.cache)
            self._dirty = False

    # --- internals ------------------------------------------------------------

    def _encode(self, texts):
        if self.model is not None:
            arr = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            return [[round(float(x), 5) for x in row] for row in arr]
        return [_wordhash(t) for t in texts]


def cosine(a, b):
    """Both vectors are already unit length."""
    return sum(x * y for x, y in zip(a, b))


def _key(text):
    return hashlib.sha1((text or "").strip().lower().encode("utf-8")).hexdigest()[:16]


# --- fallback: hashed bag of words -----------------------------------------------

STOP = set("""a an the i you me my your we our is are was were be been am do does did to of in on at
for and or but so it its that this with what whats how why when who where which can could would
should will just like really about have has had not no yes hi hey hello please ok okay user their
they them he she his her him""".split())
DIM = 512


def _wordhash(text):
    v = [0.0] * DIM
    for w in re.findall(r"[a-z0-9']+", (text or "").lower()):
        w = w.strip("'")
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        if not w or w in STOP:
            continue
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else v
