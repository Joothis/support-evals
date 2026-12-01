"""Okapi BM25 over the doc chunks: dependency-free, deterministic and fast on a ~2k-chunk corpus.

Deterministic retrieval keeps the eval honest. A change in recall@k always comes from a code or
corpus change, never from embedding-model drift. A dense retriever can be added behind the same
`Retriever` protocol and compared on recall@k in the golden set.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from sup_assistant.corpus import Chunk

_TOKEN = re.compile(r"[a-z0-9_]+")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "so",
        "that",
        "the",
        "this",
        "to",
        "use",
        "using",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "you",
        "your",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float

    @property
    def id(self) -> str:
        return self.chunk.id


class Retriever(Protocol):
    def search(self, query: str, k: int = 5) -> list[Hit]: ...


class BM25Retriever:
    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        # Heading and doc path are repeated into the indexed text: they are the strongest topic signal.
        self._tfs = [Counter(tokenize(f"{c.heading} {c.heading} {c.doc} {c.text}")) for c in self.chunks]
        self._lens = [sum(tf.values()) for tf in self._tfs]
        self._avg = sum(self._lens) / max(len(self._lens), 1)
        df: Counter[str] = Counter()
        for tf in self._tfs:
            df.update(tf.keys())
        n = len(self.chunks)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, k: int = 5) -> list[Hit]:
        terms = tokenize(query)
        scored: list[tuple[float, int]] = []
        for i, tf in enumerate(self._tfs):
            s = 0.0
            for t in terms:
                f = tf.get(t)
                if f:
                    norm = f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self._lens[i] / self._avg))
                    s += self._idf[t] * norm
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [Hit(self.chunks[i], round(s, 4)) for s, i in scored[:k]]
