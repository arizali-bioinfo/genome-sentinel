"""Feature construction: k-mer frequencies, positional encoding, composition.

The feature space is fixed at fit time so that a baseline sequence and its
mutated counterpart are always represented in the same coordinate system.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy import sparse

NT = "ACGT"
AA = "ACDEFGHIKLMNPQRSTVWY"


@dataclass
class FeatureConfig:
    k: int = 4
    use_kmers: bool = True
    use_positional: bool = False
    use_composition: bool = True
    normalise: bool = True          # divide counts by the number of windows


class KmerFeaturizer:
    """Fixed-vocabulary k-mer featuriser with optional positional/compositional blocks."""

    def __init__(self, k: int = 4, alphabet: str = "DNA",
                 use_positional: bool = False, use_composition: bool = True,
                 normalise: bool = True, seq_len: int | None = None):
        self.k = int(k)
        self.alphabet = alphabet
        self.symbols = AA if alphabet == "PROTEIN" else NT
        self.use_positional = use_positional
        self.use_composition = use_composition
        self.normalise = normalise
        self.seq_len = seq_len
        self.vocab_: dict[str, int] = {}
        self.names_: list[str] = []
        self._fitted = False

    # ------------------------------------------------------------------ fit
    def fit(self, sequences: Sequence[str]) -> "KmerFeaturizer":
        self.vocab_ = {"".join(p): i for i, p in
                       enumerate(itertools.product(self.symbols, repeat=self.k))}
        self.names_ = [f"kmer:{m}" for m in self.vocab_]
        if self.seq_len is None and len(sequences):
            self.seq_len = len(sequences[0])
        if self.use_positional:
            self.names_ += [f"pos:{i+1}{b}" for i in range(self.seq_len)
                            for b in self.symbols]
        if self.use_composition:
            self.names_ += [f"comp:{b}" for b in self.symbols] + ["comp:GC", "comp:len"]
        self._fitted = True
        return self

    @property
    def n_features(self) -> int:
        if not self._fitted:
            raise RuntimeError("Featuriser is not fitted.")
        return len(self.names_)

    @property
    def n_kmer_features(self) -> int:
        return len(self.vocab_)

    # ------------------------------------------------------------ transform
    def _kmer_row(self, seq: str) -> dict[int, float]:
        row: dict[int, float] = {}
        k, vocab = self.k, self.vocab_
        n_windows = max(1, len(seq) - k + 1)
        for i in range(len(seq) - k + 1):
            j = vocab.get(seq[i:i + k])
            if j is not None:                      # skips windows with N / IUPAC codes
                row[j] = row.get(j, 0.0) + 1.0
        if self.normalise:
            for j in row:
                row[j] /= n_windows
        return row

    def transform_one(self, seq: str) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Featuriser is not fitted.")
        seq = seq.upper()
        vec = np.zeros(self.n_features, dtype=np.float32)
        for j, v in self._kmer_row(seq).items():
            vec[j] = v
        off = len(self.vocab_)
        if self.use_positional:
            S = len(self.symbols)
            idx = {b: i for i, b in enumerate(self.symbols)}
            for i in range(min(self.seq_len, len(seq))):
                b = idx.get(seq[i])
                if b is not None:
                    vec[off + i * S + b] = 1.0
            off += self.seq_len * S
        if self.use_composition:
            n = max(1, len(seq))
            for i, b in enumerate(self.symbols):
                vec[off + i] = seq.count(b) / n
            vec[off + len(self.symbols)] = (seq.count("G") + seq.count("C")) / n
            vec[off + len(self.symbols) + 1] = len(seq) / max(1, self.seq_len or len(seq))
        return vec

    def transform(self, sequences: Iterable[str]) -> np.ndarray:
        return np.vstack([self.transform_one(s) for s in sequences])

    def fit_transform(self, sequences: Sequence[str]) -> np.ndarray:
        return self.fit(sequences).transform(sequences)

    # ------------------------------------------------------- drift / mapping
    def drift(self, a: str, b: str) -> float:
        """Euclidean distance between the two feature vectors."""
        return float(np.linalg.norm(self.transform_one(a) - self.transform_one(b)))

    def changed_features(self, a: str, b: str, limit: int = 12) -> list[tuple[str, float, float]]:
        va, vb = self.transform_one(a), self.transform_one(b)
        diff = vb - va
        order = np.argsort(-np.abs(diff))
        out = []
        for j in order[:limit]:
            if abs(diff[j]) < 1e-12:
                break
            out.append((self.names_[j], float(va[j]), float(vb[j])))
        return out

    def kmer_positions(self, seq: str) -> list[tuple[int, int]]:
        """(start, vocab_index) for every k-mer occurrence in the sequence."""
        out = []
        for i in range(len(seq) - self.k + 1):
            j = self.vocab_.get(seq[i:i + self.k])
            if j is not None:
                out.append((i, j))
        return out
