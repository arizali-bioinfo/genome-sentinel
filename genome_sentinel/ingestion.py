"""Universal dataset ingestion: accept any labelled sequence collection.

Handles FASTA, CSV and TSV, detects the alphabet, infers the sequence and label
columns, audits quality and reports a profile before any model is fitted.
"""
from __future__ import annotations

import csv
import io
import re
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable, Sequence

DNA = set("ACGT")
RNA = set("ACGU")
AMBIGUOUS_NT = set("NRYKMSWBDHV")
PROTEIN = set("ACDEFGHIKLMNPQRSTVWY*")


@dataclass
class DatasetProfile:
    """Everything the ingestion layer reports before a model is trained."""
    n_records: int
    n_classes: int
    classes: list[str]
    class_counts: dict[str, int]
    alphabet: str                 # "DNA" | "RNA" | "PROTEIN"
    observed_symbols: dict[str, int]
    length_min: int
    length_max: int
    length_median: int
    gc_content: float | None
    n_duplicates: int
    n_ambiguous_records: int
    ambiguous_symbols: dict[str, int]
    imbalance_ratio: float
    flags: list[str] = field(default_factory=list)
    source: str = ""
    normalised_length: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    def summary_lines(self) -> list[str]:
        out = [
            f"{self.n_records} records, {self.n_classes} classes ({', '.join(self.classes)})",
            f"alphabet detected: {self.alphabet}",
            f"length {self.length_min}-{self.length_max} (median {self.length_median})",
        ]
        if self.gc_content is not None:
            out.append(f"mean GC content {self.gc_content:.1%}")
        out.append(f"class balance {self.class_counts}")
        out.extend(f"FLAG: {f}" for f in self.flags)
        return out


@dataclass
class Dataset:
    sequences: list[str]
    labels: list[str]
    ids: list[str]
    profile: DatasetProfile
    ground_truth: dict | None = None   # known motif windows, synthetic data only

    def __len__(self) -> int:
        return len(self.sequences)

    @property
    def classes(self) -> list[str]:
        return self.profile.classes

    def y_index(self) -> list[int]:
        idx = {c: i for i, c in enumerate(self.profile.classes)}
        return [idx[l] for l in self.labels]


# --------------------------------------------------------------------- parsing
def _sniff_delimiter(text: str) -> str:
    head = "\n".join(text.splitlines()[:20])
    try:
        return csv.Sniffer().sniff(head, delimiters=",\t;|").delimiter
    except csv.Error:
        counts = {d: head.count(d) for d in ",\t;|"}
        return max(counts, key=counts.get) if max(counts.values()) else ","


def _parse_fasta(text: str, label_pattern: str | None = None) -> tuple[list[str], list[str], list[str]]:
    ids, seqs, labels = [], [], []
    cur_id, cur_label, buf = None, None, []
    pat = re.compile(label_pattern) if label_pattern else re.compile(
        r"[|,;\s]([A-Za-z0-9_\-+]+)\s*$")

    def flush():
        if cur_id is not None and buf:
            ids.append(cur_id)
            seqs.append("".join(buf).upper())
            labels.append(cur_label or "UNLABELLED")

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            flush()
            header = line[1:].strip()
            cur_id = header.split()[0] if header else f"seq{len(ids)+1}"
            m = pat.search(header)
            cur_label = m.group(1) if m else "UNLABELLED"
            buf = []
        else:
            buf.append(re.sub(r"\s", "", line))
    flush()
    return ids, seqs, labels


def _infer_columns(rows: list[list[str]], header: list[str] | None) -> tuple[int, int, int | None]:
    """Return (sequence_col, label_col, id_col) inferred from content."""
    n_cols = max(len(r) for r in rows)
    scores, cards, lengths = [], [], []
    for c in range(n_cols):
        vals = [r[c] for r in rows if len(r) > c]
        if not vals:
            scores.append(-1); cards.append(0); lengths.append(0); continue
        alpha_hits = sum(1 for v in vals if len(v) > 8 and
                         sum(ch in "ACGTUNRYKMSWBDHV" for ch in v.upper()) / max(1, len(v)) > 0.9)
        scores.append(alpha_hits / len(vals))
        cards.append(len(set(vals)))
        lengths.append(sum(len(v) for v in vals) / len(vals))

    seq_col = max(range(n_cols), key=lambda c: (scores[c], lengths[c]))
    # label column: low cardinality, not the sequence column
    cand = [c for c in range(n_cols) if c != seq_col and 1 < cards[c] <= max(20, len(rows) // 10)]
    if header:
        for c in cand:
            if header[c].strip().lower() in {"label", "class", "target", "y", "category"}:
                return seq_col, c, None
    label_col = min(cand, key=lambda c: cards[c]) if cand else (n_cols - 1 if n_cols > 1 else seq_col)
    id_col = next((c for c in range(n_cols) if c not in (seq_col, label_col)
                   and cards[c] > len(rows) * 0.8), None)
    return seq_col, label_col, id_col


def _parse_table(text: str) -> tuple[list[str], list[str], list[str]]:
    delim = _sniff_delimiter(text)
    reader = list(csv.reader(io.StringIO(text), delimiter=delim))
    reader = [r for r in reader if any(x.strip() for x in r)]
    if not reader:
        raise ValueError("No rows found in the uploaded table.")
    header = None
    first = reader[0]
    looks_like_header = all(
        not re.fullmatch(r"[ACGTUNacgtun]{8,}", c.strip()) for c in first)
    if looks_like_header and len(reader) > 1:
        header, rows = first, reader[1:]
    else:
        rows = reader
    seq_c, lab_c, id_c = _infer_columns(rows, header)
    seqs, labels, ids = [], [], []
    for i, r in enumerate(rows):
        if len(r) <= max(seq_c, lab_c):
            continue
        s = re.sub(r"\s", "", r[seq_c]).upper()
        if len(s) < 4:
            continue
        seqs.append(s)
        labels.append(r[lab_c].strip() or "UNLABELLED")
        ids.append(r[id_c].strip() if id_c is not None and len(r) > id_c else f"seq{i+1}")
    return ids, seqs, labels


# ------------------------------------------------------------------- profiling
def detect_alphabet(sequences: Iterable[str]) -> tuple[str, Counter]:
    symbols = Counter()
    for s in sequences:
        symbols.update(s)
    core = set(symbols) - AMBIGUOUS_NT - {"-", "."}
    if core and core <= RNA | {"T"} and "U" in symbols and symbols["U"] > symbols.get("T", 0):
        return "RNA", symbols
    if core <= DNA | RNA:
        return "DNA", symbols
    return "PROTEIN", symbols


def profile_dataset(sequences: Sequence[str], labels: Sequence[str],
                    source: str = "", normalised_length: int | None = None) -> DatasetProfile:
    alphabet, symbols = detect_alphabet(sequences)
    lengths = sorted(len(s) for s in sequences)
    counts = Counter(labels)
    classes = sorted(counts)
    amb = {k: v for k, v in symbols.items() if k in AMBIGUOUS_NT and alphabet != "PROTEIN"}
    n_amb_records = sum(1 for s in sequences if any(ch in AMBIGUOUS_NT for ch in s)) \
        if alphabet != "PROTEIN" else 0
    gc = None
    if alphabet in ("DNA", "RNA"):
        gc = sum((s.count("G") + s.count("C")) / max(1, len(s)) for s in sequences) / max(1, len(sequences))
    biggest, smallest = max(counts.values()), min(counts.values())
    flags = []
    if biggest / max(1, smallest) > 3:
        flags.append(f"class imbalance {biggest}:{smallest} — metrics are macro-averaged and "
                     f"precision-recall AUC is preferred")
    dups = len(sequences) - len(set(sequences))
    if dups:
        flags.append(f"{dups} duplicate sequences reported, not removed")
    if n_amb_records:
        flags.append(f"{n_amb_records} records contain ambiguous symbols "
                     f"({', '.join(sorted(amb))}) — k-mers spanning them are skipped")
    if lengths[0] != lengths[-1]:
        flags.append(f"variable sequence length {lengths[0]}-{lengths[-1]}; "
                     f"normalised to the median for positional features")
    if len(classes) < 2:
        flags.append("only one class present — supervised training is not possible")
    return DatasetProfile(
        n_records=len(sequences), n_classes=len(classes), classes=classes,
        class_counts=dict(counts), alphabet=alphabet,
        observed_symbols=dict(symbols.most_common()),
        length_min=lengths[0], length_max=lengths[-1],
        length_median=lengths[len(lengths) // 2],
        gc_content=gc, n_duplicates=dups, n_ambiguous_records=n_amb_records,
        ambiguous_symbols=amb, imbalance_ratio=biggest / max(1, smallest),
        flags=flags, source=source, normalised_length=normalised_length,
    )


def normalise_lengths(sequences: list[str], target: int, pad: str = "N") -> list[str]:
    return [s[:target] if len(s) >= target else s + pad * (target - len(s)) for s in sequences]


def load_dataset(source: str | Path, *, text: str | None = None,
                 normalise: bool = True) -> Dataset:
    """Load from a path or from raw pasted text. Format is detected, not declared."""
    if text is None:
        path = Path(source)
        text = path.read_text(encoding="utf-8", errors="replace")
        name = path.name
    else:
        name = str(source)
    text = text.strip()
    if not text:
        raise ValueError("Empty input.")
    if text.lstrip().startswith(">"):
        ids, seqs, labels = _parse_fasta(text)
    else:
        ids, seqs, labels = _parse_table(text)
    if len(seqs) < 20:
        raise ValueError(f"Only {len(seqs)} usable records found; at least 20 are needed "
                         f"to train and hold out a test set.")
    norm_len = None
    if normalise and len(set(len(s) for s in seqs)) > 1:
        lengths = sorted(len(s) for s in seqs)
        norm_len = lengths[len(lengths) // 2]
        seqs = normalise_lengths(seqs, norm_len)
    prof = profile_dataset(seqs, labels, source=name, normalised_length=norm_len)
    return Dataset(sequences=seqs, labels=labels, ids=ids, profile=prof)
