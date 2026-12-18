"""Retrieve real sequences from NCBI, so the audit can be run on actual genes.

The dashboard is dataset-agnostic by design: the classifier is trained on a
labelled collection, and any sequence can then be put in front of the frozen
model. This module supplies the second half of that — a real GenBank record,
fetched live from the NCBI Nucleotide database through E-utilities.

A fetched record carries no class label, so it is a *test subject*, never
training data. It is cut into windows of the length the model was trained on,
and each window is classified and mutated exactly like a benchmark sequence.

NCBI usage policy: no API key is required for light use, requests are limited
to three per second, and a contact tool name is sent in the query string.
See https://www.ncbi.nlm.nih.gov/books/NBK25497/
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, asdict

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL = "genome-sentinel"
TIMEOUT = 20
MAX_BASES = 100_000
_MIN_INTERVAL = 0.34          # NCBI allows three requests a second
_last_call = 0.0

# A few records worth auditing, each with a reason a viva panel would accept.
PRESETS = [
    {"accession": "NM_000518", "label": "HBB — human beta-globin",
     "why": "The classic single-substitution disorder: one base change causes sickle-cell anaemia."},
    {"accession": "NM_000546", "label": "TP53 — tumour suppressor",
     "why": "The most frequently mutated gene in human cancer."},
    {"accession": "NM_007294", "label": "BRCA1 — DNA repair",
     "why": "Splice-site variants in BRCA1 are a recognised cause of hereditary breast cancer."},
    {"accession": "NM_000492", "label": "CFTR — cystic fibrosis",
     "why": "Frameshift and splice variants here are well characterised clinically."},
    {"accession": "NM_004006", "label": "DMD — dystrophin",
     "why": "Frame-preserving and frame-shifting deletions give different disease severity."},
]


class FetchError(RuntimeError):
    """A retrieval that failed for a reason worth showing the user."""


@dataclass
class FetchedRecord:
    accession: str
    description: str
    sequence: str
    length: int
    source: str = "NCBI Nucleotide (E-utilities)"
    truncated: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _throttle() -> None:
    global _last_call
    gap = time.monotonic() - _last_call
    if gap < _MIN_INTERVAL:
        time.sleep(_MIN_INTERVAL - gap)
    _last_call = time.monotonic()


def _get(endpoint: str, params: dict) -> str:
    _throttle()
    url = f"{EUTILS}/{endpoint}?" + urllib.parse.urlencode({**params, "tool": TOOL})
    req = urllib.request.Request(url, headers={"User-Agent": f"{TOOL}/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            return r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        raise FetchError(f"NCBI returned HTTP {e.code}. Try again in a moment.") from e
    except urllib.error.URLError as e:
        raise FetchError(
            "Could not reach NCBI. This feature needs an internet connection; "
            f"everything else in the framework works offline. ({e.reason})") from e
    except TimeoutError as e:
        raise FetchError("NCBI did not answer within 20 seconds. Try again.") from e


def _looks_like_accession(q: str) -> bool:
    return bool(re.fullmatch(r"[A-Z]{1,2}_?\d{5,9}(\.\d+)?", q.strip(), re.I))


def search(query: str, db: str = "nuccore", retmax: int = 1) -> list[str]:
    """Resolve a free-text query (a gene name) to accession identifiers."""
    raw = _get("esearch.fcgi", {"db": db, "term": query, "retmax": retmax,
                                "retmode": "json", "sort": "relevance"})
    try:
        ids = json.loads(raw)["esearchresult"]["idlist"]
    except (ValueError, KeyError) as e:
        raise FetchError("NCBI sent a response that could not be read.") from e
    if not ids:
        raise FetchError(f"NCBI found no nucleotide record for {query!r}.")
    return ids


def _parse_fasta(text: str) -> tuple[str, str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines or not lines[0].startswith(">"):
        raise FetchError("NCBI did not return a FASTA record.")
    header = lines[0][1:].strip()
    seq = "".join(lines[1:]).upper().replace("U", "T")
    if not seq:
        raise FetchError("The record NCBI returned contains no sequence.")
    return header, seq


def fetch(query: str, db: str = "nuccore") -> FetchedRecord:
    """Fetch one nucleotide record by accession, or by gene name via a search."""
    query = (query or "").strip()
    if not query:
        raise FetchError("Type an accession number or a gene name first.")
    if len(query) > 120:
        raise FetchError("That query is too long to be an accession or a gene name.")

    uid = query if _looks_like_accession(query) else search(query, db=db)[0]
    text = _get("efetch.fcgi", {"db": db, "id": uid, "rettype": "fasta", "retmode": "text"})
    header, seq = _parse_fasta(text)

    truncated = len(seq) > MAX_BASES
    if truncated:
        seq = seq[:MAX_BASES]

    accession = header.split()[0]
    description = header[len(accession):].strip() or accession
    return FetchedRecord(accession=accession, description=description,
                         sequence=seq, length=len(seq), truncated=truncated)


def windows(seq: str, size: int, step: int | None = None) -> list[dict]:
    """Cut a long record into fixed-length windows the trained model can accept.

    The model's feature space is fixed at training time, positional features
    included, so a record is only comparable to the training data when it is
    read in pieces of that same length.
    """
    size = int(size)
    if size <= 0:
        raise FetchError("The model's sequence length is not known yet.")
    step = int(step or size)
    if len(seq) < size:
        raise FetchError(
            f"This record is {len(seq)} bases long; the model needs at least {size}.")
    return [{"start": i + 1, "end": i + size, "sequence": seq[i:i + size]}
            for i in range(0, len(seq) - size + 1, step)]
