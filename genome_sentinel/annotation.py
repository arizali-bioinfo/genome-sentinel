"""Disease-relevance layer: variant class, molecular consequence, notation,
motif overlap and a transparent pathogenicity-proxy score.

BOUNDARY — this is a research-support and teaching component. It does not
perform clinical variant classification. The proxy score is a documented
heuristic over sequence-level criteria with every term exposed; it is not a
trained or validated pathogenicity predictor, and no output here supports
diagnosis or patient management.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field, asdict
from typing import Sequence

from .mutations import MutationRecord, SPLICE_ACCEPTOR, SPLICE_DONOR

# Consequence weights. Truncating > missense > silent, as the documented
# severity ordering of molecular consequence classes.
CONSEQUENCE_WEIGHTS = {
    "frameshift": 0.40,
    "nonsense": 0.38,
    "stop_loss": 0.30,
    "splice_site": 0.30,
    "structural": 0.22,
    "duplication": 0.20,
    "inframe_insertion": 0.14,
    "inframe_deletion": 0.14,
    "inframe_duplication": 0.12,
    "missense": 0.18,
    "motif_disruption": 0.16,
    "multi_site": 0.16,
    "silent": 0.03,
    "untranslated": 0.05,
    "unclassified": 0.05,
}

HOTSPOT_MOTIFS = {
    "GT donor consensus": SPLICE_DONOR,
    "AG acceptor consensus": SPLICE_ACCEPTOR,
    "ATG start codon": "ATG",
    "TAA stop codon": "TAA",
    "TAG stop codon": "TAG",
    "TGA stop codon": "TGA",
}


@dataclass
class ScoreTerm:
    name: str
    weight: float
    rationale: str


@dataclass
class VariantAnnotation:
    variant_class: str
    consequence: str
    notation: str
    position_1based: int
    ref: str
    alt: str
    codon_change: str
    residue_change: str
    flanking: str
    local_gc: float
    motif_overlap: list[str]
    conservation_proxy: float | None
    proxy_score: float
    score_terms: list[ScoreTerm]
    caveat: str = ("Synthetic variant generated to test a model. The proxy score is a "
                   "transparent sequence-level heuristic, not a clinical pathogenicity "
                   "prediction. Not for diagnostic use.")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["score_terms"] = [asdict(t) for t in self.score_terms]
        return d


def positional_information_content(sequences: Sequence[str], alphabet: str = "ACGT") -> list[float]:
    """Information content per position, in bits, over an aligned collection.

    This measures constraint *within the supplied dataset*. It is not
    cross-species conservation and must not be read as such.
    """
    if not sequences:
        return []
    n_pos = min(len(s) for s in sequences)
    max_bits = math.log2(len(alphabet))
    out = []
    for i in range(n_pos):
        counts = Counter(s[i] for s in sequences if s[i] in alphabet)
        total = sum(counts.values())
        if total == 0:
            out.append(0.0)
            continue
        h = -sum((c / total) * math.log2(c / total) for c in counts.values() if c)
        out.append(max(0.0, max_bits - h))
    return out


def find_motif_overlap(seq: str, positions: Sequence[int]) -> list[str]:
    hits = []
    pset = set(positions)
    for name, motif in HOTSPOT_MOTIFS.items():
        for m in re.finditer(f"(?={re.escape(motif)})", seq):
            span = set(range(m.start(), m.start() + len(motif)))
            if span & pset:
                hits.append(f"{name} at {m.start()+1}-{m.start()+len(motif)}")
                break
    return hits


def annotate(record: MutationRecord, *,
             information_content: Sequence[float] | None = None,
             model_delta: float | None = None,
             flank: int = 6) -> VariantAnnotation:
    """Describe one mutation the way a variant report would, with an itemised score."""
    seq = record.original
    pos = record.position
    changed = record.changed_positions or ([pos] if not record.inserted_positions else
                                           record.inserted_positions)
    lo, hi = max(0, pos - flank), min(len(seq), pos + flank + 1)
    flanking = f"{seq[lo:pos]}[{seq[pos] if pos < len(seq) else ''}]{seq[pos+1:hi]}"
    window = seq[lo:hi] or seq
    local_gc = (window.count("G") + window.count("C")) / max(1, len(window))

    cons = record.consequence or "unclassified"
    terms: list[ScoreTerm] = []
    w = CONSEQUENCE_WEIGHTS.get(cons, 0.08)
    terms.append(ScoreTerm(
        name=f"Molecular consequence: {cons}", weight=w,
        rationale="Truncating and frameshift events are weighted above missense, "
                  "and missense above silent."))

    overlaps = find_motif_overlap(seq, changed)
    if overlaps:
        terms.append(ScoreTerm(
            name="Overlaps a documented sequence element",
            weight=0.20,
            rationale="; ".join(overlaps)))

    cons_proxy = None
    if information_content is not None and pos < len(information_content):
        vals = [information_content[p] for p in changed if p < len(information_content)]
        if vals:
            cons_proxy = float(sum(vals) / len(vals))
            scaled = min(1.0, cons_proxy / 2.0)        # 2 bits is the maximum for 4 symbols
            terms.append(ScoreTerm(
                name="Positional constraint within the dataset",
                weight=round(0.22 * scaled, 3),
                rationale=f"Mean information content {cons_proxy:.2f} bits at the edited "
                          f"position(s); a property of this collection, not of any genome."))

    if len(changed) > 2:
        terms.append(ScoreTerm(name="Multiple positions altered", weight=0.08,
                               rationale=f"{len(changed)} positions changed in one event."))

    total = min(1.0, sum(t.weight for t in terms))

    if model_delta is not None:
        terms.append(ScoreTerm(
            name="Model response (reported, not scored)", weight=0.0,
            rationale=f"The classifier moved by {model_delta:.3f} in probability. "
                      f"Kept out of the score so that model behaviour and sequence-level "
                      f"disruption stay separable."))

    return VariantAnnotation(
        variant_class=record.mutation_class,
        consequence=cons,
        notation=record.hgvs_like(),
        position_1based=pos + 1,
        ref=record.ref_bases or (seq[pos] if pos < len(seq) else ""),
        alt=record.alt_bases,
        codon_change=f"{record.codon_ref}>{record.codon_alt}" if record.codon_ref else "",
        residue_change=(f"{record.residue_ref}>{record.residue_alt}"
                        if record.residue_ref else ""),
        flanking=flanking,
        local_gc=local_gc,
        motif_overlap=overlaps,
        conservation_proxy=cons_proxy,
        proxy_score=round(total, 3),
        score_terms=terms,
    )


CASE_STUDIES = [
    {
        "name": "Splice-site disruption",
        "mutation_class": "splice_donor_disruption",
        "control_class": "transition",
        "mechanism": "Loss of a splice donor consensus is an established disease mechanism. "
                     "A splice classifier that does not respond to it is relying on "
                     "something other than the signal it was built to detect.",
        "tests": "Whether the model uses the biologically required motif.",
    },
    {
        "name": "Frameshift loss of function",
        "mutation_class": "frameshift_insertion",
        "control_class": "inframe_insertion",
        "mechanism": "A single inserted base shifts the reading frame and alters every "
                     "downstream codon; frameshift variants are a recognised "
                     "loss-of-function mechanism in tumour-suppressor genes.",
        "tests": "Whether a global downstream consequence from one local edit registers.",
    },
    {
        "name": "Single-residue missense substitution",
        "mutation_class": "missense",
        "control_class": "silent",
        "mechanism": "One codon altered so that a single residue changes, as in the "
                     "classic single-substitution disorders.",
        "tests": "Resolution at the finest biological scale, contrasted directly with a "
                 "change that leaves the protein identical.",
    },
]
