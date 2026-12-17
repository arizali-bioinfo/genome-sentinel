"""Biological mutation engine.

Every edit is typed by its mechanism and, where a reading frame applies, by its
molecular consequence obtained from translating the affected codon.

Simulated variants are synthetic constructs for model testing. They are not
observed variants and carry no evidence of occurrence or effect in any organism.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field, asdict
from typing import Callable, Sequence

NT = "ACGT"
PURINES, PYRIMIDINES = "AG", "CT"

# Standard genetic code, TCAG ordering on each position.
_AA_TABLE = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
_ORDER = {"T": 0, "C": 1, "A": 2, "G": 3}

SPLICE_DONOR = "GT"       # 5' consensus at the intron start
SPLICE_ACCEPTOR = "AG"    # 3' consensus at the intron end


def translate(codon: str) -> str:
    """Translate one codon with the standard genetic code. '*' is a stop."""
    codon = codon.upper().replace("U", "T")
    if len(codon) != 3 or any(c not in _ORDER for c in codon):
        return "X"
    return _AA_TABLE[_ORDER[codon[0]] * 16 + _ORDER[codon[1]] * 4 + _ORDER[codon[2]]]


def translate_seq(seq: str, frame: int = 0) -> str:
    seq = seq.upper()
    return "".join(translate(seq[i:i + 3]) for i in range(frame, len(seq) - 2, 3))


def transition_of(base: str) -> str:
    return {"A": "G", "G": "A", "C": "T", "T": "C"}.get(base, base)


def transversions_of(base: str) -> list[str]:
    return list(PYRIMIDINES) if base in PURINES else list(PURINES)


@dataclass
class MutationRecord:
    """A complete, reproducible description of one edit."""
    mutation_class: str
    position: int                     # 0-based
    frame: int
    original: str
    mutated: str
    changed_positions: list[int] = field(default_factory=list)
    inserted_positions: list[int] = field(default_factory=list)
    length_delta: int = 0
    ref_bases: str = ""
    alt_bases: str = ""
    codon_ref: str = ""
    codon_alt: str = ""
    codon_offset: int | None = None
    residue_ref: str = ""
    residue_alt: str = ""
    consequence: str = ""             # silent | missense | nonsense | frameshift | ...
    description: str = ""
    seed: int | None = None
    failed: bool = False
    reason: str = ""

    def hgvs_like(self) -> str:
        """Position-based notation in the style of standard variant nomenclature."""
        p = self.position + 1
        if self.mutation_class == "tandem_duplication":
            return f"c.{p}_{p + len(self.alt_bases) - 1}dup"
        if self.mutation_class == "signature_load":
            n = len(self.changed_positions)
            return f"c.[{n} substitutions]" if n else "c.="
        if self.mutation_class == "inversion":
            return f"c.{p}_{p + len(self.ref_bases) - 1}inv"
        if self.mutation_class == "motif_disruption":
            return f"c.{p}_{p + max(0, len(self.ref_bases) - 1)}delins{self.alt_bases}"
        if self.length_delta == 0 and len(self.ref_bases) == 1:
            return f"c.{p}{self.ref_bases}>{self.alt_bases}"
        if self.length_delta > 0:
            return f"c.{p}_{p+1}ins{self.alt_bases}"
        if self.length_delta < 0:
            return f"c.{p}_{p - self.length_delta - 1}del"
        return f"c.{p}_{p + max(0, len(self.ref_bases) - 1)}delins{self.alt_bases}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["notation"] = self.hgvs_like()
        d["position_1based"] = self.position + 1
        return d


MUTATION_CLASSES: dict[str, str] = {
    "transition": "Purine↔purine or pyrimidine↔pyrimidine substitution",
    "transversion": "Purine↔pyrimidine substitution",
    "silent": "Substitution that leaves the encoded residue unchanged",
    "missense": "Substitution that swaps one residue for another",
    "nonsense": "Substitution that creates a premature stop codon",
    "frameshift_insertion": "Insertion of 1 base; the reading frame shifts",
    "frameshift_deletion": "Deletion of 1 base; the reading frame shifts",
    "inframe_insertion": "Insertion of 3 bases; the frame is preserved",
    "inframe_deletion": "Deletion of 3 bases; the frame is preserved",
    "tandem_duplication": "A local segment repeated immediately after itself",
    "inversion": "A local segment reversed in place",
    "splice_donor_disruption": "A GT donor consensus altered",
    "splice_acceptor_disruption": "An AG acceptor consensus altered",
    "motif_disruption": "A chosen short motif scrambled while the sequence stays valid",
    "signature_load": "Several substitutions sampled from a context-weighted spectrum",
}

# Relative weights of substitution types, loosely shaped like a transition-rich spectrum.
DEFAULT_SIGNATURE = {"transition": 0.65, "transversion": 0.35}


class MutationEngine:
    """Applies typed mutations to a sequence. Deterministic when seeded."""

    def __init__(self, seed: int | None = 2026, alphabet: str = "DNA"):
        self.seed = seed
        self.rng = random.Random(seed)
        self.symbols = NT if alphabet in ("DNA", "RNA") else NT

    def reseed(self, seed: int | None) -> None:
        self.seed = seed
        self.rng = random.Random(seed)

    # ------------------------------------------------------------- helpers
    def _alt(self, base: str) -> str:
        choices = [b for b in self.symbols if b != base]
        return self.rng.choice(choices) if choices else base

    @staticmethod
    def _codon(seq: str, pos: int, frame: int) -> tuple[int, str, int] | None:
        rel = pos - frame
        if rel < 0:
            return None
        start = frame + (rel // 3) * 3
        if start + 3 > len(seq):
            return None
        return start, seq[start:start + 3], pos - start

    def _consequence(self, old: str, new: str, pos: int, frame: int) -> dict:
        a = self._codon(old, pos, frame)
        b = self._codon(new, pos, frame)
        if not a or not b:
            return {"consequence": "untranslated", "codon_ref": "", "codon_alt": "",
                    "residue_ref": "", "residue_alt": "", "codon_offset": None}
        ra, rb = translate(a[1]), translate(b[1])
        if ra == rb:
            cons = "silent"
        elif rb == "*":
            cons = "nonsense"
        elif ra == "*":
            cons = "stop_loss"
        else:
            cons = "missense"
        return {"consequence": cons, "codon_ref": a[1], "codon_alt": b[1],
                "residue_ref": ra, "residue_alt": rb, "codon_offset": a[2]}

    def _substitute(self, seq: str, pos: int, new_base: str) -> str:
        return seq[:pos] + new_base + seq[pos + 1:]

    def _find_consequence_substitution(self, seq: str, want: str, frame: int,
                                       near: int) -> tuple[int, str] | None:
        order = sorted(range(len(seq)), key=lambda p: abs(p - near))
        for p in order:
            if seq[p] not in self.symbols:
                continue
            for nb in self.symbols:
                if nb == seq[p]:
                    continue
                cand = self._substitute(seq, p, nb)
                if self._consequence(seq, cand, p, frame)["consequence"] == want:
                    return p, nb
        return None

    # --------------------------------------------------------------- public
    def apply(self, seq: str, mutation_class: str, position: int = 0,
              frame: int = 0, **opts) -> MutationRecord:
        seq = seq.upper()
        n = len(seq)
        position = max(0, min(position, n - 1))
        rec = MutationRecord(mutation_class=mutation_class, position=position,
                             frame=frame, original=seq, mutated=seq, seed=self.seed)

        def fail(reason: str) -> MutationRecord:
            rec.failed, rec.reason = True, reason
            rec.description = reason
            return rec

        if mutation_class in ("transition", "transversion"):
            ref = seq[position]
            if ref not in self.symbols:
                return fail(f"Position {position+1} holds '{ref}', which is not a standard base.")
            alt = transition_of(ref) if mutation_class == "transition" \
                else self.rng.choice(transversions_of(ref))
            rec.mutated = self._substitute(seq, position, alt)
            rec.changed_positions = [position]
            rec.ref_bases, rec.alt_bases = ref, alt
            rec.__dict__.update(self._consequence(seq, rec.mutated, position, frame))
            rec.description = (f"{ref}>{alt} at position {position+1} "
                               f"({MUTATION_CLASSES[mutation_class].lower()})")

        elif mutation_class in ("silent", "missense", "nonsense"):
            found = self._find_consequence_substitution(seq, mutation_class, frame, position)
            if not found:
                return fail(f"No {mutation_class} substitution exists in reading frame {frame+1}.")
            p, alt = found
            rec.position, rec.changed_positions = p, [p]
            rec.ref_bases, rec.alt_bases = seq[p], alt
            rec.mutated = self._substitute(seq, p, alt)
            rec.__dict__.update(self._consequence(seq, rec.mutated, p, frame))
            rec.description = (f"{seq[p]}>{alt} at position {p+1}; codon "
                               f"{rec.codon_ref}>{rec.codon_alt}, residue "
                               f"{rec.residue_ref}>{rec.residue_alt}")

        elif mutation_class in ("frameshift_insertion", "inframe_insertion"):
            size = 1 if mutation_class.startswith("frameshift") else 3
            ins = "".join(self.rng.choice(self.symbols) for _ in range(size))
            rec.mutated = seq[:position] + ins + seq[position:]
            rec.inserted_positions = list(range(position, position + size))
            rec.length_delta = size
            rec.alt_bases = ins
            rec.consequence = "frameshift" if size % 3 else "inframe_insertion"
            rec.description = (f"Inserted {ins} before position {position+1}; "
                               + ("the frame shifts and every downstream codon changes"
                                  if size % 3 else "three bases keep the frame intact"))

        elif mutation_class in ("frameshift_deletion", "inframe_deletion"):
            size = 1 if mutation_class.startswith("frameshift") else 3
            size = min(size, n - position)
            rec.ref_bases = seq[position:position + size]
            rec.mutated = seq[:position] + seq[position + size:]
            rec.length_delta = -size
            rec.consequence = "frameshift" if size % 3 else "inframe_deletion"
            rec.description = (f"Deleted {rec.ref_bases} at position {position+1}"
                               + ("; the frame shifts downstream" if size % 3
                                  else "; the frame is preserved"))

        elif mutation_class == "tandem_duplication":
            size = int(opts.get("size", 6))
            seg = seq[position:position + size]
            if not seg:
                return fail("Nothing to duplicate at that position.")
            rec.mutated = seq[:position + len(seg)] + seg + seq[position + len(seg):]
            rec.inserted_positions = list(range(position + len(seg),
                                                position + 2 * len(seg)))
            rec.length_delta = len(seg)
            rec.alt_bases = seg
            rec.consequence = "duplication" if len(seg) % 3 else "inframe_duplication"
            rec.description = (f"Tandem duplication of {seg} at positions "
                               f"{position+1}-{position+len(seg)}")

        elif mutation_class == "inversion":
            size = int(opts.get("size", 8))
            seg = seq[position:position + size]
            if len(seg) < 2:
                return fail("Segment too short to invert.")
            rec.mutated = seq[:position] + seg[::-1] + seq[position + len(seg):]
            rec.changed_positions = [position + i for i in range(len(seg))
                                     if seg[i] != seg[::-1][i]]
            rec.ref_bases, rec.alt_bases = seg, seg[::-1]
            rec.consequence = "structural"
            rec.description = f"Local inversion of {seg} to {seg[::-1]} at positions " \
                              f"{position+1}-{position+len(seg)}"

        elif mutation_class in ("splice_donor_disruption", "splice_acceptor_disruption"):
            motif = SPLICE_DONOR if "donor" in mutation_class else SPLICE_ACCEPTOR
            repl = "AA" if motif == "GT" else "CC"
            hits = [m.start() for m in re.finditer(motif, seq)]
            if not hits:
                return fail(f"No {motif} consensus found in this sequence.")
            p = min(hits, key=lambda h: abs(h - position))
            rec.position = p
            rec.mutated = seq[:p] + repl + seq[p + 2:]
            rec.changed_positions = [p, p + 1]
            rec.ref_bases, rec.alt_bases = motif, repl
            rec.consequence = "splice_site"
            rec.description = (f"{motif} {'donor' if motif=='GT' else 'acceptor'} consensus "
                               f"at positions {p+1}-{p+2} replaced by {repl}")

        elif mutation_class == "motif_disruption":
            start = int(opts.get("start", position))
            end = int(opts.get("end", min(n - 1, start + 5)))
            chars = list(seq)
            changed = []
            for p in range(start, min(end + 1, n), int(opts.get("step", 2))):
                chars[p] = self._alt(chars[p])
                changed.append(p)
            rec.mutated = "".join(chars)
            rec.changed_positions = changed
            rec.position = start
            rec.ref_bases = seq[start:end + 1]
            rec.alt_bases = rec.mutated[start:end + 1]
            rec.consequence = "motif_disruption"
            rec.description = f"Motif scrambled across positions {start+1}-{end+1}"

        elif mutation_class == "signature_load":
            rate = float(opts.get("rate", 0.05))          # per base
            signature = opts.get("signature", DEFAULT_SIGNATURE)
            n_mut = max(1, int(round(n * rate)))
            chars, changed, used = list(seq), [], set()
            tries = 0
            while len(changed) < n_mut and tries < n * 10:
                tries += 1
                p = self.rng.randrange(n)
                if p in used or chars[p] not in self.symbols:
                    continue
                used.add(p)
                kind = "transition" if self.rng.random() < signature.get("transition", 0.65) \
                    else "transversion"
                chars[p] = transition_of(chars[p]) if kind == "transition" \
                    else self.rng.choice(transversions_of(chars[p]))
                changed.append(p)
            rec.mutated = "".join(chars)
            rec.changed_positions = sorted(changed)
            rec.consequence = "multi_site"
            rec.description = (f"{len(changed)} substitutions sampled from a "
                               f"transition-weighted signature "
                               f"({rate*100:.0f} per 100 bases)")
        else:
            return fail(f"Unknown mutation class '{mutation_class}'.")

        if not rec.consequence:
            rec.consequence = "unclassified"
        return rec

    # ------------------------------------------------------------ utilities
    def scan_positions(self, seq: str, callback: Callable[[str], float]) -> list[float]:
        """Mean |Δ| from substituting every position with each alternative base."""
        base = callback(seq)
        out = []
        for i, ref in enumerate(seq):
            if ref not in self.symbols:
                out.append(0.0)
                continue
            deltas = [abs(callback(self._substitute(seq, i, b)) - base)
                      for b in self.symbols if b != ref]
            out.append(sum(deltas) / len(deltas))
        return out

    def random_load(self, seq: str, n_mut: int) -> str:
        chars, used = list(seq), set()
        tries = 0
        while len(used) < n_mut and tries < len(seq) * 10:
            tries += 1
            p = self.rng.randrange(len(seq))
            if p in used or chars[p] not in self.symbols:
                continue
            used.add(p)
            chars[p] = self._alt(chars[p])
        return "".join(chars)
