import pytest
from genome_sentinel.mutations import (MUTATION_CLASSES, MutationEngine, translate,
                                       translate_seq, transition_of, transversions_of)

SEQ = "ATGTCAGGCAAGTATCTGGGTAAGCCATTTCAGAAACGCGCGTTAGGCCATTAGCCATGC"


def test_codon_table_landmarks():
    assert translate("ATG") == "M"
    assert translate("TAA") == translate("TAG") == translate("TGA") == "*"
    assert translate("TGG") == "W"
    for c in ("GGT", "GGC", "GGA", "GGG"):
        assert translate(c) == "G"
    assert translate("NNN") == "X"


def test_translate_seq_reads_in_frame():
    assert translate_seq("ATGTCAGGC") == "MSG"
    assert translate_seq("AATGTCAGGC", frame=1) == "MSG"


def test_transition_and_transversion_are_correct_classes():
    assert transition_of("A") == "G" and transition_of("C") == "T"
    assert set(transversions_of("A")) == {"C", "T"}
    assert set(transversions_of("C")) == {"A", "G"}


def test_silent_mutation_preserves_the_protein():
    e = MutationEngine(1)
    rec = e.apply(SEQ, "silent", position=8, frame=0)
    assert not rec.failed
    assert rec.consequence == "silent"
    assert translate_seq(rec.original) == translate_seq(rec.mutated)
    assert len(rec.original) == len(rec.mutated)


def test_missense_changes_exactly_one_residue():
    e = MutationEngine(1)
    rec = e.apply(SEQ, "missense", position=10, frame=0)
    before, after = translate_seq(rec.original), translate_seq(rec.mutated)
    assert rec.consequence == "missense"
    assert sum(a != b for a, b in zip(before, after)) == 1


def test_nonsense_introduces_a_stop():
    e = MutationEngine(1)
    rec = e.apply(SEQ, "nonsense", position=12, frame=0)
    assert rec.consequence == "nonsense"
    assert rec.residue_alt == "*"


def test_frameshift_changes_length_by_one_and_shifts_the_frame():
    e = MutationEngine(1)
    ins = e.apply(SEQ, "frameshift_insertion", position=5)
    assert len(ins.mutated) == len(SEQ) + 1
    assert ins.consequence == "frameshift"
    dele = e.apply(SEQ, "frameshift_deletion", position=5)
    assert len(dele.mutated) == len(SEQ) - 1


def test_inframe_indels_preserve_the_frame():
    e = MutationEngine(1)
    for cls, delta in (("inframe_insertion", 3), ("inframe_deletion", -3)):
        rec = e.apply(SEQ, cls, position=9)
        assert len(rec.mutated) == len(SEQ) + delta
        assert "frameshift" not in rec.consequence


def test_inversion_preserves_composition_but_not_order():
    e = MutationEngine(1)
    rec = e.apply(SEQ, "inversion", position=10, size=8)
    assert sorted(rec.mutated) == sorted(rec.original)
    assert rec.mutated != rec.original


def test_tandem_duplication_lengthens_the_sequence():
    e = MutationEngine(1)
    rec = e.apply(SEQ, "tandem_duplication", position=4, size=6)
    assert len(rec.mutated) == len(SEQ) + 6
    assert "dup" in rec.hgvs_like()


def test_splice_disruption_removes_the_consensus():
    e = MutationEngine(1)
    rec = e.apply(SEQ, "splice_donor_disruption", position=18)
    assert not rec.failed
    p = rec.position
    assert rec.original[p:p + 2] == "GT"
    assert rec.mutated[p:p + 2] == "AA"


def test_signature_load_respects_the_requested_rate():
    e = MutationEngine(1)
    rec = e.apply(SEQ, "signature_load", position=0, rate=0.10)
    assert len(rec.changed_positions) == round(len(SEQ) * 0.10)
    assert len(rec.mutated) == len(SEQ)


def test_same_seed_gives_the_same_mutation():
    a = MutationEngine(42).apply(SEQ, "signature_load", rate=0.1)
    b = MutationEngine(42).apply(SEQ, "signature_load", rate=0.1)
    assert a.mutated == b.mutated


def test_every_declared_class_is_implemented():
    e = MutationEngine(3)
    for cls in MUTATION_CLASSES:
        rec = e.apply(SEQ, cls, position=15, frame=0)
        assert rec.mutation_class == cls
        assert rec.failed is False or rec.reason, f"{cls} failed without a reason"


def test_unknown_class_fails_cleanly():
    rec = MutationEngine(1).apply(SEQ, "teleportation", position=3)
    assert rec.failed and "Unknown" in rec.reason
