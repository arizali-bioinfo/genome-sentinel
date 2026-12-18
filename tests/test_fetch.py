"""Offline tests for the NCBI retrieval layer.

Nothing here touches the network: the parsing, validation and windowing logic
is tested directly, so the suite still runs without an internet connection.
"""
import pytest

from genome_sentinel import fetch as F


def test_accession_pattern_accepts_refseq_and_rejects_gene_names():
    assert F._looks_like_accession("NM_000518")
    assert F._looks_like_accession("NM_000518.5")
    assert F._looks_like_accession("U12345")
    assert not F._looks_like_accession("BRCA1")
    assert not F._looks_like_accession("human beta globin")


def test_fasta_parsing_joins_lines_and_transcribes_rna():
    header, seq = F._parse_fasta(">NM_000518.5 Homo sapiens HBB\nACGU\nacgt\n")
    assert header.startswith("NM_000518.5")
    assert seq == "ACGTACGT"          # upper-cased, U mapped to T


def test_fasta_parsing_rejects_non_fasta():
    with pytest.raises(F.FetchError):
        F._parse_fasta("not a fasta file")
    with pytest.raises(F.FetchError):
        F._parse_fasta(">header with no sequence\n")


def test_empty_query_is_refused_without_calling_ncbi():
    with pytest.raises(F.FetchError):
        F.fetch("   ")


def test_windows_cover_the_record_at_the_trained_length():
    seq = "ACGT" * 45                  # 180 bases
    w = F.windows(seq, 60)
    assert len(w) == 3
    assert [x["start"] for x in w] == [1, 61, 121]
    assert all(len(x["sequence"]) == 60 for x in w)
    assert "".join(x["sequence"] for x in w) == seq


def test_windows_can_overlap():
    w = F.windows("A" * 100, 60, step=20)
    assert [x["start"] for x in w] == [1, 21, 41]


def test_windows_refuses_a_record_shorter_than_the_model_expects():
    with pytest.raises(F.FetchError):
        F.windows("ACGT", 60)


def test_presets_are_well_formed():
    assert F.PRESETS
    for p in F.PRESETS:
        assert F._looks_like_accession(p["accession"])
        assert p["label"] and p["why"]
