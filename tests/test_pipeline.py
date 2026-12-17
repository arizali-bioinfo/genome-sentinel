import numpy as np
import pytest

from genome_sentinel.annotation import annotate, positional_information_content
from genome_sentinel.explain import Explainer
from genome_sentinel.features import KmerFeaturizer
from genome_sentinel.ingestion import load_dataset, profile_dataset
from genome_sentinel.models import ModelRegistry
from genome_sentinel.mutations import MutationEngine
from genome_sentinel.report import build_report, render_markdown
from genome_sentinel.robustness import RobustnessEngine

FASTA = "\n".join(
    f">s{i} |{'DONOR' if i % 2 == 0 else 'OTHER'}\n"
    + ("ACGT" * 5 + ("GGTAAG" if i % 2 == 0 else "TTACCA") + "ACGT" * 5)
    for i in range(60))

CSV = "sequence,label\n" + "\n".join(
    ("ACGTACGTAC" * 4 + ("GGTAAG" if i % 2 else "TTACCA")) + "," + ("A" if i % 2 else "B")
    for i in range(60))


@pytest.fixture(scope="module")
def dataset():
    return load_dataset("data/splice_junction.csv")


@pytest.fixture(scope="module")
def trained(dataset):
    reg = ModelRegistry(dataset, k=3, use_positional=True, fast=True)
    reg.train_all()
    return reg, reg.best()


# --------------------------------------------------------------- ingestion
def test_fasta_is_parsed_with_labels():
    ds = load_dataset("inline.fasta", text=FASTA)
    assert len(ds) == 60
    assert set(ds.labels) == {"DONOR", "OTHER"}


def test_csv_columns_are_inferred_without_being_declared():
    ds = load_dataset("inline.csv", text=CSV)
    assert len(ds) == 60
    assert set(ds.labels) == {"A", "B"}
    assert all(set(s) <= set("ACGT") for s in ds.sequences)


def test_real_dataset_profile_reports_quality_not_silently_fixes_it(dataset):
    p = dataset.profile
    assert p.n_records == 3190
    assert p.alphabet == "DNA"
    assert set(p.classes) == {"EI", "IE", "N"}
    assert p.length_min == p.length_max == 60
    assert p.n_ambiguous_records > 0           # the real file contains N/D/R/S
    assert any("ambiguous" in f for f in p.flags)
    assert p.n_duplicates > 0
    assert any("duplicate" in f for f in p.flags)


def test_too_few_records_is_refused():
    with pytest.raises(ValueError):
        load_dataset("tiny", text="sequence,label\nACGTACGTAC,A\nACGTACGTAG,B\n")


def test_alphabet_detection_distinguishes_rna_and_protein():
    rna = profile_dataset(["ACGUACGUACGU"] * 25, ["x"] * 25)
    assert rna.alphabet == "RNA"
    prot = profile_dataset(["MKWVTFISLLFLFSSAYS"] * 25, ["x"] * 25)
    assert prot.alphabet == "PROTEIN"


# ---------------------------------------------------------------- features
def test_feature_space_is_fixed_after_fitting():
    fz = KmerFeaturizer(k=3, seq_len=60).fit(["ACGT" * 15])
    assert fz.n_kmer_features == 64
    a = fz.transform_one("ACGT" * 15)
    b = fz.transform_one("TTTT" * 15)
    assert a.shape == b.shape == (fz.n_features,)


def test_kmers_spanning_ambiguous_symbols_are_skipped():
    fz = KmerFeaturizer(k=3, seq_len=12).fit(["ACGTACGTACGT"])
    v = fz.transform_one("ACGNACGTACGT")
    assert v.sum() > 0 and np.isfinite(v).all()


def test_one_substitution_moves_k_overlapping_kmers():
    fz = KmerFeaturizer(k=4, seq_len=20, use_composition=False).fit(["ACGT" * 5])
    s = "ACGTACGTACGTACGTACGT"
    m = s[:9] + ("A" if s[9] != "A" else "C") + s[10:]
    changed = np.flatnonzero(fz.transform_one(s) != fz.transform_one(m))
    assert 1 <= len(changed) <= 2 * fz.k


def test_drift_is_zero_for_an_identical_sequence():
    fz = KmerFeaturizer(k=3, seq_len=20).fit(["ACGT" * 5])
    assert fz.drift("ACGT" * 5, "ACGT" * 5) == pytest.approx(0.0)


# ------------------------------------------------------------------ models
def test_models_train_and_beat_the_majority_class(trained):
    reg, best = trained
    majority = max(reg.dataset.profile.class_counts.values()) / len(reg.dataset)
    assert best.test_metrics.accuracy > majority
    assert best.test_metrics.f1_macro > 0.7
    assert len(reg.comparison_table()) >= 3


def test_train_and_test_indices_do_not_overlap(trained):
    reg, _ = trained
    assert not set(reg.tr_idx) & set(reg.te_idx)


def test_model_card_carries_what_is_needed_to_reproduce(trained):
    _, best = trained
    card = best.card()
    for key in ("model", "classes", "features", "cross_validation",
                "test_metrics", "split", "random_state"):
        assert key in card
    assert card["split"]["random_state"] == 2026


def test_model_round_trips_through_disk(trained, tmp_path):
    _, best = trained
    best.save(tmp_path)
    blob = best.load(tmp_path / "model.joblib")
    seq = "ACGT" * 15
    assert blob["classes"] == best.classes
    v = blob["featurizer"].transform_one(seq).reshape(1, -1)
    assert blob["estimator"].predict_proba(v).shape[1] == len(best.classes)


# -------------------------------------------------------------- robustness
def test_identical_sequences_produce_no_drift_and_no_flip(trained):
    _, best = trained
    rob = RobustnessEngine(best)
    seq = best.featurizer and "ACGT" * 15
    r = rob.compare(seq, seq)
    assert r.class_flip is False
    assert r.confidence_delta == pytest.approx(0.0, abs=1e-9)
    assert r.feature_drift == pytest.approx(0.0, abs=1e-9)


def test_positional_scan_covers_every_position(trained, dataset):
    _, best = trained
    rob = RobustnessEngine(best)
    seq = dataset.sequences[0]
    res = rob.positional_scan(seq)
    assert len(res["profile"]) == len(seq)
    assert all(v >= 0 for v in res["profile"])
    assert res["n_evaluations"] == len(seq) * 3


def test_tolerance_score_is_a_proportion(trained, dataset):
    _, best = trained
    res = RobustnessEngine(best).mutation_tolerance(dataset.sequences[0], n_trials=12)
    assert 0.0 <= res["tolerance_score"] <= 1.0
    assert 0.0 <= res["class_flip_rate"] <= 1.0


def test_dose_response_degrades_and_reports_a_threshold(trained, dataset):
    _, best = trained
    rob = RobustnessEngine(best)
    seqs = [dataset.sequences[i] for i in range(40)]
    labs = [dataset.labels[i] for i in range(40)]
    res = rob.dose_response(seqs, labs, loads=(0, 10, 30, 60), replicates=1, floor=0.6)
    accs = [p["accuracy"] for p in res["points"]]
    assert accs[0] >= accs[-1]
    assert res["unit"] == "mutations per 100 bases"


def test_constraint_agreement_returns_a_correlation(trained, dataset):
    _, best = trained
    rob = RobustnessEngine(best)
    ic = positional_information_content(dataset.sequences)
    prof = rob.positional_scan(dataset.sequences[0])["profile"]
    agree = rob.constraint_agreement(prof, ic)
    assert agree["n"] == 60
    assert agree["r"] is None or -1.0 <= agree["r"] <= 1.0


# ------------------------------------------------------- annotation/explain
def test_annotation_scores_truncating_above_silent(trained, dataset):
    e = MutationEngine(5)
    seq = dataset.sequences[0]
    ic = positional_information_content(dataset.sequences)
    silent = e.apply(seq, "silent", position=20)
    frame = e.apply(seq, "frameshift_insertion", position=20)
    a_s = annotate(silent, information_content=ic)
    a_f = annotate(frame, information_content=ic)
    assert a_f.proxy_score > a_s.proxy_score
    assert "not a clinical" in a_s.caveat


def test_annotation_exposes_every_score_term(trained, dataset):
    rec = MutationEngine(5).apply(dataset.sequences[0], "nonsense", position=15)
    ann = annotate(rec)
    assert ann.score_terms and abs(
        sum(t.weight for t in ann.score_terms) - ann.proxy_score) < 0.5
    assert all(t.rationale for t in ann.score_terms)


def test_information_content_is_bounded_by_two_bits():
    ic = positional_information_content(["ACGT" * 5, "ACGA" * 5, "ACGC" * 5])
    assert all(0.0 <= v <= 2.0 + 1e-9 for v in ic)


def test_attribution_has_one_value_per_position(trained, dataset):
    _, best = trained
    ex = Explainer(best)
    seq = dataset.sequences[0]
    at = ex.positional_attribution(seq)
    assert len(at) == len(seq)


def test_feature_importance_is_ranked(trained):
    _, best = trained
    imp = Explainer(best).feature_importance(top=10)
    assert len(imp) == 10
    assert imp == sorted(imp, key=lambda d: -d["importance"])


def test_counterfactual_reports_its_steps(trained, dataset):
    _, best = trained
    cf = Explainer(best).counterfactual(dataset.sequences[0], max_edits=3)
    assert "flipped" in cf and isinstance(cf["steps"], list)
    assert len(cf["steps"]) <= 3


# ------------------------------------------------------------------ report
def test_report_contains_the_boundary_statement(trained, dataset):
    _, best = trained
    rep = build_report(dataset_profile=dataset.profile.to_dict(),
                       model_card=best.card())
    assert rep["experiment_id"].startswith("GS-")
    assert "not for clinical use" in rep["boundary"].lower()
    md = render_markdown(rep)
    assert "Genome Sentinel experiment" in md and "## Model" in md
