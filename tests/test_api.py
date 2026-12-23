import pytest
from genome_sentinel.api import create_app


@pytest.fixture(scope="module")
def client():
    app = create_app(train_on_start=True)
    app.config.update(TESTING=True)
    with app.test_client() as c:
        yield c


def test_health(client):
    r = client.get("/api/health").get_json()
    assert r["ok"] and r["model_ready"]


def test_model_snapshot_does_not_retrain(client):
    """The dashboard's first paint must read the frozen model, not fit a new one."""
    first = client.get("/api/model").get_json()
    assert first["ok"] is True
    assert first["card"]["features"]["n_features"] == 502
    second = client.get("/api/model").get_json()
    assert second["card"]["test_metrics"] == first["card"]["test_metrics"]
    assert second["selected"] == first["selected"]


def test_dataset_profile(client):
    r = client.get("/api/dataset").get_json()
    assert r["ok"] and r["profile"]["n_records"] == 3190
    assert len(r["information_content"]) == 60


def test_sequences_come_from_the_held_out_split(client):
    r = client.get("/api/sequences?n=5").get_json()
    assert r["ok"] and len(r["sequences"]) == 5
    assert all(len(s["sequence"]) == 60 for s in r["sequences"])


def test_predict_returns_a_calibrated_shape(client):
    seq = client.get("/api/sequences?n=1").get_json()["sequences"][0]["sequence"]
    r = client.post("/api/predict", json={"sequence": seq}).get_json()
    assert r["ok"]
    assert abs(sum(r["probabilities"].values()) - 1.0) < 1e-6
    assert r["predicted_class"] in r["probabilities"]


def test_mutate_returns_record_comparison_and_annotation(client):
    seq = client.get("/api/sequences?n=1").get_json()["sequences"][0]["sequence"]
    r = client.post("/api/mutate", json={"sequence": seq,
                                         "mutation_class": "missense",
                                         "position": 20}).get_json()
    assert r["ok"]
    assert r["mutated"] != r["original"]
    assert r["annotation"]["proxy_score"] >= 0
    assert "class_flip" in r


def test_mutate_reports_failure_without_crashing(client):
    r = client.post("/api/mutate", json={"sequence": "ACGT" * 15,
                                         "mutation_class": "not_a_real_class"}).get_json()
    assert r["ok"] is False and "Unknown" in r["error"]


def test_scan_endpoint(client):
    seq = client.get("/api/sequences?n=1").get_json()["sequences"][0]["sequence"]
    r = client.post("/api/scan", json={"sequence": seq}).get_json()
    assert r["ok"] and len(r["profile"]) == 60
    assert "constraint_agreement" in r


def test_counterfactual_endpoint(client):
    seq = client.get("/api/sequences?n=1").get_json()["sequences"][0]["sequence"]
    r = client.post("/api/counterfactual", json={"sequence": seq, "max_edits": 2}).get_json()
    assert r["ok"] and len(r["steps"]) <= 2


def test_report_endpoint_writes_a_record(client):
    r = client.post("/api/report", json={}).get_json()
    assert r["ok"] and r["experiment_id"].startswith("GS-")
    assert "# Genome Sentinel experiment" in r["markdown"]


def test_upload_rejects_a_single_class_dataset(client):
    text = "sequence,label\n" + "\n".join("ACGTACGTACGTACGTACGT,ONLY" for _ in range(30))
    r = client.post("/api/dataset/upload", json={"text": text}).get_json()
    assert r["ok"] is False


def test_label_endpoint_uses_frozen_model(client):
    """Unlabelled DNA is labelled without retraining, and long input is windowed."""
    before = client.get("/api/model").get_json()
    seq = "AAAAATGATTGTATTTCCTTTCCTCTCCAGACTCTGAGGATTCCTGTTCCTGTACATAAA"
    one = client.post("/api/label", json={"text": ">a\n" + seq}).get_json()
    assert one["ok"] is True
    assert one["n_sequences"] == 1 and one["results"][0]["windows"] == 1
    assert one["results"][0]["label"] in {"EI", "IE", "N"}

    long_seq = "ACGT" * 20 + seq + "T" * 80
    many = client.post("/api/label", json={"text": ">long\n" + long_seq}).get_json()
    assert many["results"][0]["windows"] > 1
    assert many["results"][0]["window_start"] == 81   # the junction window is found

    short = client.post("/api/label", json={"text": "ACGT"}).get_json()
    assert short["ok"] is False and "60" in short["error"]

    after = client.get("/api/model").get_json()
    assert after["card"]["test_metrics"] == before["card"]["test_metrics"]


def test_label_output_can_be_ingested_as_a_dataset(client):
    """The labelled windows read back as a labelled dataset, no hand-editing."""
    import csv as _csv
    with open("data/splice_junction.csv") as fh:
        rows = [r for r in _csv.DictReader(fh)
                if set(r["sequence"].upper()) <= set("ACGT")]
    by = {}
    for r in rows:
        by.setdefault(r["label"], []).append(r)
    picked = [by[k][i] for k in by for i in range(10)]
    text = "\n".join(">seq_%d\n%s" % (i, r["sequence"].upper())
                     for i, r in enumerate(picked))

    labelled = client.post("/api/label", json={"text": text}).get_json()
    assert labelled["ok"] is True
    handoff = "\n".join(
        ">%s |%s\n%s" % (r["name"], r["label"], r["window_sequence"])
        for r in labelled["results"])
    # every window is exactly the width the model reads
    assert all(len(r["window_sequence"]) == labelled["width"]
               for r in labelled["results"])

    back = client.post("/api/dataset/upload",
                       json={"text": handoff, "name": "labelled by the model"}).get_json()
    assert back["ok"] is True
    assert back["profile"]["n_records"] == len(picked)
    assert set(back["profile"]["classes"]) <= {"EI", "IE", "N"}


def test_reset_restores_the_frozen_model_without_refitting(client):
    """Going back to the benchmark returns the identical model, from the cache."""
    # start from a known state: whatever ran before may have left another model
    before = client.post("/api/dataset/reset").get_json()["card"]
    seq = [">s%d |%s\n%s" % (i, lab, base * 60)
           for i, (lab, base) in enumerate(
               [("EI", "A"), ("IE", "C"), ("N", "G")] * 10)]
    client.post("/api/dataset/upload",
                json={"text": "\n".join(seq), "name": "throwaway"})

    back = client.post("/api/dataset/reset").get_json()
    assert back["ok"] is True
    assert back["profile"]["n_records"] == 3190          # the benchmark is back
    assert back["card"]["test_metrics"] == before["test_metrics"]
    assert back["card"]["model"] == before["model"]


def test_retrain_with_unchanged_settings_uses_the_cache(client):
    """The same settings on the benchmark return the frozen model, not a refit."""
    before = client.post("/api/dataset/reset").get_json()["card"]
    same = client.post("/api/train",
                       json={"k": 4, "positional": True, "fast": True}).get_json()
    assert same["ok"] is True
    assert same["card"]["test_metrics"] == before["test_metrics"]
    assert same["card"]["features"]["n_features"] == 502


def test_retrain_with_changed_settings_really_trains(client):
    """A different k must rebuild the feature space, never serve the cache."""
    before = client.post("/api/dataset/reset").get_json()["card"]
    k3 = client.post("/api/train",
                     json={"k": 3, "positional": True, "fast": True}).get_json()
    assert k3["card"]["features"]["n_features"] == 310      # 64 + 240 + 6
    assert k3["card"]["test_metrics"] != before["test_metrics"]
    client.post("/api/dataset/reset")


def test_cache_is_not_used_for_someone_elses_dataset(client):
    """A custom dataset must never be answered with the benchmark model."""
    bench = client.post("/api/dataset/reset").get_json()["card"]
    rows = [">s%d |%s\n%s" % (i, lab, base * 60)
            for i, (lab, base) in enumerate([("EI", "A"), ("IE", "C"), ("N", "G")] * 10)]
    client.post("/api/dataset/upload", json={"text": "\n".join(rows), "name": "mine"})
    mine = client.post("/api/train",
                       json={"k": 4, "positional": True, "fast": True}).get_json()
    assert mine["card"]["test_metrics"] != bench["test_metrics"]
    client.post("/api/dataset/reset")
