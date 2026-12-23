"""Flask application: the Genome Sentinel dashboard and its JSON API."""
from __future__ import annotations

import hashlib
import os
import threading
import traceback
from pathlib import Path
from typing import Any

import joblib
from flask import Blueprint, Flask, jsonify, render_template, request

from . import __version__
from .annotation import CASE_STUDIES, annotate, positional_information_content
from .explain import Explainer
from .fetch import FetchError, PRESETS, fetch as ncbi_fetch, windows as seq_windows
from .ingestion import Dataset, load_dataset
from .models import ModelRegistry
from .mutations import MUTATION_CLASSES, MutationEngine, translate_seq
from .report import build_report, render_markdown, save_report
from .robustness import RobustnessEngine

api = Blueprint("api", __name__, url_prefix="/api")
_LOCK = threading.Lock()

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "splice_junction.csv"
WARM_CACHE = ROOT / "models" / "warm" / "state.joblib"


class AppState:
    """Everything the dashboard needs, held in one place."""

    def __init__(self) -> None:
        self.dataset: Dataset | None = None
        self.registry: ModelRegistry | None = None
        self.model = None
        self.explainer: Explainer | None = None
        self.robust: RobustnessEngine | None = None
        self.engine = MutationEngine(2026)
        self.info_content: list[float] = []
        self.config = {"k": 4, "positional": True, "fast": True}
        self.mutation_log: list[dict] = []

    # ------------------------------------------------------------ lifecycle
    def load(self, path: str | Path | None = None, text: str | None = None,
             name: str = "") -> dict:
        ds = load_dataset(name or str(path or DEFAULT_DATA), text=text)
        if ds.profile.n_classes < 2:
            raise ValueError("At least two classes are needed for supervised training.")
        self.dataset = ds
        self.info_content = positional_information_content(ds.sequences)
        self.mutation_log.clear()
        return ds.profile.to_dict()

    def train(self, k: int | None = None, positional: bool | None = None,
              fast: bool | None = None) -> dict:
        if self.dataset is None:
            self.load()
        if k is not None:
            self.config["k"] = int(k)
        if positional is not None:
            self.config["positional"] = bool(positional)
        if fast is not None:
            self.config["fast"] = bool(fast)
        reg = ModelRegistry(self.dataset, k=self.config["k"],
                            use_positional=self.config["positional"],
                            fast=self.config["fast"])
        reg.train_all()
        self.registry = reg
        self.model = reg.best()
        self.explainer = Explainer(self.model)
        self.robust = RobustnessEngine(self.model)
        return {"comparison": reg.comparison_table(),
                "selected": self.model.name,
                "card": self.model.card(),
                "config": self.config}

    def background_class(self) -> str | None:
        """The majority class of the loaded dataset, treated as "nothing here".

        Used when labelling a long sequence: a window that calls a junction is
        more interesting than one that calls background, so it wins the record.
        """
        if self.dataset is None:
            return None
        counts = self.dataset.profile.class_counts
        return max(counts, key=counts.get) if counts else None

    def snapshot(self) -> dict | None:
        """The same payload train() returns, read off the model already fitted.

        The dashboard calls this on first paint so that opening the page does
        not start a training run on the server.
        """
        if self.registry is None or self.model is None:
            return None
        return {"comparison": self.registry.comparison_table(),
                "selected": self.model.name,
                "card": self.model.card(),
                "config": self.config}

    # --------------------------------------------------------- warm start
    def save_warm(self, path: Path = WARM_CACHE) -> Path:
        """Freeze the fitted registry to disk so a server can skip training."""
        if self.registry is None:
            raise RuntimeError("nothing to save: train first")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"version": 1,
                     "registry": self.registry,
                     "info_content": self.info_content,
                     "config": dict(self.config)},
                    path, compress=3)
        return path

    def peek_warm_config(self, path: Path = WARM_CACHE) -> dict | None:
        """The settings the warm cache was built with, or None if unreadable."""
        if not path.exists():
            return None
        try:
            return dict(joblib.load(path).get("config") or {})
        except Exception:
            return None

    def load_warm(self, path: Path = WARM_CACHE) -> bool:
        """Restore a frozen registry. Returns False if there is nothing usable.

        A cache written by a different library version cannot be unpickled, so
        any failure here is swallowed and the caller falls back to training.
        """
        if not path.exists():
            return False
        try:
            blob = joblib.load(path)
            reg = blob["registry"]
            self.dataset = reg.dataset
            self.registry = reg
            self.model = reg.best()
            self.explainer = Explainer(self.model)
            self.robust = RobustnessEngine(self.model)
            self.info_content = blob.get("info_content", [])
            self.config.update(blob.get("config", {}))
            self.mutation_log.clear()
            return True
        except Exception:
            traceback.print_exc()
            return False

    def ensure(self) -> None:
        if self.model is None:
            self.train()

    def test_sequences(self, n: int = 60) -> list[dict]:
        self.ensure()
        out = []
        for i in list(self.registry.te_idx)[:n]:
            out.append({"index": int(i), "id": self.dataset.ids[i],
                        "label": self.dataset.labels[i],
                        "sequence": self.dataset.sequences[i]})
        return out


STATE = AppState()


def _fail(e: Exception):
    return jsonify({"ok": False, "error": str(e),
                    "trace": traceback.format_exc(limit=3)}), 400


# ----------------------------------------------------------------- endpoints
@api.get("/health")
def health():
    return jsonify({"ok": True, "version": __version__,
                    "model_ready": STATE.model is not None})


@api.get("/mutation-classes")
def mutation_classes():
    return jsonify({"ok": True, "classes": MUTATION_CLASSES,
                    "case_studies": CASE_STUDIES})


@api.get("/dataset")
def dataset():
    try:
        if STATE.dataset is None:
            STATE.load()
        return jsonify({"ok": True, "profile": STATE.dataset.profile.to_dict(),
                        "information_content": STATE.info_content})
    except Exception as e:
        return _fail(e)


@api.post("/dataset/upload")
def upload():
    try:
        body = request.get_json(force=True) or {}
        text = (body.get("text") or "").strip()
        if not text:
            raise ValueError("No data supplied.")
        with _LOCK:
            profile = STATE.load(text=text, name=body.get("name", "pasted input"))
            result = STATE.train()
        return jsonify({"ok": True, "profile": profile, **result,
                        "information_content": STATE.info_content})
    except Exception as e:
        return _fail(e)


def _parse_unlabelled(text: str) -> list[tuple[str, str]]:
    """Read FASTA, or one bare sequence per line, into (name, sequence) pairs.

    No labels are expected here: this is the input a user has when they want the
    frozen model to do the labelling.
    """
    records: list[tuple[str, str]] = []
    name, buf = "", []
    for raw in text.replace("\r", "").split("\n"):
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if buf:
                records.append((name or "sequence %d" % (len(records) + 1), "".join(buf)))
                buf = []
            name = line[1:].strip() or ""
        elif set(line.upper()) <= set("ACGTUNRYKMSWBDHV"):
            buf.append(line.upper())
        else:
            raise ValueError("Line is not a sequence or a FASTA header: %r" % line[:40])
    if buf:
        records.append((name or "sequence %d" % (len(records) + 1), "".join(buf)))
    if not records:
        raise ValueError("No sequences found.")
    return records


MAX_WINDOWS = 20000


@api.post("/label")
def label():
    """Label unlabelled DNA with the frozen model. Nothing is retrained here.

    A sequence of exactly the trained length is scored once. A longer one is cut
    into windows of that length and every window is scored, so the answer says
    where in the sequence the model thinks a junction sits.
    """
    try:
        if STATE.model is None:
            STATE.train()
        body = request.get_json(force=True) or {}
        text = (body.get("text") or "").strip()
        if not text:
            raise ValueError("No sequences supplied.")
        stride = max(1, int(body.get("stride", 1)))
        records = _parse_unlabelled(text)

        m = STATE.model
        width = int(m.featurizer.seq_len or len(records[0][1]))
        windows, owner = [], []
        for i, (_, seq) in enumerate(records):
            if len(seq) < width:
                raise ValueError(
                    "Sequence %d is %d bases; the frozen model reads %d."
                    % (i + 1, len(seq), width))
            starts = range(0, len(seq) - width + 1, stride)
            for st in starts:
                windows.append(seq[st:st + width])
                owner.append((i, st))
            if len(windows) > MAX_WINDOWS:
                raise ValueError(
                    "That is more than %d windows. Raise the stride or send less."
                    % MAX_WINDOWS)

        probs = m.predict_proba_many(windows)
        best_for: dict[int, tuple[int, int, float]] = {}
        for row, (i, st) in enumerate(owner):
            j = int(probs[row].argmax())
            p = float(probs[row][j])
            cur = best_for.get(i)
            # the most confident non-background call wins; if every window is
            # background, the most confident background window stands.
            interesting = m.classes[j] != STATE.background_class()
            score = p + (1.0 if interesting else 0.0)
            if cur is None or score > cur[2]:
                best_for[i] = (st, j, score)

        out = []
        for i, (name, seq) in enumerate(records):
            st, j, score = best_for[i]
            row = probs[[r for r, o in enumerate(owner) if o == (i, st)][0]]
            out.append({
                "name": name,
                "length": len(seq),
                "windows": sum(1 for o in owner if o[0] == i),
                "label": m.classes[j],
                "confidence": round(float(row[j]), 4),
                "window_sequence": seq[st:st + width],
                "window_start": st + 1,
                "window_end": st + width,
                "probabilities": {c: round(float(v), 4)
                                  for c, v in zip(m.classes, row)},
            })

        counts: dict[str, int] = {}
        for r in out:
            counts[r["label"]] = counts.get(r["label"], 0) + 1
        return jsonify({"ok": True, "model": m.name, "width": width,
                        "n_sequences": len(out), "n_windows": len(windows),
                        "stride": stride, "counts": counts, "results": out})
    except Exception as e:
        return _fail(e)


@api.post("/dataset/reset")
def reset():
    """Go back to the benchmark model.

    The warm cache holds the registry that was fitted on the benchmark, so
    restoring it returns the identical frozen model without refitting. Only a
    missing or unreadable cache falls back to a full training run.
    """
    try:
        with _LOCK:
            if STATE.load_warm():
                result = STATE.snapshot()
                if result is not None:
                    return jsonify({"ok": True,
                                    "profile": STATE.dataset.profile.to_dict(),
                                    **result,
                                    "information_content": STATE.info_content})
            profile = STATE.load(DEFAULT_DATA)
            result = STATE.train()
        return jsonify({"ok": True, "profile": profile, **result,
                        "information_content": STATE.info_content})
    except Exception as e:
        return _fail(e)


@api.get("/model")
def model_snapshot():
    """Return the frozen model without retraining. 204 if none is fitted yet."""
    try:
        snap = STATE.snapshot()
        if snap is None:
            return jsonify({"ok": False, "error": "no model fitted"}), 404
        return jsonify({"ok": True, **snap})
    except Exception as e:
        return _fail(e)


def _is_benchmark_loaded() -> bool:
    """True when the dataset in memory is the built-in benchmark, unchanged.

    The warm cache holds a registry fitted on the benchmark, so it may only
    stand in for a training run when that is what is actually loaded.
    """
    if STATE.dataset is None or not STATE.dataset.profile.source:
        return False
    prof = STATE.dataset.profile
    same_file = Path(prof.source).name == Path(DEFAULT_DATA).name
    return same_file and prof.n_records == 3190


@api.post("/train")
def train():
    """Fit the candidates and pick one.

    A request for the settings the warm cache already holds, on the benchmark
    dataset, is served from that cache: refitting would spend seconds to arrive
    at the same frozen model. Any other settings train for real.
    """
    try:
        body = request.get_json(silent=True) or {}
        with _LOCK:
            wanted = {"k": body.get("k"), "positional": body.get("positional"),
                      "fast": body.get("fast")}
            if _is_benchmark_loaded():
                cached = STATE.peek_warm_config()
                if cached is not None and all(
                        v is None or cached.get(key) == v
                        for key, v in wanted.items()) and STATE.load_warm():
                    snap = STATE.snapshot()
                    if snap is not None:
                        return jsonify({"ok": True, **snap})
            result = STATE.train(k=body.get("k"), positional=body.get("positional"),
                                 fast=body.get("fast"))
        return jsonify({"ok": True, **result})
    except Exception as e:
        return _fail(e)


@api.get("/sequences")
def sequences():
    try:
        return jsonify({"ok": True, "sequences": STATE.test_sequences(
            int(request.args.get("n", 60)))})
    except Exception as e:
        return _fail(e)


@api.get("/fetch/presets")
def fetch_presets():
    return jsonify({"ok": True, "presets": PRESETS})


@api.post("/fetch")
def fetch_record():
    """Retrieve a real record from NCBI and cut it into model-length windows."""
    try:
        STATE.ensure()
        b = request.get_json(force=True) or {}
        rec = ncbi_fetch(b.get("query", ""))
        size = int(STATE.dataset.profile.length_median or
                   len(STATE.dataset.sequences[0]))
        step = int(b.get("step") or size)
        wins = seq_windows(rec.sequence, size, step)
        return jsonify({"ok": True, "record": rec.to_dict(),
                        "window_size": size, "step": step,
                        "n_windows": len(wins), "windows": wins[:400]})
    except FetchError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except Exception as e:
        return _fail(e)


@api.post("/predict")
def predict():
    try:
        STATE.ensure()
        seq = (request.get_json(force=True) or {}).get("sequence", "").upper()
        if not seq:
            raise ValueError("No sequence supplied.")
        cls, conf, probs = STATE.model.predict_seq(seq)
        frame = int((request.get_json(force=True) or {}).get("frame", 0))
        return jsonify({"ok": True, "predicted_class": cls, "confidence": conf,
                        "probabilities": dict(zip(STATE.model.classes,
                                                  [float(p) for p in probs])),
                        "protein": translate_seq(seq, frame),
                        "length": len(seq)})
    except Exception as e:
        return _fail(e)


@api.post("/mutate")
def mutate():
    try:
        STATE.ensure()
        b = request.get_json(force=True) or {}
        seq = b.get("sequence", "").upper()
        cls = b.get("mutation_class", "transition")
        pos = int(b.get("position", 0))
        frame = int(b.get("frame", 0))
        opts = b.get("options") or {}
        seed = b.get("seed")
        if seed is not None:
            STATE.engine.reseed(int(seed))
        rec = STATE.engine.apply(seq, cls, position=pos, frame=frame, **opts)
        if rec.failed:
            return jsonify({"ok": False, "error": rec.reason})
        cmp_ = STATE.robust.compare(rec.original, rec.mutated)
        ann = annotate(rec, information_content=STATE.info_content,
                       model_delta=cmp_.confidence_delta)
        entry = {**rec.to_dict(), **cmp_.to_dict(), "annotation": ann.to_dict()}
        STATE.mutation_log.append({
            "mutation_class": rec.mutation_class, "notation": rec.hgvs_like(),
            "consequence": rec.consequence,
            "confidence_delta": cmp_.confidence_delta, "class_flip": cmp_.class_flip})
        return jsonify({"ok": True, **entry,
                        "protein_before": translate_seq(rec.original, frame),
                        "protein_after": translate_seq(rec.mutated, frame)})
    except Exception as e:
        return _fail(e)


@api.post("/scan")
def scan():
    try:
        STATE.ensure()
        seq = (request.get_json(force=True) or {}).get("sequence", "").upper()
        res = STATE.robust.positional_scan(seq)
        res["constraint_agreement"] = STATE.robust.constraint_agreement(
            res["profile"], STATE.info_content)
        res["information_content"] = STATE.info_content[:len(seq)]
        return jsonify({"ok": True, **res})
    except Exception as e:
        return _fail(e)


@api.post("/tolerance")
def tolerance():
    try:
        STATE.ensure()
        b = request.get_json(force=True) or {}
        res = STATE.robust.mutation_tolerance(
            b.get("sequence", "").upper(),
            n_trials=int(b.get("trials", 80)),
            rate=float(b.get("rate", 0.02)))
        return jsonify({"ok": True, **res})
    except Exception as e:
        return _fail(e)


@api.post("/dose")
def dose():
    try:
        STATE.ensure()
        b = request.get_json(silent=True) or {}
        n = int(b.get("n_sequences", 80))
        seqs = [STATE.dataset.sequences[i] for i in STATE.registry.te_idx[:n]]
        labs = [STATE.dataset.labels[i] for i in STATE.registry.te_idx[:n]]
        res = STATE.robust.dose_response(seqs, labs, replicates=int(b.get("replicates", 3)),
                                         floor=float(b.get("floor", 0.70)))
        return jsonify({"ok": True, **res})
    except Exception as e:
        return _fail(e)


@api.post("/class-comparison")
def class_comparison():
    try:
        STATE.ensure()
        n = int((request.get_json(silent=True) or {}).get("n_sequences", 35))
        seqs = [STATE.dataset.sequences[i] for i in STATE.registry.te_idx[:n]]
        return jsonify({"ok": True, "rows": STATE.robust.class_comparison(seqs)})
    except Exception as e:
        return _fail(e)


@api.post("/explain")
def explain():
    try:
        STATE.ensure()
        seq = (request.get_json(silent=True) or {}).get("sequence")
        payload: dict[str, Any] = {
            "importance": STATE.explainer.feature_importance(top=18),
            "signed": STATE.explainer.signed_weights(top=10),
        }
        if seq:
            payload["attribution"] = STATE.explainer.positional_attribution(seq.upper())
        return jsonify({"ok": True, **payload})
    except Exception as e:
        return _fail(e)


@api.post("/counterfactual")
def counterfactual():
    try:
        STATE.ensure()
        b = request.get_json(force=True) or {}
        return jsonify({"ok": True, **STATE.explainer.counterfactual(
            b.get("sequence", "").upper(), max_edits=int(b.get("max_edits", 6)))})
    except Exception as e:
        return _fail(e)


@api.post("/report")
def report():
    try:
        STATE.ensure()
        b = request.get_json(silent=True) or {}
        rep = build_report(
            dataset_profile=STATE.dataset.profile.to_dict(),
            model_card=STATE.model.card(),
            mutations=STATE.mutation_log,
            robustness=b.get("robustness") or {},
            explanation={"top_features": STATE.explainer.feature_importance(top=10)},
            notes=b.get("notes", "Exported from the Genome Sentinel dashboard."))
        path = save_report(rep, ROOT / "reports")
        return jsonify({"ok": True, "experiment_id": rep["experiment_id"],
                        "path": str(path), "markdown": render_markdown(rep),
                        "report": rep})
    except Exception as e:
        return _fail(e)


def asset_fingerprint(*names: str) -> str:
    """A short hash of the front-end files.

    It goes on the stylesheet and script tags as a query string, so a browser
    that cached an older build is forced to fetch the new one instead of
    running stale JavaScript against a newer API.
    """
    h = hashlib.sha1()
    for name in names:
        f = ROOT / "static" / name
        try:
            h.update(f.read_bytes())
        except OSError:
            h.update(name.encode())
    return h.hexdigest()[:10]


def create_app(data_path: str | Path | None = None, train_on_start: bool = True) -> Flask:
    app = Flask(__name__,
                template_folder=str(ROOT / "templates"),
                static_folder=str(ROOT / "static"))
    app.config["JSON_SORT_KEYS"] = False
    app.register_blueprint(api)
    assets = asset_fingerprint("js/app.js", "css/app.css")

    @app.get("/")
    def index():
        return render_template("index.html", version=__version__, assets=assets)

    if train_on_start:
        warm = os.environ.get("GENOME_SENTINEL_WARM", "1") != "0"
        if not (warm and data_path is None and STATE.load_warm()):
            STATE.load(data_path or DEFAULT_DATA)
            STATE.train()
    return app
