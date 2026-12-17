"""Experiment records: everything needed to reproduce a reported number."""
from __future__ import annotations

import json
import platform
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__


def new_experiment_id() -> str:
    return f"GS-{datetime.now(timezone.utc):%Y%m%d}-{uuid.uuid4().hex[:8]}"


def build_report(*, dataset_profile: dict, model_card: dict,
                 mutations: list[dict] | None = None,
                 robustness: dict | None = None,
                 explanation: dict | None = None,
                 notes: str = "") -> dict:
    return {
        "experiment_id": new_experiment_id(),
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "framework": {"name": "Genome Sentinel", "version": __version__,
                      "python": platform.python_version()},
        "dataset_profile": dataset_profile,
        "model_card": model_card,
        "mutations": mutations or [],
        "robustness": robustness or {},
        "explanation": explanation or {},
        "notes": notes,
        "boundary": ("Simulated variants are synthetic constructs for model testing. "
                     "Attribution and importance describe model behaviour, not biological "
                     "causation. Research and teaching use only; not for clinical use."),
    }


def save_report(report: dict, directory: str | Path = "reports") -> Path:
    d = Path(directory); d.mkdir(parents=True, exist_ok=True)
    path = d / f"{report['experiment_id']}.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    return path


def render_markdown(report: dict) -> str:
    dp, mc = report["dataset_profile"], report["model_card"]
    lines = [
        f"# Genome Sentinel experiment {report['experiment_id']}",
        f"_Generated {report['generated_utc']} · framework v{report['framework']['version']}_",
        "", "## Dataset",
        f"- Source: `{dp.get('source','')}`",
        f"- {dp['n_records']} records · {dp['n_classes']} classes "
        f"({', '.join(dp['classes'])}) · alphabet {dp['alphabet']}",
        f"- Length {dp['length_min']}–{dp['length_max']} (median {dp['length_median']})",
        f"- Class counts: {dp['class_counts']}",
    ]
    for f in dp.get("flags", []):
        lines.append(f"- FLAG: {f}")
    tm = mc["test_metrics"]
    lines += ["", "## Model",
              f"- {mc['model']} · k={mc['features']['k']} · "
              f"{mc['features']['n_features']} features",
              f"- Test accuracy {tm['accuracy']:.3f} · balanced "
              f"{tm['balanced_accuracy']:.3f} · macro F1 {tm['f1_macro']:.3f}",
              f"- Cross-validated macro F1 {mc['cross_validation']['mean_f1_macro']:.3f} "
              f"± {mc['cross_validation']['std']:.3f}"]
    rb = report.get("robustness") or {}
    if rb:
        lines += ["", "## Robustness"]
        if rb.get("tolerance_threshold") is not None:
            lines.append(f"- Tolerance threshold {rb['tolerance_threshold']} "
                         f"{rb.get('tolerance_unit','')} at a {rb.get('floor')} floor")
        if rb.get("mean_mutation_tolerance") is not None:
            lines.append(f"- Mean mutation-tolerance score "
                         f"{rb['mean_mutation_tolerance']:.3f}")
        if rb.get("constraint_agreement", {}).get("r") is not None:
            ca = rb["constraint_agreement"]
            lines.append(f"- Sensitivity vs dataset constraint: r = {ca['r']} "
                         f"({ca.get('strength','')})")
    if report.get("mutations"):
        lines += ["", "## Mutations applied", "",
                  "| Class | Notation | Consequence | Δ probability | Flip |",
                  "| --- | --- | --- | --- | --- |"]
        for m in report["mutations"]:
            lines.append(f"| {m.get('mutation_class','')} | {m.get('notation','')} | "
                         f"{m.get('consequence','')} | {m.get('confidence_delta',0):.3f} | "
                         f"{'yes' if m.get('class_flip') else 'no'} |")
    lines += ["", "---", f"_{report['boundary']}_"]
    return "\n".join(lines)
