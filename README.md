# Genome Sentinel

**Mutation-based robustness auditing for biological sequence classifiers.**

M.Sc. Bioinformatics minor project — Ariz Ali, Department of Computer Science,
Jamia Millia Islamia. Supervisor: Dr. Jahiruddin.

---

A sequence classifier that scores 96% on a held-out test set can still have its
verdict reversed by **one** substitution. This project measures that, with the
operators genomes actually use, on any dataset you give it, and reports the
result in the language of variant biology.

```bash
pip install -r requirements.txt
python run.py                      # dashboard at http://127.0.0.1:5000
```

**Source code:** <https://github.com/arizali-bioinfo/genome-sentinel>

---

## What it found on the real benchmark

Measured by this code on the UCI splice-junction dataset (3,190 sequences,
60 bases, classes EI / IE / N). Reproduce with `make audit`.

| Measurement | Value | What it means |
| --- | --- | --- |
| Test accuracy | **95.9%** | Random Forest, k=4 k-mers + positional encoding, 502 features |
| Cross-validated macro F1 | 95.6% ± 0.9 | stratified 5-fold on the training split |
| Mutation-tolerance score | **86.3%** | fraction of random 2-per-100-base loads leaving the call and its confidence intact |
| Class-flip rate at that load | 5.0% | |
| Tolerance threshold | **20.4 mutations per 100 bases** | load at which accuracy falls through a 70% floor |
| Sensitivity vs sequence constraint | **r = 0.811 (strong)** | the model depends on the positions the dataset constrains |
| Most sensitive positions | **29, 30, 28, 26** | the junction in this dataset falls between positions 30 and 31 |
| Minimal counterfactual | **1 substitution** | A→C at position 29 moved IE from 85.0% to 31.3% and flipped the class |

### The silent-substitution result

In the shipped example record (`reports/`), five typed mutations were applied to
one held-out sequence. Only one of them flipped the verdict:

| Mutation | Notation | Consequence | Δ probability | Flipped |
| --- | --- | --- | --- | --- |
| **silent** | c.30G>A | protein identical | **0.462** | **yes** |
| missense | c.31A>C | one residue swapped | 0.050 | no |
| nonsense | c.28C>T | premature stop | 0.150 | no |
| frameshift insertion | c.31_32insA | frame shifts downstream | 0.050 | no |
| splice donor disruption | c.46_47delinsAA | GT consensus lost | 0.037 | no |

A substitution that leaves the encoded protein **unchanged** reversed the call,
while a premature stop codon and a frameshift did not. The model is reading
nucleotide identity at the junction position rather than coding consequence.
Both facts are invisible to a test set, and the second is only visible because
the engine translates the affected codon before classifying the edit.

Two of the table rows above are the point of the whole project. The strong correlation
says this model learned biology rather than an artefact — a claim normally
asserted, here measured. The single-substitution counterfactual says the same
model is locally fragile at the junction, which no test-set accuracy reveals.

### A second finding, for free

Dropping positional encoding and using k-mer frequencies alone takes the same
pipeline from **95.9% to 73.0%**. Splice junctions are positional, and a
frequency representation discards exactly the information the task needs. The
framework surfaces that as a feature-design result rather than a mystery.

---

## Install and run

Python 3.10 or newer.

```bash
git clone <your-repo>  &&  cd genome-sentinel
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run.py                     # dashboard
python run.py --data data/my_sequences.csv --port 8080
make test                         # 50 tests
make audit                        # CLI training + full robustness audit + experiment record
```

First start trains the model and takes a few seconds. Nothing leaves your
machine and no GPU is used.

---

## The dashboard

| Panel | What it does |
| --- | --- |
| **1 · Dataset & model** | Ingestion profile with quality flags, candidate model comparison on one fixed feature space, confusion matrix, k and encoding controls, paste-your-own-data box |
| **2 · Mutation laboratory** | Click a base or apply any of 15 typed operators; live translation, before/after verdicts, feature drift, full variant annotation with every score term shown, and the three case studies with their controls |
| **3 · Robustness** | Positional sensitivity scan laid over the dataset's information content with the correlation reported; dose–response curve with the tolerance threshold; class-flip rate per mutation class |
| **4 · Explainability** | Feature importance, attribution mapped from k-mer coordinates back onto sequence positions, greedy counterfactual search |
| **5 · Experiment record** | Builds a reproducible JSON + Markdown record and writes it to `reports/` |

---

## Project layout

```
genome-sentinel/
├── run.py                      entry point for the dashboard
├── genome_sentinel/
│   ├── ingestion.py            format, alphabet and schema detection; quality audit
│   ├── features.py             k-mer, positional and compositional features; fixed space
│   ├── models.py               candidate training, comparison, calibration, model card
│   ├── mutations.py            the typed mutation engine and the genetic code
│   ├── annotation.py           variant class, notation, motif overlap, proxy score
│   ├── robustness.py           tolerance, positional scan, dose response, class comparison
│   ├── explain.py              importance, position mapping, counterfactual search
│   ├── report.py               experiment records
│   └── api.py                  Flask app and JSON API
├── data/splice_junction.csv    the UCI benchmark, parsed (see data/README.md)
├── scripts/train_cli.py        headless training and audit
├── templates/ static/          the dashboard
└── tests/                      50 tests
```

---

## The mutation engine

Fifteen operators, each a real class of genomic event rather than arbitrary noise.
Substitutions are typed by **translating the affected codon**, which is what lets
the framework separate sensitivity to nucleotide change from sensitivity to coding
consequence.

| Family | Operators |
| --- | --- |
| Substitution | `transition`, `transversion`, `silent`, `missense`, `nonsense` |
| Indel | `frameshift_insertion`, `frameshift_deletion`, `inframe_insertion`, `inframe_deletion` |
| Structural | `tandem_duplication`, `inversion` |
| Regulatory | `splice_donor_disruption`, `splice_acceptor_disruption`, `motif_disruption` |
| Multi-site | `signature_load` |

**The silent control is the sharpest test in the project.** A silent substitution
leaves the encoded protein identical. If the prediction moves, the model is
reacting to nucleotide composition, not to coding consequence — and no perturbation
scheme that skips translation can draw that distinction.

```python
from genome_sentinel import MutationEngine, translate_seq

engine = MutationEngine(seed=2026)                       # seeded: fully reproducible
rec = engine.apply(seq, "silent", position=30, frame=0)
assert translate_seq(rec.original) == translate_seq(rec.mutated)
print(rec.hgvs_like(), rec.consequence)                  # c.31T>C silent
```

---

## Library use

```python
from genome_sentinel import load_dataset, ModelRegistry, RobustnessEngine, Explainer
from genome_sentinel.annotation import annotate, positional_information_content

ds  = load_dataset("data/splice_junction.csv")
print(*ds.profile.summary_lines(), sep="\n")

reg  = ModelRegistry(ds, k=4, use_positional=True)
reg.train_all()
best = reg.best()
print(reg.comparison_table())

rob = RobustnessEngine(best)
ic  = positional_information_content(ds.sequences)
seq = ds.sequences[0]

scan = rob.positional_scan(seq)
print(rob.constraint_agreement(scan["profile"], ic))     # {'r': 0.811, 'strength': 'strong', ...}
print(rob.mutation_tolerance(seq)["tolerance_score"])
print(rob.dose_response(ds.sequences[:80], ds.labels[:80])["tolerance_threshold"])
print(Explainer(best).counterfactual(seq)["n_edits"])
```

### JSON API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health` `GET /api/dataset` `GET /api/sequences` | state and data |
| `POST /api/dataset/upload` `POST /api/dataset/reset` `POST /api/train` | ingestion and training |
| `POST /api/predict` `POST /api/mutate` | single-sequence work |
| `POST /api/scan` `POST /api/tolerance` `POST /api/dose` `POST /api/class-comparison` | robustness |
| `POST /api/explain` `POST /api/counterfactual` | explainability |
| `POST /api/report` | experiment record |

---

## Reproducibility

Every random seed is fixed at 2026 and recorded. Mutation records store the
class, position, reference and alternate bases, codon context, reading frame and
consequence. Model cards carry hyperparameters, the exact split and the feature
configuration. The experiment record in `reports/` holds all of it, and is
sufficient to regenerate any number quoted above.

## Scope and boundary

Genome Sentinel is a research-support and teaching instrument.

- Simulated variants are **synthetic constructs for model testing**. They are not
  observed variants and carry no evidence of occurrence or effect in any organism.
- The pathogenicity-proxy score is a **transparent heuristic** over sequence-level
  criteria with every term exposed. It is not a trained or validated pathogenicity
  predictor.
- The conservation proxy is positional information content **within the loaded
  dataset**. It is not cross-species conservation.
- Attribution and importance describe **model behaviour**, not biological causation.
- Clinical diagnosis, treatment decisions and experimental validation are outside
  the scope of this project.

## Acknowledgements

UCI Machine Learning Repository (Molecular Biology — Splice-junction Gene
Sequences); scikit-learn; NumPy, SciPy, pandas; Flask; the HGVS recommendations
that the notation style follows loosely.

## Licence

MIT, for academic and research use.

---

## Deploying the dashboard

The repository ships with `wsgi.py` and `render.yaml`, so the Flask app can be
hosted without changes:

```bash
gunicorn wsgi:app --workers 1 --threads 4 --timeout 180
```

On Render, connect the repository and accept the settings in `render.yaml`. The
model is trained once when the worker boots, which takes a few seconds, and is
then frozen for the life of the process, exactly as it is locally.

---

## Auditing a real gene

Component 4 can retrieve a record live from the NCBI Nucleotide database
(E-utilities) by accession number or gene name, and cut it into windows of the
length the classifier was trained on. Each window is then classified and
mutated exactly like a benchmark sequence.

A retrieved record carries no class label, so it is a test subject rather than
training data — which is the point: it exercises the dataset-agnostic claim on
real sequence. This is the only part of the framework that needs an internet
connection; everything else runs offline.
