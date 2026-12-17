"""Genome Sentinel — mutation-based robustness auditing for sequence classifiers.

An M.Sc. Bioinformatics minor project by Ariz Ali, Jamia Millia Islamia.

Research and teaching use only. Simulated variants are synthetic constructs for
model testing; nothing in this package is suitable for clinical interpretation.
"""
__version__ = "1.0.0"
__author__ = "Ariz Ali"

from .ingestion import Dataset, DatasetProfile, load_dataset, profile_dataset
from .features import KmerFeaturizer
from .models import ModelRegistry, TrainedModel
from .mutations import MutationEngine, MutationRecord, MUTATION_CLASSES, translate
from .annotation import annotate, VariantAnnotation
from .robustness import RobustnessEngine
from .explain import Explainer

__all__ = [
    "Dataset", "DatasetProfile", "load_dataset", "profile_dataset",
    "KmerFeaturizer", "ModelRegistry", "TrainedModel",
    "MutationEngine", "MutationRecord", "MUTATION_CLASSES", "translate",
    "annotate", "VariantAnnotation", "RobustnessEngine", "Explainer",
]
