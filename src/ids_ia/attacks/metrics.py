"""Candidate selection and metrics for offline tabular evasion studies."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import recall_score


def select_detected_attack_indices(
    labels: np.ndarray,
    clean_probabilities: np.ndarray,
    threshold: float,
    max_samples: int,
    seed: int = 42,
) -> np.ndarray:
    """Select true attacks that the clean model correctly detects.

    Restricting the pilot to these rows makes an evasion count meaningful:
    each selected row was originally an attack and was initially detected.
    The selected indices are sampled reproducibly and returned in sorted order.
    """
    labels = np.asarray(labels).reshape(-1)
    clean_probabilities = np.asarray(clean_probabilities).reshape(-1)
    if labels.shape != clean_probabilities.shape:
        raise ValueError("labels et clean_probabilities doivent avoir la même taille")
    if max_samples <= 0:
        raise ValueError("max_samples doit être strictement positif")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold doit être compris entre 0 et 1")
    if not np.isfinite(clean_probabilities).all():
        raise ValueError("clean_probabilities contient une valeur non finie")

    candidates = np.flatnonzero((labels == 1) & (clean_probabilities >= threshold))
    if len(candidates) > max_samples:
        rng = np.random.default_rng(seed)
        candidates = np.sort(rng.choice(candidates, size=max_samples, replace=False))
    return candidates.astype(np.int64, copy=False)


def compute_evasion_metrics(
    labels: np.ndarray,
    clean_probabilities: np.ndarray,
    adversarial_probabilities: np.ndarray,
    threshold: float,
    constraints_satisfied: np.ndarray | None = None,
) -> dict[str, Any]:
    """Measure evasion against a fixed clean-model decision threshold.

    Attack success rate is conditional on a true attack being detected before
    perturbation. Robust recall is measured across all true attacks provided.
    The optional constraint mask must be computed on the raw tabular rows.
    """
    labels = np.asarray(labels).reshape(-1)
    clean_probabilities = np.asarray(clean_probabilities).reshape(-1)
    adversarial_probabilities = np.asarray(adversarial_probabilities).reshape(-1)
    if not (labels.shape == clean_probabilities.shape == adversarial_probabilities.shape):
        raise ValueError("labels et probabilités doivent avoir la même taille")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold doit être compris entre 0 et 1")
    if not np.isfinite(clean_probabilities).all() or not np.isfinite(adversarial_probabilities).all():
        raise ValueError("Les probabilités contiennent une valeur non finie")

    clean_detected_attack = (labels == 1) & (clean_probabilities >= threshold)
    adversarial_missed_attack = (labels == 1) & (adversarial_probabilities < threshold)
    denominator = int(clean_detected_attack.sum())
    success_count = int((clean_detected_attack & (adversarial_probabilities < threshold)).sum())
    attack_count = int((labels == 1).sum())

    result: dict[str, Any] = {
        "threshold": float(threshold),
        "sample_count": int(labels.size),
        "true_attack_count": attack_count,
        "attacks_detected_before_attack": denominator,
        "evasion_success_count": success_count,
        "evasion_success_rate": float(success_count / denominator) if denominator else None,
        "clean_attack_recall": float(recall_score(labels, clean_probabilities >= threshold, zero_division=0)),
        "adversarial_attack_recall": float(recall_score(labels, adversarial_probabilities >= threshold, zero_division=0)),
        "attacks_missed_after_attack": int(adversarial_missed_attack.sum()),
    }

    if constraints_satisfied is not None:
        constraints_satisfied = np.asarray(constraints_satisfied, dtype=bool).reshape(-1)
        if constraints_satisfied.shape != labels.shape:
            raise ValueError("constraints_satisfied doit avoir la même taille que labels")
        result["constraint_satisfied_count"] = int(constraints_satisfied.sum())
        result["constraint_satisfaction_rate"] = (
            float(constraints_satisfied.mean()) if constraints_satisfied.size else None
        )
        valid_clean_detected = clean_detected_attack & constraints_satisfied
        valid_denominator = int(valid_clean_detected.sum())
        valid_successes = int((valid_clean_detected & (adversarial_probabilities < threshold)).sum())
        result["valid_evasion_success_count"] = valid_successes
        result["valid_evasion_success_rate"] = (
            float(valid_successes / valid_denominator) if valid_denominator else None
        )
        result["valid_attacks_detected_before_attack"] = valid_denominator

    return result
