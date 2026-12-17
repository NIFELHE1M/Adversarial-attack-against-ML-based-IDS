"""Run a small, offline CAA pilot against the clean MLP baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from ids_ia.attacks.metrics import compute_evasion_metrics
from ids_ia.models.mlp import IDSMLP


PROJECT_ROOT = Path(__file__).resolve().parents[3]
TRAIN_CSV = PROJECT_ROOT / "data" / "raw" / "unsw_nb15" / "Training and Testing Sets" / "UNSW_NB15_training-set.csv"
TEST_CSV = PROJECT_ROOT / "data" / "raw" / "unsw_nb15" / "Training and Testing Sets" / "UNSW_NB15_testing-set.csv"
CHECKPOINT = PROJECT_ROOT / "artifacts" / "models" / "unsw_nb15_mlp_baseline.pt"
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed" / "unsw_nb15_binary.npz"
ADAPTER_FILE = PROJECT_ROOT / "artifacts" / "runs" / "unsw_nb15_phase2_caa_adapter.json"
PILOT_FILE = PROJECT_ROOT / "artifacts" / "runs" / "unsw_nb15_phase2_shared_pilot.json"
MAIN_COHORT_FILE = PROJECT_ROOT / "artifacts" / "runs" / "unsw_nb15_phase2_mlp_main_cohort.json"
DEFENDED_COHORT_FILE = PROJECT_ROOT / "artifacts" / "runs" / "unsw_nb15_phase3_mlp_defense_test_cohort.json"
DEFENDED_ADAPTER_FILE = PROJECT_ROOT / "artifacts" / "runs" / "unsw_nb15_phase3_caa_adapter_defended.json"
DEFENDED_CHECKPOINT = PROJECT_ROOT / "artifacts" / "models" / "unsw_nb15_mlp_adversarial.pt"
RUNS_DIR = PROJECT_ROOT / "artifacts" / "runs"
RESULTS_DIR = PROJECT_ROOT / "reports" / "results"


def _encode_frame(frame: pd.DataFrame, metadata: dict[str, Any]) -> np.ndarray:
    rows = np.empty((len(frame), len(metadata["feature_names"])), dtype=np.float32)
    for column_index, name in enumerate(metadata["feature_names"]):
        if name in metadata["categorical_columns"]:
            mapping = metadata["category_codes"][name]
            values = frame[name].astype(str)
            unknown = sorted(set(values) - set(mapping))
            if unknown:
                raise ValueError(f"Catégories inconnues pour {name}: {unknown}")
            rows[:, column_index] = values.map(mapping).to_numpy(dtype=np.float32)
        else:
            rows[:, column_index] = pd.to_numeric(frame[name], errors="raise").to_numpy(dtype=np.float32)
    return rows


def _decode_rows(rows: np.ndarray, metadata: dict[str, Any]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=metadata["feature_names"])
    for name in metadata["feature_names"]:
        if name in metadata["categorical_columns"]:
            categories = metadata["categories"][name]
            indices = np.rint(frame[name].to_numpy(dtype=np.float64)).astype(np.int64)
            if np.any(indices < 0) or np.any(indices >= len(categories)):
                raise ValueError(f"Code catégoriel invalide pour {name}")
            frame[name] = [categories[index] for index in indices]
        elif metadata["feature_types"][name] == "int":
            frame[name] = np.rint(frame[name].to_numpy(dtype=np.float64)).astype(np.int64)
        else:
            frame[name] = frame[name].astype(np.float64)
    return frame


def _metrics_from_confusion(confusion: dict[str, int]) -> dict[str, float | int]:
    tn, fp, fn, tp = (int(confusion[key]) for key in ("tn", "fp", "fn", "tp"))
    total = tn + fp + fn + tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": (tn + tp) / total if total else 0.0,
        "attack_precision": precision,
        "attack_recall": recall,
        "attack_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
    }


def _predict_checkpoint_probabilities(
    X: np.ndarray,
    checkpoint: dict[str, Any],
    batch_size: int = 4096,
) -> np.ndarray:
    model = IDSMLP(input_dim=int(checkpoint["input_dim"]), dropout=float(checkpoint["dropout"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    scores: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            batch = torch.as_tensor(X[start : start + batch_size], dtype=torch.float32)
            scores.append(torch.softmax(model(batch), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(scores) if scores else np.empty(0, dtype=np.float32)


def _classification_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    predicted = probabilities >= threshold
    tn = int(((labels == 0) & ~predicted).sum())
    fp = int(((labels == 0) & predicted).sum())
    fn = int(((labels == 1) & ~predicted).sum())
    tp = int(((labels == 1) & predicted).sum())
    result = _metrics_from_confusion({"tn": tn, "fp": fp, "fn": fn, "tp": tp})
    result["roc_auc"] = float(roc_auc_score(labels, probabilities))
    result["average_precision"] = float(average_precision_score(labels, probabilities))
    return result


def _known_relation_checks(rows: np.ndarray, feature_names: list[str]) -> dict[str, np.ndarray]:
    """Check arithmetic relations observed in every clean dataset partition."""
    index = {name: feature_names.index(name) for name in feature_names}
    tcprtt_ok = np.isclose(
        rows[:, index["tcprtt"]],
        rows[:, index["synack"]] + rows[:, index["ackdat"]],
        atol=1e-5,
    )
    spkts = rows[:, index["spkts"]]
    dpkts = rows[:, index["dpkts"]]
    smean_ok = (spkts > 0) & np.isclose(
        rows[:, index["smean"]], rows[:, index["sbytes"]] / np.maximum(spkts, 1), atol=0.5
    )
    dmean_ok = (dpkts > 0) & np.isclose(
        rows[:, index["dmean"]], rows[:, index["dbytes"]] / np.maximum(dpkts, 1), atol=0.5
    )
    return {
        "tcprtt_equals_synack_plus_ackdat": tcprtt_ok,
        "smean_matches_sbytes_over_spkts_with_rounding": smean_ok,
        "dmean_matches_dbytes_over_dpkts_with_rounding": dmean_ok,
    }


class MLPInputAdapter(nn.Module):
    """Map TabularBench's raw numeric/categorical rows to the saved MLP input."""

    def __init__(self, checkpoint: dict[str, Any], metadata: dict[str, Any]) -> None:
        super().__init__()
        self.threshold = float(metadata["threshold_from_validation"])
        self.feature_names = metadata["feature_names"]
        self.numeric_columns = metadata["numeric_columns"]
        self.categorical_columns = metadata["categorical_columns"]
        self.numeric_indices = [self.feature_names.index(name) for name in self.numeric_columns]
        self.categorical_indices = [self.feature_names.index(name) for name in self.categorical_columns]
        self.category_sizes = [len(metadata["categories"][name]) for name in self.categorical_columns]
        self.register_buffer(
            "numeric_mean",
            torch.tensor([metadata["numeric_mean"][name] for name in self.numeric_columns], dtype=torch.float32),
        )
        self.register_buffer(
            "numeric_scale",
            torch.tensor([metadata["numeric_scale"][name] for name in self.numeric_columns], dtype=torch.float32),
        )
        self.network = IDSMLP(
            input_dim=int(checkpoint["input_dim"]),
            dropout=float(checkpoint["dropout"]),
        )
        expected_dim = len(self.numeric_columns) + sum(self.category_sizes)
        if expected_dim != int(checkpoint["input_dim"]):
            raise ValueError(
                f"Le pont raw→MLP produit {expected_dim} entrées, "
                f"mais le checkpoint attend {checkpoint['input_dim']}"
            )
        self.network.load_state_dict(checkpoint["model_state_dict"])
        self.network.eval()

    @property
    def wrapper_model(self):
        return self

    def _build_model_input(self, raw_rows: torch.Tensor) -> torch.Tensor:
        numeric = raw_rows[:, self.numeric_indices]
        standardized = (numeric - self.numeric_mean) / self.numeric_scale
        categorical = []
        for index, size in zip(self.categorical_indices, self.category_sizes):
            codes = torch.round(raw_rows[:, index]).long()
            categorical.append(F.one_hot(codes, num_classes=size).to(raw_rows.dtype))
        return torch.cat([standardized] + categorical, dim=1)

    def original_logits(self, raw_rows: torch.Tensor) -> torch.Tensor:
        return self.network(self._build_model_input(raw_rows))

    def forward(self, raw_rows: torch.Tensor) -> torch.Tensor:
        logits = self.original_logits(raw_rows)
        decision_offset = float(np.log(self.threshold / (1.0 - self.threshold)))
        calibrated_attack_logit = logits[:, 1] - logits[:, 0] - decision_offset
        return torch.stack([torch.zeros_like(calibrated_attack_logit), calibrated_attack_logit], dim=1)

    def __call__(self, raw_rows, *args, **kwargs):
        # TabularBench's ObjectiveCalculator calls classifiers with NumPy rows;
        # CAPGD calls the same object with torch tensors to retain gradients.
        if isinstance(raw_rows, np.ndarray):
            with torch.inference_mode():
                logits = self.forward(torch.as_tensor(raw_rows, dtype=torch.float32))
            return logits.cpu().numpy()
        return super().__call__(raw_rows, *args, **kwargs)

    def predict_proba(self, raw_rows: np.ndarray) -> np.ndarray:
        rows = torch.as_tensor(raw_rows, dtype=torch.float32)
        with torch.inference_mode():
            return torch.softmax(self(rows), dim=1).cpu().numpy()

    def original_attack_probability(self, raw_rows: np.ndarray) -> np.ndarray:
        rows = torch.as_tensor(raw_rows, dtype=torch.float32)
        with torch.inference_mode():
            return torch.softmax(self.original_logits(rows), dim=1)[:, 1].cpu().numpy()


def _load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # PyTorch versions before the weights_only argument
        return torch.load(path, map_location="cpu")


def run_caa_pilot(
    eps: float = 0.1,
    steps: int = 10,
    generations: int = 10,
    offsprings: int = 10,
    jobs: int = 2,
    cohort: str = "pilot",
    validate_only: bool = False,
) -> dict[str, Any]:
    if cohort not in {"pilot", "main", "defended"}:
        raise ValueError("cohort doit valoir 'pilot', 'main' ou 'defended'")
    cohort_file = {"pilot": PILOT_FILE, "main": MAIN_COHORT_FILE, "defended": DEFENDED_COHORT_FILE}[cohort]
    adapter_file = DEFENDED_ADAPTER_FILE if cohort == "defended" else ADAPTER_FILE
    checkpoint_path = DEFENDED_CHECKPOINT if cohort == "defended" else CHECKPOINT
    if not adapter_file.is_file():
        raise FileNotFoundError(
            f"Métadonnées CAA absentes : {adapter_file}; lancer d'abord ids_ia.attacks.export_caa_adapter"
        )
    if not checkpoint_path.is_file() or not cohort_file.is_file():
        raise FileNotFoundError(f"Le checkpoint MLP ou le cohort {cohort} est introuvable")

    # Imported here so the ordinary Python 3.12 environment does not need TabularBench.
    from tabularbench.attacks.caa.caa import ConstrainedAutoAttack
    from tabularbench.constraints.constraints import Constraints
    from tabularbench.constraints.relation_constraint import Feature
    from tabularbench.models.tab_scaler import TabScaler

    metadata = json.loads(adapter_file.read_text(encoding="utf-8"))
    profile = metadata.get("mutable_feature_profile", "tcp_windows")
    name_parts = ["unsw_nb15_phase3_mlp_caa_defended"] if cohort == "defended" else ["unsw_nb15_phase2_mlp_caa"]
    if cohort == "main":
        name_parts.append("main")
    name_parts.append(profile)
    output_stem = "_".join(name_parts)
    output_npz = RUNS_DIR / f"{output_stem}.npz"
    output_csv = RUNS_DIR / f"{output_stem}_rows.csv"
    output_json = RESULTS_DIR / f"{output_stem}.json"
    cohort_data = json.loads(cohort_file.read_text(encoding="utf-8"))
    train = pd.read_csv(TRAIN_CSV, low_memory=False)
    test = pd.read_csv(TEST_CSV, low_memory=False)
    X_train = _encode_frame(train.iloc[metadata["train_fit_indices"]], metadata)
    cohort_indices = np.asarray(metadata.get("cohort_indices", metadata["pilot_indices"]), dtype=np.int64)
    X_clean = _encode_frame(test.iloc[cohort_indices], metadata)
    y = np.ones(len(X_clean), dtype=np.int64)

    types = np.asarray([metadata["feature_types"][name] for name in metadata["feature_names"]])
    scaler = TabScaler(num_scaler="min_max", one_hot_encode=True)
    scaler.fit(X_train, x_type=types)

    mutable_features = np.asarray(
        [name in metadata["mutable_features"] for name in metadata["feature_names"]],
        dtype=bool,
    )
    lower_bounds = np.asarray(
        [metadata["training_bounds"][name][0] for name in metadata["feature_names"]],
        dtype=np.float32,
    )
    upper_bounds = np.asarray(
        [metadata["training_bounds"][name][1] for name in metadata["feature_names"]],
        dtype=np.float32,
    )
    relation_constraints = (
        [
            Feature("tcprtt") == Feature("synack") + Feature("ackdat"),
            # Redundant but meaningful: handshake components are nonnegative,
            # so neither component may exceed their total round-trip time.
            Feature("synack") <= Feature("tcprtt"),
        ]
        if profile == "tcp_coherent"
        else None
    )
    constraints = Constraints(
        feature_types=types,
        mutable_features=mutable_features,
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
        relation_constraints=relation_constraints,
        feature_names=metadata["feature_names"],
    )
    checkpoint = _load_checkpoint(checkpoint_path)
    model = MLPInputAdapter(checkpoint, metadata).eval()

    clean_probabilities = model.original_attack_probability(X_clean)
    saved_scores = cohort_data["selected_clean_attack_probabilities"]
    expected_clean = np.asarray(saved_scores["mlp"] if isinstance(saved_scores, dict) else saved_scores, dtype=np.float64)
    if not np.allclose(clean_probabilities, expected_clean, rtol=1e-4, atol=1e-5):
        max_error = float(np.max(np.abs(clean_probabilities - expected_clean)))
        raise RuntimeError(f"L’adaptateur ne reproduit pas les scores propres enregistrés (écart max {max_error:.6g})")
    if not np.all(clean_probabilities >= float(metadata["threshold_from_validation"])):
        raise RuntimeError("Le cohort comprend des lignes sous le seuil déclaré dans l’adaptateur")
    if validate_only:
        return {
            "status": "preflight_passed",
            "attack_executed": False,
            "cohort": cohort,
            "cohort_count": int(len(cohort_indices)),
            "model_checkpoint": str(checkpoint_path.relative_to(PROJECT_ROOT)),
            "threshold_from_validation": float(metadata["threshold_from_validation"]),
            "clean_score_check": "passed; inference adapter reproduces all saved selected scores",
            "clean_probability_min": float(clean_probabilities.min()),
            "clean_probability_max": float(clean_probabilities.max()),
        }

    attack = ConstrainedAutoAttack(
        constraints=constraints,
        constraints_eval=constraints,
        scaler=scaler,
        model=model,
        model_objective=model,
        n_jobs=jobs,
        norm="Linf",
        eps=eps,
        seed=int(metadata["pilot_seed"]),
        verbose=cohort == "pilot",
        steps=steps,
        n_gen=generations,
        n_offsprings=offsprings,
        n_classes=2,
    )
    X_adversarial = attack(torch.as_tensor(X_clean, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long))
    if isinstance(X_adversarial, torch.Tensor):
        X_adversarial = X_adversarial.detach().cpu().numpy()
    X_adversarial = np.asarray(X_adversarial, dtype=np.float32)
    adversarial_probabilities = model.original_attack_probability(X_adversarial)
    changed_values = np.abs(X_adversarial - X_clean) > 1e-6
    changed_feature_counts = {
        name: int(changed_values[:, index].sum())
        for index, name in enumerate(metadata["feature_names"])
        if changed_values[:, index].any()
    }
    scaled_clean = np.asarray(scaler.transform(X_clean), dtype=np.float32)
    scaled_adversarial = np.asarray(scaler.transform(X_adversarial), dtype=np.float32)
    scaled_linf = np.max(np.abs(scaled_adversarial - scaled_clean), axis=1)
    perturbation_summary = {
        "rows_with_any_change": int(changed_values.any(axis=1).sum()),
        "changed_features_by_row_mean_including_unchanged_rows": float(changed_values.sum(axis=1).mean()),
        "changed_features_by_row_mean_among_changed_rows": float(changed_values.sum(axis=1)[changed_values.any(axis=1)].mean()) if changed_values.any(axis=1).any() else 0.0,
        "changed_feature_counts": changed_feature_counts,
        "max_linf_after_tab_scaler": float(scaled_linf.max()) if len(scaled_linf) else 0.0,
        "configured_epsilon": float(eps),
        "all_rows_within_epsilon": bool(np.all(scaled_linf <= eps + 1e-5)),
    }

    immutable_mask = ~mutable_features
    in_bounds = np.logical_and(X_adversarial >= lower_bounds, X_adversarial <= upper_bounds).all(axis=1)
    immutable_unchanged = np.isclose(X_adversarial[:, immutable_mask], X_clean[:, immutable_mask], atol=1e-5).all(axis=1)
    integer_indices = [i for i, name in enumerate(metadata["feature_names"]) if metadata["feature_types"][name] == "int"]
    integer_valid = np.isclose(X_adversarial[:, integer_indices], np.round(X_adversarial[:, integer_indices]), atol=1e-5).all(axis=1)
    categorical_valid = np.ones(len(X_clean), dtype=bool)
    for name in metadata["categorical_columns"]:
        index = metadata["feature_names"].index(name)
        size = len(metadata["categories"][name])
        categorical_valid &= (X_adversarial[:, index] >= 0) & (X_adversarial[:, index] < size)
        categorical_valid &= np.isclose(X_adversarial[:, index], np.round(X_adversarial[:, index]), atol=1e-5)
    constraints_satisfied = in_bounds & immutable_unchanged & integer_valid & categorical_valid
    clean_relations = _known_relation_checks(X_clean, metadata["feature_names"])
    adversarial_relations = _known_relation_checks(X_adversarial, metadata["feature_names"])
    all_relations_clean = np.logical_and.reduce(list(clean_relations.values()))
    all_relations_adversarial = np.logical_and.reduce(list(adversarial_relations.values()))
    if profile == "tcp_coherent":
        # This profile is only considered valid when all three relations
        # audited on the clean dataset remain satisfied after the attack.
        constraints_satisfied &= all_relations_adversarial & (scaled_linf <= eps + 1e-5)

    metrics = compute_evasion_metrics(
        labels=y,
        clean_probabilities=clean_probabilities,
        adversarial_probabilities=adversarial_probabilities,
        threshold=float(metadata["threshold_from_validation"]),
        constraints_satisfied=constraints_satisfied,
    )
    threshold = float(metadata["threshold_from_validation"])
    validity_aware_probabilities = clean_probabilities.copy()
    validity_aware_probabilities[constraints_satisfied] = adversarial_probabilities[constraints_satisfied]
    valid_initial_detections = (y == 1) & (clean_probabilities >= threshold) & constraints_satisfied
    valid_evasions = valid_initial_detections & (adversarial_probabilities < threshold)
    valid_denominator = int(valid_initial_detections.sum())
    metrics["valid_subset_robust_attack_recall"] = (
        float(1.0 - valid_evasions.sum() / valid_denominator) if valid_denominator else None
    )
    metrics["validity_aware_robust_attack_recall"] = float(
        recall_score(y, validity_aware_probabilities >= threshold, zero_division=0)
    )
    metrics["validity_aware_evasion_rate_on_full_cohort"] = float(
        ((y == 1) & (validity_aware_probabilities < threshold)).sum() / max(int((y == 1).sum()), 1)
    )
    relation_report = {
        name: {
            "clean_pass_count": int(clean_ok.sum()),
            "adversarial_pass_count": int(adversarial_relations[name].sum()),
        }
        for name, clean_ok in clean_relations.items()
    }
    relation_report["joint"] = {
        "clean_pass_count": int(all_relations_clean.sum()),
        "adversarial_pass_count": int(all_relations_adversarial.sum()),
        "relation_consistent_evasion_count": int(
            (all_relations_adversarial & (adversarial_probabilities < metadata["threshold_from_validation"])).sum()
        ),
        "scope_note": "Arithmetic checks observed on the provided clean CSV partitions; passing them does not establish packet-level validity.",
    }
    selected_raw = test.iloc[cohort_indices].reset_index(drop=True)
    adversarial_raw = _decode_rows(X_adversarial, metadata)
    category_metrics: dict[str, Any] = {}
    for category in sorted(selected_raw["attack_cat"].astype(str).unique()):
        mask = selected_raw["attack_cat"].astype(str).to_numpy() == category
        category_valid = mask & constraints_satisfied
        category_valid_evasions = category_valid & (adversarial_probabilities < metadata["threshold_from_validation"])
        category_metrics[category] = {
            "count": int(mask.sum()),
            "evasion_count": int((mask & (adversarial_probabilities < metadata["threshold_from_validation"])).sum()),
            "evasion_rate": float((adversarial_probabilities[mask] < metadata["threshold_from_validation"]).mean()),
            "valid_count": int(category_valid.sum()),
            "valid_evasion_count": int(category_valid_evasions.sum()),
            "valid_evasion_rate": float(category_valid_evasions.sum() / category_valid.sum()) if category_valid.any() else None,
        }

    full_test_context = None
    if cohort in {"main", "defended"}:
        model_report_name = "unsw_nb15_mlp_adversarial_training.json" if cohort == "defended" else "unsw_nb15_mlp_baseline.json"
        model_report = json.loads((RESULTS_DIR / model_report_name).read_text(encoding="utf-8"))
        if not PROCESSED_DATA.is_file():
            raise FileNotFoundError(f"Test préparé introuvable : {PROCESSED_DATA}")
        with np.load(PROCESSED_DATA, allow_pickle=False) as processed:
            X_test = processed["X_test"]
            y_test = processed["y_test"].astype(np.int64)
        clean_test_probabilities = _predict_checkpoint_probabilities(X_test, checkpoint)
        adversarial_test_probabilities = clean_test_probabilities.copy()
        valid_test_indices = cohort_indices[constraints_satisfied]
        adversarial_test_probabilities[valid_test_indices] = adversarial_probabilities[constraints_satisfied]
        clean_test_metrics = _classification_metrics(
            y_test, clean_test_probabilities, float(metadata["threshold_from_validation"])
        )
        adversarial_test_metrics = _classification_metrics(
            y_test, adversarial_test_probabilities, float(metadata["threshold_from_validation"])
        )
        full_test_context = {
            "clean_test_metrics": clean_test_metrics,
            "attacked_test_metrics": adversarial_test_metrics,
            "attempted_rows_count": int(len(cohort_indices)),
            "valid_adversarial_rows_replaced": int(constraints_satisfied.sum()),
            "invalid_adversarial_rows_left_clean": int((~constraints_satisfied).sum()),
            "scope_note": "Only valid adversarial versions replace their correctly detected, training-supported TCP test rows; invalid attack outputs and every other test row remain clean.",
        }
        if cohort == "main":
            baseline_confusion = model_report["test_metrics"]["confusion_matrix"]
            computed_confusion = {key: clean_test_metrics[key] for key in ("tn", "fp", "fn", "tp")}
            if any(int(baseline_confusion[key]) != computed_confusion[key] for key in computed_confusion):
                raise RuntimeError("Les métriques propres recalculées ne correspondent pas au rapport MLP de référence")
        else:
            baseline_report = json.loads((RESULTS_DIR / "unsw_nb15_mlp_baseline.json").read_text(encoding="utf-8"))
            full_test_context["baseline_test_metrics"] = baseline_report["test_metrics"]
            full_test_context["model_threshold_source"] = model_report_name

    csv_table = pd.DataFrame({
        "test_row_index": cohort_indices,
        "attack_cat": selected_raw["attack_cat"].astype(str),
        "true_label": selected_raw["label"].astype(int),
        "clean_attack_probability": clean_probabilities,
        "adversarial_attack_probability": adversarial_probabilities,
        "clean_prediction": (clean_probabilities >= metadata["threshold_from_validation"]).astype(int),
        "adversarial_prediction": (adversarial_probabilities >= metadata["threshold_from_validation"]).astype(int),
        "evasion_success": adversarial_probabilities < metadata["threshold_from_validation"],
        "constraints_satisfied": constraints_satisfied,
    })
    for name in metadata["feature_names"]:
        csv_table[f"clean_{name}"] = selected_raw[name].to_numpy()
        csv_table[f"adversarial_{name}"] = adversarial_raw[name].to_numpy()
        if name in metadata["mutable_features"] and name not in metadata["categorical_columns"]:
            csv_table[f"delta_{name}"] = (
                pd.to_numeric(adversarial_raw[name], errors="raise").to_numpy(dtype=np.float64)
                - pd.to_numeric(selected_raw[name], errors="raise").to_numpy(dtype=np.float64)
            )

    result: dict[str, Any] = {
        "dataset": "UNSW-NB15",
        "model": "MLP adversarially fine-tuned" if cohort == "defended" else "MLP baseline",
        "attack": "CAA (CAPGD followed by MOEVA)",
        "mutable_feature_profile": profile,
        "scope": "offline tabular feature-space experiment; no PCAP or live network traffic",
        "evaluation_cohort": cohort_data.get("cohort", cohort),
        "cohort_size": int(len(cohort_indices)),
        "cohort_manifest": str(cohort_file.relative_to(PROJECT_ROOT)),
        "model_checkpoint": str(checkpoint_path.relative_to(PROJECT_ROOT)),
        "mutable_features": metadata["mutable_features"],
        "immutable_features": [name for name in metadata["feature_names"] if name not in metadata["mutable_features"]],
        "constraints": (
            "TCP-only training bounds, integer/category validity, immutable-feature preservation, and all three audited arithmetic relations; tcprtt is repaired as synack + ackdat. Packet-level validity is not claimed"
            if profile == "tcp_coherent"
            else "training-set numeric bounds, integer/category validity, immutable-feature preservation; cross-feature relations are not enforced and packet-level validity is not claimed"
        ),
        "constraint_metric_definition": (
            "valid_evasion_success_rate requires bounds, types, immutable preservation, and all three audited arithmetic relations"
            if profile == "tcp_coherent"
            else "valid_evasion_success_rate checks only the constraints listed above; arithmetic relations are reported separately"
        ),
        "known_arithmetic_relation_checks": relation_report,
        "parameters": {"norm": "Linf", "eps": eps, "steps": steps, "generations": generations, "offsprings": offsprings, "jobs": jobs, "seed": int(metadata["pilot_seed"])},
        "metrics": metrics,
        "target_evasion_rate": 0.30,
        "target_metric": "valid_evasion_success_rate" if profile == "tcp_coherent" else "evasion_success_rate",
        "target_met": bool(
            metrics.get("valid_evasion_success_rate" if profile == "tcp_coherent" else "evasion_success_rate") is not None
            and metrics["valid_evasion_success_rate" if profile == "tcp_coherent" else "evasion_success_rate"] >= 0.30
        ),
        "metrics_by_attack_category": category_metrics,
        "full_test_context": full_test_context,
        "perturbation_summary": perturbation_summary,
        "adapter_score_check": f"passed; clean scores matched the {cohort} cohort manifest",
        "artifacts": {
            "adversarial_rows_npz": str(output_npz.resolve()),
            "row_level_csv": str(output_csv.resolve()),
        },
    }
    if cohort == "pilot":
        result["pilot_indices"] = cohort_indices.tolist()
        result["adversarial_probabilities_original_mlp"] = [float(value) for value in adversarial_probabilities]
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        test_row_indices=cohort_indices,
        X_clean_raw_coded=X_clean,
        X_adversarial_raw_coded=X_adversarial,
        y=y,
        clean_attack_probability=clean_probabilities,
        adversarial_attack_probability=adversarial_probabilities,
        constraints_satisfied=constraints_satisfied,
        evasion_success=adversarial_probabilities < metadata["threshold_from_validation"],
    )
    csv_table.to_csv(output_csv, index=False, encoding="utf-8-sig")
    output_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eps", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--offsprings", type=int, default=10)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--cohort", choices=("pilot", "main", "defended"), default="pilot")
    parser.add_argument("--validate-only", action="store_true", help="Check data/model/adapter alignment without running CAA")
    args = parser.parse_args()
    print(json.dumps(run_caa_pilot(args.eps, args.steps, args.generations, args.offsprings, args.jobs, args.cohort, args.validate_only), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
