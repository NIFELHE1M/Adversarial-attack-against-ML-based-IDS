"""Train the CPU Random Forest reference model and report IDS metrics."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "unsw_nb15_binary.npz"
MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "unsw_nb15_random_forest.joblib"
RESULTS_PATH = PROJECT_ROOT / "reports" / "results" / "unsw_nb15_random_forest.json"


def _metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "attack_precision": float(precision_score(y_true, predictions, zero_division=0)),
        "attack_recall": float(recall_score(y_true, predictions, zero_division=0)),
        "attack_f1": float(f1_score(y_true, predictions, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    results_path: Path = RESULTS_PATH,
    n_estimators: int = 100,
    n_jobs: int = 6,
    seed: int = 42,
    minimum_validation_recall: float = 0.95,
) -> dict[str, Any]:
    if not data_path.is_file():
        raise FileNotFoundError(f"Données préparées introuvables : {data_path}; lancer d'abord ids_ia.data.prepare")
    with np.load(data_path, allow_pickle=False) as data:
        X_train, y_train = data["X_train"], data["y_train"]
        X_validation, y_validation = data["X_validation"], data["y_validation"]
        X_test, y_test = data["X_test"], data["y_test"]
        feature_count = int(X_train.shape[1])

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight="balanced_subsample",
        n_jobs=n_jobs,
        random_state=seed,
        max_features="sqrt",
        min_samples_leaf=1,
    )
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    training_seconds = time.perf_counter() - start_time
    validation_probabilities = model.predict_proba(X_validation)[:, 1]
    candidate_thresholds = np.unique(validation_probabilities)
    eligible = [
        float(threshold)
        for threshold in candidate_thresholds
        if recall_score(y_validation, validation_probabilities >= threshold) >= minimum_validation_recall
    ]
    if not eligible:
        raise RuntimeError(f"Aucun seuil ne conserve un rappel validation >= {minimum_validation_recall:.3f}")
    selected_threshold = max(eligible)

    test_probabilities = model.predict_proba(X_test)[:, 1]

    model_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    result: dict[str, Any] = {
        "dataset": "UNSW-NB15",
        "model": "RandomForestClassifier",
        "parameters": {
            "n_estimators": n_estimators,
            "class_weight": "balanced_subsample",
            "max_features": "sqrt",
            "min_samples_leaf": 1,
            "n_jobs": n_jobs,
            "seed": seed,
            "minimum_validation_recall": minimum_validation_recall,
        },
        "input_dim": feature_count,
        "training_seconds": training_seconds,
        "validation_metrics": _metrics(y_validation, validation_probabilities, selected_threshold),
        "test_metrics": _metrics(y_test, test_probabilities, selected_threshold),
        "threshold_selection": "highest threshold that retains the configured minimum attack recall on validation",
        "model_file": str(model_path.resolve()),
        "data_file": str(data_path.resolve()),
    }
    results_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--results", type=Path, default=RESULTS_PATH)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--minimum-validation-recall", type=float, default=0.95)
    args = parser.parse_args()
    result = train(
        data_path=args.data,
        model_path=args.model,
        results_path=args.results,
        n_estimators=args.trees,
        n_jobs=args.jobs,
        seed=args.seed,
        minimum_validation_recall=args.minimum_validation_recall,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
