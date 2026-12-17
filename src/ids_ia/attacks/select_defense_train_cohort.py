"""Select training-only TCP attacks for adversarial augmentation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ids_ia.attacks.cohort_utils import DATA_PATH, MODEL_DIR, RESULTS_DIR, TRAIN_CSV, _mlp_probabilities


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_FILE = PROJECT_ROOT / "artifacts" / "runs" / "unsw_nb15_phase3_mlp_defense_train_cohort.json"
DROP_COLUMNS = {"id", "attack_cat", "label"}
MUTABLE_TCP_FEATURES = {"swin", "dwin", "sttl", "dttl", "synack", "ackdat", "tcprtt"}


def _stratified_sample(
    positions: np.ndarray,
    categories: np.ndarray,
    max_samples: int,
    seed: int,
) -> np.ndarray:
    if len(positions) <= max_samples:
        return np.sort(positions)
    rng = np.random.default_rng(seed)
    labels = categories[positions].astype(str)
    unique, counts = np.unique(labels, return_counts=True)
    exact = max_samples * counts / counts.sum()
    quotas = np.floor(exact).astype(int)
    if max_samples >= len(unique):
        quotas = np.maximum(quotas, 1)
    while quotas.sum() > max_samples:
        eligible = np.flatnonzero(quotas > 1)
        if not len(eligible):
            eligible = np.flatnonzero(quotas > 0)
        quotas[eligible[np.argmin(exact[eligible] - quotas[eligible])]] -= 1
    order = np.argsort(-(exact - np.floor(exact)))
    for index in order:
        if quotas.sum() >= max_samples:
            break
        if quotas[index] < counts[index]:
            quotas[index] += 1
    selected: list[np.ndarray] = []
    for category, quota in zip(unique, quotas):
        group = positions[labels == category]
        if quota:
            selected.append(rng.choice(group, size=int(quota), replace=False))
    return np.sort(np.concatenate(selected)).astype(np.int64, copy=False)


def select_train_cohort(max_samples: int = 3000, seed: int = 42) -> dict[str, Any]:
    baseline_path = RESULTS_DIR / "unsw_nb15_mlp_baseline.json"
    if not DATA_PATH.is_file() or not TRAIN_CSV.is_file() or not baseline_path.is_file():
        raise FileNotFoundError("Le NPZ préparé, le CSV train ou le rapport MLP sont introuvables")
    if max_samples <= 0:
        raise ValueError("max_samples doit être strictement positif")

    train = pd.read_csv(TRAIN_CSV, low_memory=False)
    fit_indices, _ = train_test_split(
        np.arange(len(train)),
        test_size=0.2,
        random_state=42,
        stratify=train["label"].to_numpy(),
    )
    fit_frame = train.iloc[fit_indices].reset_index(drop=True)
    with np.load(DATA_PATH, allow_pickle=False) as data:
        X_train = data["X_train"]
        y_train = data["y_train"].astype(np.int64)
    if len(fit_indices) != len(X_train) or not np.array_equal(fit_frame["label"].to_numpy(), y_train):
        raise RuntimeError("Le split train_fit recalculé ne correspond pas au NPZ préparé")

    threshold = float(json.loads(baseline_path.read_text(encoding="utf-8"))["selected_threshold"])
    probabilities = _mlp_probabilities(X_train)
    eligible = (
        (y_train == 1)
        & (probabilities >= threshold)
        & (fit_frame["proto"].astype(str).to_numpy() == "tcp")
    )
    candidates = np.flatnonzero(eligible)
    if not len(candidates):
        raise ValueError("Aucune attaque TCP du train_fit n’est détectée par le MLP")

    categories = fit_frame["attack_cat"].astype(str).to_numpy()
    selected_positions = _stratified_sample(candidates, categories, max_samples, seed)
    selected_train_indices = fit_indices[selected_positions]
    selected_categories = pd.Series(categories[selected_positions]).value_counts().sort_index()
    feature_names = [name for name in train.columns if name not in DROP_COLUMNS]
    tcp_train = fit_frame.loc[fit_frame["proto"].astype(str) == "tcp"]
    result: dict[str, Any] = {
        "dataset": "UNSW-NB15",
        "cohort": "phase3_mlp_defense_train_tcp_attacks",
        "purpose": "training-only adversarial augmentation; no validation or official test rows are used",
        "source_train_csv": "data/raw/unsw_nb15/Training and Testing Sets/UNSW_NB15_training-set.csv",
        "source_row_index_convention": "zero-based data row index, excluding the CSV header",
        "seed": seed,
        "threshold_from_validation": threshold,
        "eligible_detected_tcp_train_attacks": int(len(candidates)),
        "selected_count": int(len(selected_positions)),
        "max_samples": int(max_samples),
        "attack_category_counts": {str(name): int(count) for name, count in selected_categories.items()},
        "selected_train_row_indices": selected_train_indices.tolist(),
        "selected_train_fit_positions": selected_positions.tolist(),
        "selected_clean_attack_probabilities": probabilities[selected_positions].astype(float).tolist(),
        "train_fit_indices": fit_indices.tolist(),
        "tcp_training_bounds": {
            name: [float(tcp_train[name].min()), float(tcp_train[name].max())]
            for name in sorted(MUTABLE_TCP_FEATURES)
        },
        "mutable_features": sorted(MUTABLE_TCP_FEATURES),
        "note": "Selected only from the 80% training split. The validation partition and official test are excluded from augmentation.",
        "output_file": str(OUTPUT_FILE.resolve()),
    }
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-samples", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = select_train_cohort(args.max_samples, args.seed)
    print(json.dumps({key: result[key] for key in (
        "cohort", "threshold_from_validation", "eligible_detected_tcp_train_attacks",
        "selected_count", "attack_category_counts", "output_file",
    )}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
