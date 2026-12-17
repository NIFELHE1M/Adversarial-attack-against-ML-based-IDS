"""Select every training-supported TCP test attack correctly detected by the MLP."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ids_ia.attacks.cohort_utils import (
    DATA_PATH,
    RESULTS_DIR,
    TEST_CSV,
    TRAIN_CSV,
    _mlp_probabilities,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_FILE = PROJECT_ROOT / "artifacts" / "runs" / "unsw_nb15_phase2_mlp_main_cohort.json"
DROP_COLUMNS = {"id", "attack_cat", "label"}
CATEGORICAL_COLUMNS = {"proto", "service", "state"}
TCP_HEADER_FEATURES = {"swin", "dwin", "sttl", "dttl"}


def select_main_cohort() -> dict[str, Any]:
    baseline_path = RESULTS_DIR / "unsw_nb15_mlp_baseline.json"
    if not DATA_PATH.is_file() or not TEST_CSV.is_file() or not TRAIN_CSV.is_file() or not baseline_path.is_file():
        raise FileNotFoundError("Le dataset préparé, les CSV bruts ou le rapport MLP sont introuvables")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    threshold = float(baseline["selected_threshold"])
    with np.load(DATA_PATH, allow_pickle=False) as data:
        X_test = data["X_test"]
        y_test = data["y_test"]
    probabilities = _mlp_probabilities(X_test)
    test = pd.read_csv(TEST_CSV, low_memory=False)
    train = pd.read_csv(TRAIN_CSV, low_memory=False)
    fit_indices, _ = train_test_split(
        np.arange(len(train)),
        test_size=0.2,
        random_state=42,
        stratify=train["label"].to_numpy(),
    )
    train_fit = train.iloc[fit_indices]
    tcp_fit = train_fit.loc[train_fit["proto"].astype(str) == "tcp"]
    eligible = (
        (y_test == 1)
        & (probabilities >= threshold)
        & (test["proto"].astype(str).to_numpy() == "tcp")
    )
    feature_names = [name for name in train.columns if name not in DROP_COLUMNS]
    for name in feature_names:
        if name in CATEGORICAL_COLUMNS:
            eligible &= test[name].astype(str).isin(set(train_fit[name].astype(str))).to_numpy()
        else:
            values = pd.to_numeric(test[name], errors="raise").to_numpy(dtype=np.float64)
            support = tcp_fit[name] if name in TCP_HEADER_FEATURES else train_fit[name]
            eligible &= (values >= float(support.min())) & (values <= float(support.max()))
    indices = np.flatnonzero(eligible)
    if len(indices) == 0:
        raise ValueError("Aucune attaque TCP du test n’est éligible pour le MLP")
    categories = test.iloc[indices]["attack_cat"].astype(str).value_counts().sort_index()
    result: dict[str, Any] = {
        "dataset": "UNSW-NB15",
        "cohort": "main_mlp_tcp_detected_attacks",
        "purpose": "census of all true TCP test attacks correctly detected by the clean MLP within training-supported feature values",
        "source_test_csv": "data/raw/unsw_nb15/Training and Testing Sets/UNSW_NB15_testing-set.csv",
        "source_row_index_convention": "zero-based data row index, excluding the CSV header",
        "threshold_from_validation": threshold,
        "selection_rule": "all eligible rows; no sampling and no test-threshold tuning",
        "tcp_header_training_bounds": {
            name: [int(tcp_fit[name].min()), int(tcp_fit[name].max())]
            for name in sorted(TCP_HEADER_FEATURES)
        },
        "selected_count": int(len(indices)),
        "eligible_attack_category_counts": {str(name): int(count) for name, count in categories.items()},
        "selected_test_row_indices": indices.tolist(),
        "selected_clean_attack_probabilities": probabilities[indices].astype(float).tolist(),
        "train_fit_indices": fit_indices.tolist(),
        "note": "Evaluation only. Do not use these test rows for training, threshold selection, or adversarial augmentation.",
        "output_file": str(OUTPUT_FILE.resolve()),
    }
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    result = select_main_cohort()
    summary = {
        "dataset": result["dataset"],
        "cohort": result["cohort"],
        "threshold_from_validation": result["threshold_from_validation"],
        "selected_count": result["selected_count"],
        "eligible_attack_category_counts": result["eligible_attack_category_counts"],
        "output_file": result["output_file"],
        "selection_rule": result["selection_rule"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
