"""Export the fitted IDS preprocessing metadata for the isolated CAA runtime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[3]
TRAIN_CSV = PROJECT_ROOT / "data" / "raw" / "unsw_nb15" / "Training and Testing Sets" / "UNSW_NB15_training-set.csv"
TEST_CSV = PROJECT_ROOT / "data" / "raw" / "unsw_nb15" / "Training and Testing Sets" / "UNSW_NB15_testing-set.csv"
PREPROCESSOR = PROJECT_ROOT / "artifacts" / "models" / "unsw_nb15_preprocessor.joblib"
BASELINE_REPORT = PROJECT_ROOT / "reports" / "results" / "unsw_nb15_mlp_baseline.json"
PILOT_FILE = PROJECT_ROOT / "artifacts" / "runs" / "unsw_nb15_phase2_shared_pilot.json"
MAIN_COHORT_FILE = PROJECT_ROOT / "artifacts" / "runs" / "unsw_nb15_phase2_mlp_main_cohort.json"
DEFENSE_TRAIN_COHORT_FILE = PROJECT_ROOT / "artifacts" / "runs" / "unsw_nb15_phase3_mlp_defense_train_cohort.json"
DEFENDED_TEST_COHORT_FILE = PROJECT_ROOT / "artifacts" / "runs" / "unsw_nb15_phase3_mlp_defense_test_cohort.json"
DEFENDED_REPORT = PROJECT_ROOT / "reports" / "results" / "unsw_nb15_mlp_adversarial_training.json"
OUTPUT_FILE = PROJECT_ROOT / "artifacts" / "runs" / "unsw_nb15_phase2_caa_adapter.json"
DROP_COLUMNS = {"id", "attack_cat", "label"}
MUTABLE_PROFILES = ("tcp_windows", "tcp_header", "tcp_coherent", "relaxed_numeric")


def export_adapter(
    output_path: Path = OUTPUT_FILE,
    mutable_profile: str = "tcp_windows",
    cohort: str = "pilot",
    model_report_path: Path | None = None,
) -> dict[str, Any]:
    if mutable_profile not in MUTABLE_PROFILES:
        raise ValueError(f"Profil inconnu : {mutable_profile}; choix : {MUTABLE_PROFILES}")
    if cohort not in {"pilot", "main", "train", "defended"}:
        raise ValueError("cohort doit valoir 'pilot', 'main', 'train' ou 'defended'")
    cohort_file = {
        "pilot": PILOT_FILE,
        "main": MAIN_COHORT_FILE,
        "train": DEFENSE_TRAIN_COHORT_FILE,
        "defended": DEFENDED_TEST_COHORT_FILE,
    }[cohort]
    report_file = model_report_path or (DEFENDED_REPORT if cohort == "defended" else BASELINE_REPORT)
    required_files = (TRAIN_CSV, PREPROCESSOR, report_file, cohort_file)
    if cohort != "train":
        required_files += (TEST_CSV,)
    for required in required_files:
        if not required.is_file():
            raise FileNotFoundError(f"Fichier requis introuvable : {required}")

    train = pd.read_csv(TRAIN_CSV, low_memory=False)
    test = pd.read_csv(TEST_CSV, low_memory=False) if cohort != "train" else None
    train_fit_indices, _ = train_test_split(
        np.arange(len(train)),
        test_size=0.2,
        random_state=42,
        stratify=train["label"].to_numpy(),
    )
    train_fit = train.iloc[train_fit_indices]
    feature_names = [name for name in train.columns if name not in DROP_COLUMNS]
    categorical_columns = ["proto", "service", "state"]
    numeric_columns = [name for name in feature_names if name not in categorical_columns]
    if mutable_profile == "tcp_windows":
        mutable_features = {"swin", "dwin"}
    elif mutable_profile == "tcp_header":
        mutable_features = {"swin", "dwin", "sttl", "dttl"}
    elif mutable_profile == "tcp_coherent":
        # Add the handshake timing triplet as a group. CAA repairs tcprtt from
        # synack + ackdat so this known arithmetic relation remains explicit.
        mutable_features = {
            "swin", "dwin", "sttl", "dttl", "synack", "ackdat", "tcprtt"
        }
    else:
        mutable_features = set(numeric_columns)

    preprocessor = joblib.load(PREPROCESSOR)
    numeric_scaler = preprocessor.named_transformers_["numeric"]
    categorical_encoder = preprocessor.named_transformers_["categorical"]
    categories = {
        name: [str(value) for value in category_values]
        for name, category_values in zip(categorical_columns, categorical_encoder.categories_)
    }
    category_codes = {
        name: {value: index for index, value in enumerate(values)}
        for name, values in categories.items()
    }

    cohort_data = json.loads(cohort_file.read_text(encoding="utf-8"))
    cohort_indices = cohort_data["selected_train_row_indices"] if cohort == "train" else cohort_data["selected_test_row_indices"]
    selected = train.iloc[cohort_indices] if cohort == "train" else test.iloc[cohort_indices]
    in_bounds = np.ones(len(selected), dtype=bool)
    bounds: dict[str, list[float]] = {}
    feature_types: dict[str, str] = {}
    for name in numeric_columns:
        low, high = float(train_fit[name].min()), float(train_fit[name].max())
        if mutable_profile in {"tcp_windows", "tcp_header", "tcp_coherent"} and name in mutable_features:
            tcp_fit = train_fit.loc[train_fit["proto"].astype(str) == "tcp", name]
            if tcp_fit.empty:
                raise ValueError(f"Aucune ligne TCP d’apprentissage pour borner {name}")
            low, high = float(tcp_fit.min()), float(tcp_fit.max())
        bounds[name] = [low, high]
        feature_types[name] = "real" if pd.api.types.is_float_dtype(train[name].dtype) else "int"
        values = selected[name].to_numpy(dtype=np.float64)
        in_bounds &= (values >= low) & (values <= high)
    for name in categorical_columns:
        values = selected[name].astype(str)
        known = set(categories[name])
        in_bounds &= values.isin(known).to_numpy()
        bounds[name] = [0.0, float(len(categories[name]) - 1)]
        feature_types[name] = "cat"
    if not in_bounds.all():
        rejected = [int(i) for i, accepted in zip(cohort_indices, in_bounds) if not accepted]
        raise ValueError(
            "Le cohort choisi contient des lignes hors des bornes d’apprentissage "
            f"ou des catégories inconnues : {rejected}"
        )
    if not (selected["proto"].astype(str) == "tcp").all():
        raise ValueError("Le cohort TCP doit contenir uniquement des lignes TCP")

    mlp_threshold = float(json.loads(report_file.read_text(encoding="utf-8"))["selected_threshold"])
    payload: dict[str, Any] = {
        "dataset": "UNSW-NB15",
        "model": (
            "MLP adversarially fine-tuned" if cohort == "defended"
            else "MLP baseline (training-only augmentation cohort)" if cohort == "train"
            else "MLP baseline"
        ),
        "cohort": cohort,
        "cohort_name": cohort_data.get("cohort", "shared_pilot"),
        "cohort_indices": [int(value) for value in cohort_indices],
        "feature_names": feature_names,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "numeric_mean": {name: float(value) for name, value in zip(numeric_columns, numeric_scaler.mean_)},
        "numeric_scale": {name: float(value) for name, value in zip(numeric_columns, numeric_scaler.scale_)},
        "categories": categories,
        "category_codes": category_codes,
        "feature_types": feature_types,
        "training_bounds": bounds,
        "mutable_feature_profile": mutable_profile,
        "mutable_features": sorted(mutable_features),
        "mutable_feature_protocols": {name: ["tcp"] for name in sorted(mutable_features)}
            if mutable_profile in {"tcp_windows", "tcp_header", "tcp_coherent"}
            else {"all_numeric_features": ["tcp cohort rows"]},
        "mutable_feature_rationale": (
            "swin/dwin are TCP advertised-window features; pilot rows are restricted to TCP and use TCP-only training bounds. This remains a tabular mutability hypothesis, not packet-level validation."
            if mutable_profile == "tcp_windows"
            else (
                "Exploratory TCP header-feature profile: swin, dwin, sttl, and dttl may vary within TCP-only training bounds and valid integer types; categories and other flow features remain frozen. This is still a feature-space hypothesis; actual endpoint control and packet-level feasibility are not validated."
                if mutable_profile == "tcp_header"
                else "Exploratory relaxed feature-space profile: all 39 numeric columns may vary within training-set bounds and valid numeric types; categories remain frozen. Cross-feature relations are not enforced, so this profile is not evidence of packet-level or flow-level feasibility."
                if mutable_profile == "relaxed_numeric"
                else "TCP-coherent profile: the four tcp_header features plus synack, ackdat, and derived tcprtt may vary within TCP-only training bounds. CAA explicitly repairs tcprtt = synack + ackdat; other features and categories remain frozen. This preserves the audited arithmetic relation but does not establish packet-level or flow-level feasibility."
            )
        ),
        "threshold_from_validation": mlp_threshold,
        "pilot_indices": [int(value) for value in cohort_indices],
        "pilot_seed": int(cohort_data.get("seed", 42)),
        "train_fit_indices": [int(value) for value in train_fit_indices],
        "cohort_source": str(cohort_file.relative_to(PROJECT_ROOT)),
        "source_row_index_field": "selected_train_row_indices" if cohort == "train" else "selected_test_row_indices",
        "training_only": cohort == "train",
        "model_report": str(report_file.relative_to(PROJECT_ROOT)) if report_file.is_relative_to(PROJECT_ROOT) else str(report_file),
        "scaling_note": "CAA's TabScaler is fitted on training rows only; the IDS inference adapter reverses TabScaler and applies the saved sklearn StandardScaler statistics.",
        "network_validity": "not evaluated; table-space experiment only",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    parser.add_argument("--profile", choices=MUTABLE_PROFILES, default="tcp_windows")
    parser.add_argument("--cohort", choices=("pilot", "main", "train", "defended"), default="pilot")
    parser.add_argument("--model-report", type=Path)
    args = parser.parse_args()
    payload = export_adapter(args.output, args.profile, args.cohort, args.model_report)
    print(json.dumps({
        "output_file": str(args.output.resolve()),
        "feature_count": len(payload["feature_names"]),
        "mutable_features": payload["mutable_features"],
        "mutable_feature_profile": payload["mutable_feature_profile"],
        "cohort": payload["cohort"],
        "cohort_count": len(payload["cohort_indices"]),
        "threshold_from_validation": payload["threshold_from_validation"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
