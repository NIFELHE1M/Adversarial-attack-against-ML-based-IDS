"""Prepare the official UNSW-NB15 train/test CSVs for binary classification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "unsw_nb15" / "Training and Testing Sets"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"
TARGET_COLUMN = "label"
DROP_COLUMNS = ("id", "attack_cat")
CATEGORICAL_COLUMNS = ("proto", "service", "state")


def _read_partition(path: Path, expected_columns: list[str] | None = None) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset CSV introuvable : {path}")

    frame = pd.read_csv(path, low_memory=False)
    if frame.empty:
        raise ValueError(f"Le CSV est vide : {path}")
    if frame.columns.duplicated().any():
        duplicates = frame.columns[frame.columns.duplicated()].tolist()
        raise ValueError(f"Noms de colonnes dupliqués dans {path.name}: {duplicates}")
    if TARGET_COLUMN not in frame:
        raise ValueError(f"Colonne cible '{TARGET_COLUMN}' absente de {path.name}")
    missing_drop = [name for name in DROP_COLUMNS if name not in frame]
    if missing_drop:
        raise ValueError(f"Colonnes attendues absentes de {path.name}: {missing_drop}")
    missing_cats = [name for name in CATEGORICAL_COLUMNS if name not in frame]
    if missing_cats:
        raise ValueError(f"Colonnes catégorielles attendues absentes de {path.name}: {missing_cats}")
    if expected_columns is not None and list(frame.columns) != expected_columns:
        raise ValueError(f"L’ordre ou le schéma des colonnes diffère dans {path.name}")

    target = pd.to_numeric(frame[TARGET_COLUMN], errors="raise")
    classes = set(target.unique().tolist())
    if not classes.issubset({0, 1}) or classes != {0, 1}:
        raise ValueError(f"La cible doit contenir les deux labels binaires 0/1 dans {path.name}; reçu: {classes}")
    frame[TARGET_COLUMN] = target.astype(np.int64)

    feature_columns = [name for name in frame if name not in (*DROP_COLUMNS, TARGET_COLUMN)]
    numeric_columns = [name for name in feature_columns if name not in CATEGORICAL_COLUMNS]
    for name in numeric_columns:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
    for name in CATEGORICAL_COLUMNS:
        frame[name] = frame[name].astype("string").fillna("__missing__").astype(str)

    if frame[feature_columns].isna().any().any():
        bad = frame[feature_columns].columns[frame[feature_columns].isna().any()].tolist()
        raise ValueError(f"Valeurs manquantes dans les caractéristiques de {path.name}: {bad}")
    numeric_values = frame[numeric_columns].to_numpy(dtype=np.float64, copy=False)
    if not np.isfinite(numeric_values).all():
        raise ValueError(f"Valeurs numériques infinies ou non finies dans {path.name}")
    return frame


def _counts(values: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in values.value_counts().sort_index().items()}


def prepare_dataset(
    train_path: Path = DEFAULT_DATA_DIR / "UNSW_NB15_training-set.csv",
    test_path: Path = DEFAULT_DATA_DIR / "UNSW_NB15_testing-set.csv",
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    model_dir: Path = DEFAULT_MODEL_DIR,
    validation_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit preprocessing on train only and save stratified train/validation/test arrays."""
    if not 0 < validation_size < 1:
        raise ValueError("validation_size doit être compris entre 0 et 1")

    train = _read_partition(train_path)
    test = _read_partition(test_path, expected_columns=list(train.columns))
    feature_columns = [name for name in train if name not in (*DROP_COLUMNS, TARGET_COLUMN)]
    numeric_columns = [name for name in feature_columns if name not in CATEGORICAL_COLUMNS]

    x_train_all = train[feature_columns]
    y_train_all = train[TARGET_COLUMN]
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_train_all,
        y_train_all,
        test_size=validation_size,
        random_state=random_state,
        stratify=y_train_all,
    )
    x_test = test[feature_columns]
    y_test = test[TARGET_COLUMN]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_columns),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
                list(CATEGORICAL_COLUMNS),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    X_train = preprocessor.fit_transform(x_train).astype(np.float32, copy=False)
    X_validation = preprocessor.transform(x_validation).astype(np.float32, copy=False)
    X_test = preprocessor.transform(x_test).astype(np.float32, copy=False)
    feature_names = preprocessor.get_feature_names_out().astype(str)

    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    arrays_path = output_dir / "unsw_nb15_binary.npz"
    preprocessor_path = model_dir / "unsw_nb15_preprocessor.joblib"
    manifest_path = output_dir / "unsw_nb15_binary_manifest.json"

    np.savez_compressed(
        arrays_path,
        X_train=X_train,
        y_train=y_train.to_numpy(dtype=np.int64),
        X_validation=X_validation,
        y_validation=y_validation.to_numpy(dtype=np.int64),
        X_test=X_test,
        y_test=y_test.to_numpy(dtype=np.int64),
        feature_names=feature_names,
    )
    joblib.dump(preprocessor, preprocessor_path)

    unseen_categories: dict[str, dict[str, int]] = {}
    for name in CATEGORICAL_COLUMNS:
        train_values = set(x_train[name].astype(str).unique())
        test_counts = x_test[name].astype(str).value_counts()
        unseen_categories[name] = {
            str(value): int(count)
            for value, count in test_counts.items()
            if value not in train_values
        }

    manifest: dict[str, Any] = {
        "dataset": "UNSW-NB15",
        "task": "binary classification; label 0=normal, 1=attack",
        "source_files": {
            "train": str(train_path.resolve()),
            "test": str(test_path.resolve()),
        },
        "target_column": TARGET_COLUMN,
        "dropped_columns": list(DROP_COLUMNS),
        "categorical_columns": list(CATEGORICAL_COLUMNS),
        "numeric_columns": numeric_columns,
        "feature_count_after_encoding": int(len(feature_names)),
        "split_sizes": {
            "train": int(len(y_train)),
            "validation": int(len(y_validation)),
            "test": int(len(y_test)),
        },
        "class_counts": {
            "train": _counts(y_train),
            "validation": _counts(y_validation),
            "test": _counts(y_test),
        },
        "test_categories_unseen_during_fit": unseen_categories,
        "preprocessing": "StandardScaler numeric + one-hot categorical; fitted on train split only; unknown categories ignored",
        "validation_fraction": validation_size,
        "random_state": random_state,
        "arrays_file": str(arrays_path.resolve()),
        "preprocessor_file": str(preprocessor_path.resolve()),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DEFAULT_DATA_DIR / "UNSW_NB15_training-set.csv")
    parser.add_argument("--test", type=Path, default=DEFAULT_DATA_DIR / "UNSW_NB15_testing-set.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = prepare_dataset(
        train_path=args.train,
        test_path=args.test,
        output_dir=args.output_dir,
        model_dir=args.model_dir,
        validation_size=args.validation_size,
        random_state=args.seed,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
