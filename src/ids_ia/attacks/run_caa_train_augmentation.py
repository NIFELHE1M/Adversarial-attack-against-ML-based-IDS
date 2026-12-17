"""Generate constrained CAPGD variants from the training split only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ids_ia.attacks.run_caa_mlp import (
    MLPInputAdapter,
    _decode_rows,
    _encode_frame,
    _known_relation_checks,
    _load_checkpoint,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
TRAIN_CSV = PROJECT_ROOT / "data" / "raw" / "unsw_nb15" / "Training and Testing Sets" / "UNSW_NB15_training-set.csv"
COHORT_FILE = PROJECT_ROOT / "artifacts" / "runs" / "unsw_nb15_phase3_mlp_defense_train_cohort.json"
ADAPTER_FILE = PROJECT_ROOT / "artifacts" / "runs" / "unsw_nb15_phase3_caa_adapter_train.json"
CHECKPOINT = PROJECT_ROOT / "artifacts" / "models" / "unsw_nb15_mlp_baseline.pt"
OUTPUT_NPZ = PROJECT_ROOT / "artifacts" / "runs" / "unsw_nb15_phase3_mlp_defense_train_adv.npz"
OUTPUT_REPORT = PROJECT_ROOT / "reports" / "results" / "unsw_nb15_phase3_mlp_defense_generation.json"


def generate(eps: float = 0.15, steps: int = 10, batch_size: int = 256) -> dict[str, Any]:
    if eps <= 0 or steps <= 0 or batch_size <= 0:
        raise ValueError("eps, steps et batch_size doivent être positifs")
    for path in (TRAIN_CSV, COHORT_FILE, ADAPTER_FILE, CHECKPOINT):
        if not path.is_file():
            raise FileNotFoundError(f"Fichier requis introuvable : {path}")

    # Heavy TabularBench dependencies are deliberately imported only in its Docker image.
    from tabularbench.attacks.capgd.capgd import CAPGD
    from tabularbench.constraints.constraints import Constraints
    from tabularbench.constraints.relation_constraint import Feature
    from tabularbench.models.tab_scaler import TabScaler

    metadata = json.loads(ADAPTER_FILE.read_text(encoding="utf-8"))
    cohort = json.loads(COHORT_FILE.read_text(encoding="utf-8"))
    if metadata.get("cohort") != "train" or not metadata.get("training_only"):
        raise ValueError("L’adaptateur doit explicitement être celui du cohort train")
    if metadata.get("mutable_feature_profile") != "tcp_coherent":
        raise ValueError("Le profil doit être tcp_coherent")
    train = pd.read_csv(TRAIN_CSV, low_memory=False)
    train_fit_indices = np.asarray(metadata["train_fit_indices"], dtype=np.int64)
    selected_indices = np.asarray(cohort["selected_train_row_indices"], dtype=np.int64)
    if not np.array_equal(train_fit_indices, np.asarray(cohort["train_fit_indices"], dtype=np.int64)):
        raise ValueError("Les indices train_fit de l’adaptateur et du manifeste diffèrent")
    selected = train.iloc[selected_indices].reset_index(drop=True)
    if not (selected["label"].to_numpy(dtype=np.int64) == 1).all() or not (selected["proto"].astype(str) == "tcp").all():
        raise ValueError("Le cohort contient des lignes non TCP ou non-attaque")
    X_clean = _encode_frame(selected, metadata)
    expected_scores = np.asarray(cohort["selected_clean_attack_probabilities"], dtype=np.float64)

    X_fit = _encode_frame(train.iloc[train_fit_indices], metadata)
    types = np.asarray([metadata["feature_types"][name] for name in metadata["feature_names"]])
    scaler = TabScaler(num_scaler="min_max", one_hot_encode=True)
    scaler.fit(X_fit, x_type=types)
    lower = np.asarray([metadata["training_bounds"][n][0] for n in metadata["feature_names"]], dtype=np.float32)
    upper = np.asarray([metadata["training_bounds"][n][1] for n in metadata["feature_names"]], dtype=np.float32)
    mutable = np.asarray([n in metadata["mutable_features"] for n in metadata["feature_names"]], dtype=bool)
    constraints = Constraints(
        feature_types=types,
        mutable_features=mutable,
        lower_bounds=lower,
        upper_bounds=upper,
        relation_constraints=[
            Feature("tcprtt") == Feature("synack") + Feature("ackdat"),
            Feature("synack") <= Feature("tcprtt"),
        ],
        feature_names=metadata["feature_names"],
    )
    model = MLPInputAdapter(_load_checkpoint(CHECKPOINT), metadata).eval()
    clean_probabilities = model.original_attack_probability(X_clean)
    if len(expected_scores) != len(clean_probabilities) or not np.allclose(clean_probabilities, expected_scores, rtol=1e-4, atol=1e-5):
        raise RuntimeError("Les scores du MLP ne correspondent pas au manifeste train-only")

    attack = CAPGD(
        constraints=constraints,
        scaler=scaler,
        model=model,
        model_objective=model,
        norm="Linf",
        eps=eps,
        steps=steps,
        n_restarts=1,
        seed=int(cohort.get("seed", 42)),
        loss="ce",
        fix_equality_constraints_end=True,
        fix_equality_constraints_iter=True,
        adaptive_eps=True,
        random_start=True,
        init_start=True,
        best_restart=True,
        verbose=True,
    )
    parts: list[np.ndarray] = []
    labels = torch.ones(len(X_clean), dtype=torch.long)
    for start in range(0, len(X_clean), batch_size):
        stop = min(start + batch_size, len(X_clean))
        print(f"CAPGD train-only: lignes {start + 1}-{stop}/{len(X_clean)}", flush=True)
        adv = attack(torch.as_tensor(X_clean[start:stop]), labels[start:stop])
        parts.append(adv.detach().cpu().numpy().astype(np.float32, copy=False))
    X_adv = np.concatenate(parts, axis=0)
    adv_probabilities = model.original_attack_probability(X_adv)

    changed = np.abs(X_adv - X_clean) > 1e-6
    scaled_delta = np.asarray(scaler.transform(X_adv), dtype=np.float32) - np.asarray(scaler.transform(X_clean), dtype=np.float32)
    scaled_linf = np.max(np.abs(scaled_delta), axis=1)
    in_bounds = ((X_adv >= lower) & (X_adv <= upper)).all(axis=1)
    immutable_unchanged = np.isclose(X_adv[:, ~mutable], X_clean[:, ~mutable], atol=1e-5).all(axis=1)
    integer_indices = [i for i, name in enumerate(metadata["feature_names"]) if metadata["feature_types"][name] == "int"]
    integer_valid = np.isclose(X_adv[:, integer_indices], np.rint(X_adv[:, integer_indices]), atol=1e-5).all(axis=1)
    relation_checks = _known_relation_checks(X_adv, metadata["feature_names"])
    relations_valid = np.logical_and.reduce(list(relation_checks.values()))
    valid = in_bounds & immutable_unchanged & integer_valid & relations_valid & (scaled_linf <= eps + 1e-5)
    usable = valid & changed.any(axis=1)
    evasion = adv_probabilities < float(metadata["threshold_from_validation"])
    valid_evasions = usable & evasion
    decoded = _decode_rows(X_adv, metadata)

    OUTPUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT_NPZ,
        source_train_row_indices=selected_indices,
        X_clean_raw_coded=X_clean,
        X_adversarial_raw_coded=X_adv,
        clean_attack_probability=clean_probabilities,
        adversarial_attack_probability=adv_probabilities,
        scaled_linf=scaled_linf,
        changed=changed.any(axis=1),
        valid=valid,
        usable_for_augmentation=usable,
    )
    result: dict[str, Any] = {
        "dataset": "UNSW-NB15",
        "model": "MLP clean baseline",
        "attack": "CAPGD only (constrained Linf PGD)",
        "scope": "offline tabular training augmentation; no PCAP, live network or official test rows",
        "cohort_count": int(len(X_clean)),
        "train_only_source_indices": True,
        "eps": float(eps),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "valid_rows": int(valid.sum()),
        "changed_rows": int(changed.any(axis=1).sum()),
        "usable_adversarial_rows": int(usable.sum()),
        "evasion_success_count": int(valid_evasions.sum()),
        "valid_rate": float(valid.mean()),
        "valid_evasion_rate_on_usable_rows": float(valid_evasions.sum() / usable.sum()) if usable.any() else 0.0,
        "raw_evasion_rate_including_rejected_candidates": float(evasion.mean()),
        "mean_changed_mutable_features": float(changed[:, mutable].sum(axis=1).mean()),
        "max_scaled_linf_all_candidates_including_rejected": float(scaled_linf.max()) if len(scaled_linf) else 0.0,
        "max_scaled_linf_usable_rows": float(scaled_linf[usable].max()) if usable.any() else 0.0,
        "relation_pass_counts": {name: int(mask.sum()) for name, mask in relation_checks.items()},
        "artifacts": {"augmentation_npz": str(OUTPUT_NPZ.resolve()), "decoded_rows_preview": str((OUTPUT_NPZ.with_name(OUTPUT_NPZ.stem + "_preview.csv")).resolve())},
        "note": "Only valid, changed rows are used by fine-tuning; unsuccessful adversarial examples remain useful as detected hard positives. Aggregate L-infinity over all candidates may exceed eps because invalid candidates are rejected.",
    }
    preview = decoded.copy()
    preview.insert(0, "source_train_row_index", selected_indices)
    preview["clean_attack_probability"] = clean_probabilities
    preview["adversarial_attack_probability"] = adv_probabilities
    preview["usable_for_augmentation"] = usable
    preview.to_csv(OUTPUT_NPZ.with_name(OUTPUT_NPZ.stem + "_preview.csv"), index=False, encoding="utf-8-sig")
    OUTPUT_REPORT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eps", type=float, default=0.15)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    print(json.dumps(generate(args.eps, args.steps, args.batch_size), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
