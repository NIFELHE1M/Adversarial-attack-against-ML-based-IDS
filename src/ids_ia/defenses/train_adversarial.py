"""Fine-tune the baseline MLP with cached, training-only adversarial rows."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ids_ia.attacks.run_caa_mlp import _load_checkpoint
from ids_ia.models.mlp import IDSMLP


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "unsw_nb15_binary.npz"
PREPROCESSOR_PATH = PROJECT_ROOT / "artifacts" / "models" / "unsw_nb15_preprocessor.joblib"
BASELINE_PATH = PROJECT_ROOT / "artifacts" / "models" / "unsw_nb15_mlp_baseline.pt"
AUGMENTATION_PATH = PROJECT_ROOT / "artifacts" / "runs" / "unsw_nb15_phase3_mlp_defense_train_adv.npz"
AUGMENTATION_REPORT = PROJECT_ROOT / "reports" / "results" / "unsw_nb15_phase3_mlp_defense_generation.json"
MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "unsw_nb15_mlp_adversarial.pt"
RESULT_PATH = PROJECT_ROOT / "reports" / "results" / "unsw_nb15_mlp_adversarial_training.json"


def _metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "attack_precision": float(precision_score(y, pred, zero_division=0)),
        "attack_recall": float(recall_score(y, pred, zero_division=0)),
        "attack_f1": float(f1_score(y, pred, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "roc_auc": float(roc_auc_score(y, p)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _probabilities(model: nn.Module, X: torch.Tensor, batch_size: int, device: torch.device) -> np.ndarray:
    model.eval()
    values: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            logits = model(X[start:start + batch_size].to(device, non_blocking=device.type == "cuda"))
            values.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(values) if values else np.empty(0, dtype=np.float32)


def train(
    batch_size: int = 512,
    epochs: int = 8,
    patience: int = 3,
    learning_rate: float = 1e-4,
    adv_repeat: int = 4,
    minimum_validation_recall: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    required = (DATA_PATH, PREPROCESSOR_PATH, BASELINE_PATH, AUGMENTATION_PATH, AUGMENTATION_REPORT)
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Fichier requis introuvable : {path}")
    if min(batch_size, epochs, patience, adv_repeat) <= 0 or learning_rate <= 0:
        raise ValueError("Les paramètres d’entraînement doivent être strictement positifs")

    import joblib

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(DATA_PATH, allow_pickle=False) as data:
        X_train = torch.from_numpy(data["X_train"].copy()).float()
        y_train = torch.from_numpy(data["y_train"].copy()).long()
        X_val = torch.from_numpy(data["X_validation"].copy()).float()
        y_val_np = data["y_validation"].astype(np.int64)
        input_dim = int(data["X_train"].shape[1])

    generation = json.loads(AUGMENTATION_REPORT.read_text(encoding="utf-8"))
    if not generation.get("train_only_source_indices"):
        raise ValueError("Le rapport ne certifie pas une source exclusivement train")
    with np.load(AUGMENTATION_PATH, allow_pickle=False) as adv_data:
        mask = adv_data["usable_for_augmentation"].astype(bool)
        raw_adv = adv_data["X_adversarial_raw_coded"][mask].copy()
        source_rows = adv_data["source_train_row_indices"][mask].copy()
    if not len(raw_adv):
        raise RuntimeError("Aucune ligne adverse valide et modifiée à ajouter")

    # Reproduce the saved StandardScaler + one-hot transform from the same baseline metadata.
    metadata_checkpoint = _load_checkpoint(BASELINE_PATH)
    metadata = json.loads((PROJECT_ROOT / "artifacts" / "runs" / "unsw_nb15_phase3_caa_adapter_train.json").read_text(encoding="utf-8"))
    from ids_ia.attacks.run_caa_mlp import MLPInputAdapter
    adapter = MLPInputAdapter(metadata_checkpoint, metadata)
    with torch.inference_mode():
        X_adv = adapter._build_model_input(torch.as_tensor(raw_adv, dtype=torch.float32)).cpu()
    y_adv = torch.ones(len(X_adv), dtype=torch.long)

    X_augmented = torch.cat([X_train, X_adv.repeat((adv_repeat, 1))], dim=0)
    y_augmented = torch.cat([y_train, y_adv.repeat(adv_repeat)], dim=0)
    train_loader = DataLoader(
        TensorDataset(X_augmented, y_augmented), batch_size=batch_size, shuffle=True,
        pin_memory=device.type == "cuda", num_workers=0,
    )
    val_loader = DataLoader(TensorDataset(X_val, torch.from_numpy(y_val_np).long()), batch_size=4096, shuffle=False)

    model = IDSMLP(input_dim=input_dim, dropout=float(metadata_checkpoint["dropout"]))
    model.load_state_dict(metadata_checkpoint["model_state_dict"])
    model.to(device)
    counts = torch.bincount(y_train, minlength=2).float()
    class_weights = counts.sum() / (2 * counts)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    best_f1 = -1.0
    best_state = None
    best_epoch = 0
    stale = 0
    history: list[dict[str, float]] = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for features, labels in train_loader:
            features = features.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu()) * len(labels)
            seen += len(labels)
        p_val = _probabilities(model, X_val, 4096, device)
        val_at_half = _metrics(y_val_np, p_val, 0.5)
        history.append({"epoch": float(epoch), "train_loss": total_loss / max(seen, 1), "validation_attack_recall_at_0_5": val_at_half["attack_recall"], "validation_attack_f1_at_0_5": val_at_half["attack_f1"]})
        print(f"Epoch {epoch:02d}/{epochs} | loss={total_loss / max(seen, 1):.4f} | val_recall={val_at_half['attack_recall']:.4f} | val_f1={val_at_half['attack_f1']:.4f}", flush=True)
        if val_at_half["attack_f1"] > best_f1:
            best_f1 = val_at_half["attack_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("Aucun état défendu sélectionné")

    model.load_state_dict(best_state)
    p_val = _probabilities(model, X_val, 4096, device)
    eligible = [float(t) for t in np.unique(p_val) if recall_score(y_val_np, p_val >= t) >= minimum_validation_recall]
    if not eligible:
        raise RuntimeError(f"Aucun seuil ne maintient le rappel validation à {minimum_validation_recall:.3f}")
    threshold = max(eligible)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": best_state, "input_dim": input_dim, "hidden_dims": [128, 64, 32], "dropout": float(metadata_checkpoint["dropout"]), "threshold": threshold, "seed": seed, "initial_checkpoint": str(BASELINE_PATH.resolve()), "training_method": "training-only constrained adversarial augmentation fine-tuning"}, MODEL_PATH)
    result: dict[str, Any] = {
        "dataset": "UNSW-NB15",
        "model": "MLP 128-64-32, adversarially fine-tuned from clean baseline",
        "method": "clean train split plus cached CAPGD valid changed train-only rows",
        "scope": "official test partition was not used for training or model selection",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "initial_checkpoint": str(BASELINE_PATH.resolve()),
        "selected_checkpoint": str(MODEL_PATH.resolve()),
        "clean_train_rows": int(len(X_train)),
        "valid_adversarial_rows": int(len(X_adv)),
        "adversarial_repeat": adv_repeat,
        "adversarial_train_row_indices_sha256": __import__("hashlib").sha256(source_rows.tobytes()).hexdigest(),
        "augmented_training_rows_per_epoch": int(len(X_augmented)),
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "training_seconds": time.perf_counter() - started,
        "selection_metric": "clean validation attack F1 at 0.5; early stopping",
        "threshold_selection": "highest validation threshold retaining configured minimum attack recall",
        "minimum_validation_recall": minimum_validation_recall,
        "selected_threshold": threshold,
        "validation_metrics_at_selected_threshold": _metrics(y_val_np, p_val, threshold),
        "epoch_history": history,
        "test_metrics": None,
        "test_metrics_note": "Reserved for the final independent evaluation after this checkpoint is frozen.",
    }
    RESULT_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--adv-repeat", type=int, default=4)
    parser.add_argument("--minimum-validation-recall", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(train(args.batch_size, args.epochs, args.patience, args.learning_rate, args.adv_repeat, args.minimum_validation_recall, args.seed), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
