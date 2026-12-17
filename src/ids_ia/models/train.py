"""Train and evaluate the clean MLP baseline on the prepared data."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ids_ia.models.mlp import IDSMLP


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "unsw_nb15_binary.npz"
MODEL_PATH = PROJECT_ROOT / "artifacts" / "models" / "unsw_nb15_mlp_baseline.pt"
RESULTS_PATH = PROJECT_ROOT / "reports" / "results" / "unsw_nb15_mlp_baseline.json"


def _scores(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    targets: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    with torch.inference_mode():
        for features, labels in loader:
            logits = model(features.to(device, non_blocking=device.type == "cuda"))
            probabilities.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
            targets.append(labels.numpy())
    return np.concatenate(targets), np.concatenate(probabilities)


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
    batch_size: int = 512,
    max_epochs: int = 50,
    patience: int = 5,
    learning_rate: float = 1e-3,
    seed: int = 42,
    minimum_validation_recall: float = 0.95,
) -> dict[str, Any]:
    if not data_path.is_file():
        raise FileNotFoundError(f"Données préparées introuvables : {data_path}; lancer d'abord ids_ia.data.prepare")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with np.load(data_path, allow_pickle=False) as data:
        X_train = torch.from_numpy(data["X_train"].copy())
        y_train = torch.from_numpy(data["y_train"].copy()).long()
        X_validation = torch.from_numpy(data["X_validation"].copy())
        y_validation = torch.from_numpy(data["y_validation"].copy()).long()
        X_test = torch.from_numpy(data["X_test"].copy())
        y_test = torch.from_numpy(data["y_test"].copy()).long()
        input_dim = int(data["X_train"].shape[1])

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=device.type == "cuda",
        num_workers=0,
    )
    validation_loader = DataLoader(
        TensorDataset(X_validation, y_validation),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=device.type == "cuda",
        num_workers=0,
    )
    test_loader = DataLoader(
        TensorDataset(X_test, y_test),
        batch_size=batch_size,
        shuffle=False,
        pin_memory=device.type == "cuda",
        num_workers=0,
    )

    class_counts = torch.bincount(y_train, minlength=2).float()
    class_weights = class_counts.sum() / (2 * class_counts)
    model = IDSMLP(input_dim=input_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    best_validation_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    stale_epochs = 0
    epoch_history: list[dict[str, float]] = []
    start_time = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        loss_total = 0.0
        examples_seen = 0
        for features, labels in train_loader:
            features = features.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
            loss_total += float(loss.detach().cpu()) * len(labels)
            examples_seen += len(labels)

        y_val, p_val = _scores(model, validation_loader, device)
        val_metrics = _metrics(y_val, p_val, 0.5)
        mean_loss = loss_total / max(examples_seen, 1)
        epoch_history.append({
            "epoch": float(epoch),
            "train_loss": float(mean_loss),
            "validation_attack_recall": val_metrics["attack_recall"],
            "validation_attack_f1": val_metrics["attack_f1"],
        })
        print(
            f"Epoch {epoch:02d}/{max_epochs} | loss={mean_loss:.4f} "
            f"| val_recall={val_metrics['attack_recall']:.4f} "
            f"| val_f1={val_metrics['attack_f1']:.4f}",
            flush=True,
        )

        if val_metrics["attack_f1"] > best_validation_f1:
            best_validation_f1 = val_metrics["attack_f1"]
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is None:
        raise RuntimeError("Aucun état de modèle n’a été sélectionné sur validation")
    model.load_state_dict(best_state)
    y_val_np, p_val = _scores(model, validation_loader, device)
    candidate_thresholds = np.unique(p_val)
    eligible_thresholds = [
        float(threshold)
        for threshold in candidate_thresholds
        if recall_score(y_val_np, p_val >= threshold) >= minimum_validation_recall
    ]
    if not eligible_thresholds:
        raise RuntimeError(f"Aucun seuil ne conserve un rappel validation >= {minimum_validation_recall:.3f}")
    selected_threshold = max(eligible_thresholds)

    y_test_np, p_test = _scores(model, test_loader, device)
    elapsed_seconds = time.perf_counter() - start_time

    model_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "input_dim": input_dim,
            "hidden_dims": [128, 64, 32],
            "dropout": 0.2,
            "threshold": selected_threshold,
            "seed": seed,
        },
        model_path,
    )
    result: dict[str, Any] = {
        "dataset": "UNSW-NB15",
        "model": "MLP 128-64-32, ReLU, dropout=0.2, AdamW",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "input_dim": input_dim,
        "best_epoch": best_epoch,
        "epochs_completed": len(epoch_history),
        "class_weights": [float(value) for value in class_weights],
        "training_seconds": elapsed_seconds,
        "validation_selection_metric": "attack F1 at threshold 0.5",
        "threshold_selection": "highest threshold that retains the configured minimum attack recall on validation",
        "minimum_validation_recall": minimum_validation_recall,
        "selected_threshold": selected_threshold,
        "validation_metrics_at_selected_threshold": _metrics(y_val_np, p_val, selected_threshold),
        "test_metrics": _metrics(y_test_np, p_test, selected_threshold),
        "epoch_history": epoch_history,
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
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--minimum-validation-recall", type=float, default=0.95)
    args = parser.parse_args()
    result = train(
        data_path=args.data,
        model_path=args.model,
        results_path=args.results,
        batch_size=args.batch_size,
        max_epochs=args.epochs,
        patience=args.patience,
        learning_rate=args.learning_rate,
        seed=args.seed,
        minimum_validation_recall=args.minimum_validation_recall,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
