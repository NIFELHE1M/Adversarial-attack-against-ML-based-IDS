"""Create reproducible PNG comparison plots from saved model metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "reports" / "results"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
MODEL_REPORTS = {
    "Random Forest": RESULTS_DIR / "unsw_nb15_random_forest.json",
    "MLP": RESULTS_DIR / "unsw_nb15_mlp_baseline.json",
}


def _read_report(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Rapport introuvable : {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def create_plots() -> list[Path]:
    reports = {name: _read_report(path) for name, path in MODEL_REPORTS.items()}
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    # Test metrics comparison.
    metrics = [
        ("accuracy", "Accuracy"),
        ("attack_precision", "Précision attaque"),
        ("attack_recall", "Rappel attaque"),
        ("attack_f1", "F1 attaque"),
        ("false_positive_rate", "Faux positifs"),
        ("roc_auc", "ROC-AUC"),
    ]
    labels = [label for _, label in metrics]
    x = np.arange(len(metrics))
    width = 0.36
    colors = {"Random Forest": "#2563eb", "MLP": "#e87924"}
    fig, ax = plt.subplots(figsize=(11, 6.2), layout="constrained")
    for index, (model_name, report) in enumerate(reports.items()):
        values = [report["test_metrics"][key] for key, _ in metrics]
        bars = ax.bar(x + (index - 0.5) * width, values, width, label=model_name, color=colors[model_name])
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_title("UNSW-NB15 — résultats sur le test officiel")
    ax.set_ylabel("Score")
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylim(0, 1.13)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    ax.text(
        0.01,
        -0.25,
        "Seuils choisis sur la validation pour conserver ≥95 % de rappel attaque. "
        "Le taux de faux positifs est meilleur lorsqu’il est plus bas.",
        transform=ax.transAxes,
        fontsize=8,
        va="top",
    )
    path = FIGURES_DIR / "unsw_nb15_test_metrics.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(path)

    # Confusion matrices, same color scale for fair visual comparison.
    matrices = []
    max_count = 0
    for report in reports.values():
        values = report["test_metrics"]["confusion_matrix"]
        matrix = np.array([[values["tn"], values["fp"]], [values["fn"], values["tp"]]])
        matrices.append(matrix)
        max_count = max(max_count, int(matrix.max()))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.8), layout="constrained")
    for ax, (model_name, _), matrix in zip(axes, reports.items(), matrices):
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max_count)
        ax.set_title(f"{model_name} — seuil {reports[model_name]['test_metrics']['threshold']:.3f}")
        ax.set_xticks([0, 1], ["Normal", "Attaque"])
        ax.set_yticks([0, 1], ["Normal", "Attaque"])
        ax.set_xlabel("Classe prédite")
        ax.set_ylabel("Classe réelle")
        for row in range(2):
            for col in range(2):
                text_color = "white" if matrix[row, col] > max_count * 0.55 else "#172554"
                ax.text(col, row, f"{matrix[row, col]:,}".replace(",", " "), ha="center", va="center", color=text_color, fontsize=12)
    fig.colorbar(image, ax=axes, shrink=0.82, label="Nombre d’observations")
    fig.suptitle("Matrices de confusion — test officiel UNSW-NB15")
    path = FIGURES_DIR / "unsw_nb15_confusion_matrices.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(path)

    # MLP learning curve.
    history = reports["MLP"].get("epoch_history", [])
    if history:
        epochs = [int(row["epoch"]) for row in history]
        losses = [row["train_loss"] for row in history]
        val_f1 = [row["validation_attack_f1"] for row in history]
        best_epoch = int(reports["MLP"].get("best_epoch", 0))
        fig, ax_loss = plt.subplots(figsize=(8.5, 5.2), layout="constrained")
        ax_f1 = ax_loss.twinx()
        loss_line = ax_loss.plot(epochs, losses, color="#2563eb", marker="o", label="Loss train")
        f1_line = ax_f1.plot(epochs, val_f1, color="#e87924", marker="s", label="F1 validation")
        ax_loss.axvline(best_epoch, color="#64748b", linestyle="--", linewidth=1, label=f"Meilleure époque {best_epoch}")
        ax_loss.set_xlabel("Époque")
        ax_loss.set_ylabel("Loss train", color="#2563eb")
        ax_f1.set_ylabel("F1 attaque validation", color="#e87924")
        ax_loss.set_title("Apprentissage du MLP")
        ax_loss.grid(alpha=0.25)
        lines = loss_line + f1_line + [line for line in ax_loss.lines if line.get_linestyle() == "--"]
        ax_loss.legend(lines, [line.get_label() for line in lines], frameon=False, loc="best")
        path = FIGURES_DIR / "unsw_nb15_mlp_training.png"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        outputs.append(path)

    return outputs


def main() -> None:
    for path in create_plots():
        print(path.resolve())


if __name__ == "__main__":
    main()
