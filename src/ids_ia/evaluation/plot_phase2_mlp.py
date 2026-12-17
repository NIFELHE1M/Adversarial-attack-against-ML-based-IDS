"""Plot the full-cohort MLP evasion report and row-level CSV."""

from __future__ import annotations

import json
import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "reports" / "results"
FIGURES_ROOT = PROJECT_ROOT / "reports" / "figures" / "phase2_mlp"


def _read_inputs(profile: str) -> tuple[dict[str, Any], pd.DataFrame]:
    stem = f"unsw_nb15_phase2_mlp_caa_main_{profile}"
    report_path = RESULTS_DIR / f"{stem}.json"
    rows_path = PROJECT_ROOT / "artifacts" / "runs" / f"{stem}_rows.csv"
    if not report_path.is_file() or not rows_path.is_file():
        raise FileNotFoundError("Lancez d’abord l’évaluation principale MLP pour créer le rapport et le CSV")
    return (
        json.loads(report_path.read_text(encoding="utf-8")),
        pd.read_csv(rows_path, low_memory=False),
    )


def _matrix(confusion: dict[str, int]) -> np.ndarray:
    return np.asarray([[confusion["tn"], confusion["fp"]], [confusion["fn"], confusion["tp"]]])


def create_plots(profile: str = "tcp_header") -> list[Path]:
    report, rows = _read_inputs(profile)
    figures_dir = FIGURES_ROOT if profile == "tcp_header" else FIGURES_ROOT / profile
    figures_dir.mkdir(parents=True, exist_ok=True)
    filename_prefix = "" if profile == "tcp_header" else f"{profile}_"
    outputs: list[Path] = []

    # Full-test clean baseline against the same test after the targeted evasion cohort.
    context = report["full_test_context"]
    clean_matrix = _matrix(context["clean_test_metrics"])
    attacked_matrix = _matrix(context["attacked_test_metrics"])
    vmax = max(int(clean_matrix.max()), int(attacked_matrix.max()))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    for ax, matrix, title in zip(
        axes,
        (clean_matrix, attacked_matrix),
        ("Test propre", "Test après attaque MLP"),
    ):
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=vmax)
        ax.set_title(title)
        ax.set_xticks([0, 1], ["Normal", "Attaque"])
        ax.set_yticks([0, 1], ["Normal", "Attaque"])
        ax.set_xlabel("Prédiction")
        ax.set_ylabel("Classe réelle")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{matrix[i, j]:,}".replace(",", " "), ha="center", va="center", color="#172554")
    fig.colorbar(image, ax=axes, shrink=0.82, label="Observations")
    fig.suptitle("UNSW-NB15 — matrice sur le test complet")
    path = figures_dir / f"mlp_{filename_prefix}full_test_confusion.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(path)

    # Success rates by the dataset's attack category.
    category_metrics = report["metrics_by_attack_category"]
    categories = list(category_metrics)
    rates = [category_metrics[name]["evasion_rate"] for name in categories]
    counts = [category_metrics[name]["count"] for name in categories]
    order = np.argsort(rates)
    fig, ax = plt.subplots(figsize=(10, max(5, len(categories) * 0.42)), layout="constrained")
    bars = ax.barh(np.asarray(categories)[order], np.asarray(rates)[order], color="#d97706")
    ax.bar_label(bars, labels=[f"{rates[i]:.1%} (n={counts[i]})" for i in order], padding=3, fontsize=8)
    ax.set_xlim(0, min(1.15, max(rates, default=0.0) + 0.2))
    ax.set_xlabel("Taux d’évasion sur les attaques correctement détectées")
    ax.set_title("Évasions MLP par catégorie d’attaque")
    ax.grid(axis="x", alpha=0.25)
    path = figures_dir / f"mlp_{filename_prefix}evasion_by_attack_category.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(path)

    # Score distributions and the fixed threshold.
    threshold = float(report["metrics"]["threshold"])
    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    ax.hist(rows["clean_attack_probability"], bins=45, alpha=0.6, label="Avant attaque", color="#2563eb")
    ax.hist(rows["adversarial_attack_probability"], bins=45, alpha=0.65, label="Après attaque", color="#dc6b19")
    ax.axvline(threshold, color="#111827", linestyle="--", label=f"Seuil validation = {threshold:.3f}")
    ax.set_xlabel("Probabilité prédite : classe attaque")
    ax.set_ylabel("Nombre de lignes")
    ax.set_title("Scores du MLP sur le cohort TCP attaqué")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    path = figures_dir / f"mlp_{filename_prefix}attack_score_distribution.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(path)

    # Which mutable fields changed, and by how much.
    changes = report["perturbation_summary"]["changed_feature_counts"]
    features = sorted(changes, key=changes.get, reverse=True)[:12]
    display_names = {
        "sttl": "TTL src.",
        "dttl": "TTL dest.",
        "swin": "Fenêtre src.",
        "dwin": "Fenêtre dest.",
        "synack": "SYN–ACK",
        "ackdat": "ACK–données",
        "tcprtt": "Temps aller-retour",
    }
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), layout="constrained")
    if features:
        counts_changed = [changes[name] for name in features]
        feature_labels = [display_names.get(name, name) for name in features]
        bars = axes[0].barh(feature_labels, counts_changed, color="#0f766e")
        axes[0].bar_label(bars, labels=[f"{value:,}".replace(",", " ") for value in counts_changed],
                          padding=2, fontsize=7)
        axes[0].invert_yaxis()
        axes[0].set_xlim(0, max(counts_changed, default=0) * 1.15)
        axes[0].set_xlabel("Lignes où le champ a changé")
        axes[0].set_title("Fréquence des changements")
        delta_columns = [f"delta_{name}" for name in report["mutable_features"] if f"delta_{name}" in rows]
        if delta_columns:
            deltas = rows[delta_columns].fillna(0).to_numpy(dtype=float)
            # Match the evaluator's 1e-6 changed-value tolerance; raw float != 0
            # counted projection round-off as changes in the old histogram.
            l0 = (np.abs(deltas) > 1e-6).sum(axis=1)
            l0_counts = np.bincount(l0, minlength=len(delta_columns) + 1)
            bars = axes[1].bar(np.arange(len(l0_counts)), l0_counts, color="#6D55C7", alpha=0.9)
            axes[1].bar_label(bars, labels=[f"{int(v):,}".replace(",", " ") if v else "" for v in l0_counts],
                              padding=2, fontsize=7)
            axes[1].set_xticks(np.arange(len(l0_counts)))
        else:
            axes[1].text(0.5, 0.5, "Aucun delta exporté", ha="center", va="center")
        axes[1].set_title("Champs réellement modifiés par ligne")
        axes[1].set_xlabel("Nombre de champs modifiés")
        axes[1].set_ylabel("Nombre de lignes")
    else:
        axes[0].text(0.5, 0.5, "Aucune variable modifiée", ha="center", va="center")
        axes[1].axis("off")
    fig.suptitle("Perturbations observées sur la cohorte de travail")
    path = figures_dir / f"mlp_{filename_prefix}perturbations.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(path)

    # One-page summary: cohort evasion rate, validity controls, and full-test metrics.
    metrics = report["metrics"]
    cohort_size = int(metrics["sample_count"])
    valid_evasions = int(metrics["valid_evasion_success_count"])
    still_detected = cohort_size - valid_evasions
    target_rate = float(report["target_evasion_rate"])
    validity = report["metrics"]["constraint_satisfaction_rate"]
    relation_passes = report["known_arithmetic_relation_checks"]["joint"]["adversarial_pass_count"]
    max_linf = report["perturbation_summary"]["max_linf_after_tab_scaler"]
    eps = report["parameters"]["eps"]
    changed_mean = report["perturbation_summary"]["changed_features_by_row_mean_among_changed_rows"]
    mutable_count = len(report["mutable_features"])

    fig = plt.figure(figsize=(14, 8), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(0.9, 1.55))
    cohort_ax = fig.add_subplot(grid[0, 0])
    cards_ax = fig.add_subplot(grid[0, 1])
    metrics_ax = fig.add_subplot(grid[1, :])

    cohort_ax.barh([0], [valid_evasions], color="#d97706", label="Évasion valide")
    cohort_ax.barh([0], [still_detected], left=[valid_evasions], color="#2563eb", label="Encore détectée")
    cohort_ax.axvline(cohort_size * target_rate, color="#111827", linestyle="--",
                      linewidth=1.5, label=f"Repère cible ≈ {target_rate:.0%}")
    cohort_ax.set_xlim(0, cohort_size)
    cohort_ax.set_yticks([])
    cohort_ax.set_xlabel("Attaques du cohort")
    cohort_ax.set_title(f"Cohort TCP : {cohort_size:,} attaques".replace(",", " "))
    cohort_ax.text(valid_evasions / 2, 0, f"{valid_evasions:,}\n{valid_evasions / cohort_size:.2%}".replace(",", " "),
                   ha="center", va="center", color="white", fontsize=12, fontweight="bold")
    cohort_ax.text(valid_evasions + still_detected / 2, 0,
                   f"{still_detected:,}\n{still_detected / cohort_size:.2%}".replace(",", " "),
                   ha="center", va="center", color="white", fontsize=12, fontweight="bold")
    cohort_ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.48), ncol=3, frameon=False, fontsize=8)

    cards_ax.axis("off")
    cards = [
        ("Contraintes satisfaites", f"{validity:.0%}"),
        ("3 relations préservées", f"{relation_passes:,}/{cohort_size:,}".replace(",", " ")),
        ("Budget L∞ maximal", f"{max_linf:.4f} / {eps:.2f}"),
        ("Variables changées", f"{changed_mean:.2f} / {mutable_count} par ligne modifiée"),
    ]
    positions = [(0.02, 0.52), (0.52, 0.52), (0.02, 0.04), (0.52, 0.04)]
    for (label, value), (x, y) in zip(cards, positions):
        cards_ax.text(x, y + 0.24, value, transform=cards_ax.transAxes, fontsize=18,
                      fontweight="bold", color="#0f766e", va="center")
        cards_ax.text(x, y + 0.06, label, transform=cards_ax.transAxes, fontsize=10,
                      color="#334155", va="center")

    clean = report["full_test_context"]["clean_test_metrics"]
    attacked = report["full_test_context"]["attacked_test_metrics"]
    metric_specs = [
        ("Accuracy", "accuracy"),
        ("Précision attaque", "attack_precision"),
        ("Rappel attaque", "attack_recall"),
        ("F1 attaque", "attack_f1"),
        ("Taux faux positifs", "false_positive_rate"),
        ("ROC-AUC", "roc_auc"),
        ("Average precision", "average_precision"),
    ]
    y = np.arange(len(metric_specs))
    height = 0.36
    clean_values = [clean[key] for _, key in metric_specs]
    attacked_values = [attacked[key] for _, key in metric_specs]
    clean_bars = metrics_ax.barh(y - height / 2, clean_values, height, label="Test propre", color="#2563eb")
    attacked_bars = metrics_ax.barh(y + height / 2, attacked_values, height,
                                    label="Après perturbation du cohort", color="#ea580c")
    metrics_ax.bar_label(clean_bars, labels=[f"{value:.1%}" for value in clean_values], padding=3, fontsize=8)
    metrics_ax.bar_label(attacked_bars, labels=[f"{value:.1%}" for value in attacked_values], padding=3, fontsize=8)
    metrics_ax.set_yticks(y, [name for name, _ in metric_specs])
    metrics_ax.invert_yaxis()
    metrics_ax.set_xlim(0, 1.12)
    metrics_ax.set_xlabel("Score sur le test complet (bleu : propre; orange : après CAA)")
    metrics_ax.set_title(
        f"Métriques globales : test propre vs test après perturbation de {cohort_size:,} lignes TCP".replace(",", " ")
    )
    metrics_ax.grid(axis="x", alpha=0.2)

    fig.suptitle(f"UNSW-NB15 — synthèse globale MLP / CAA ({profile})", fontsize=15, fontweight="bold")
    path = figures_dir / f"mlp_{filename_prefix}global_metrics.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(path)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("tcp_header", "tcp_coherent", "relaxed_numeric"), default="tcp_header")
    args = parser.parse_args()
    for path in create_plots(args.profile):
        print(path.resolve())


if __name__ == "__main__":
    main()
