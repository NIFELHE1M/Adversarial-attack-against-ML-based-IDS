"""Plot the Phase 3 replay of valid Phase 2 evasions against the defended MLP."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
REPORT = PROJECT_ROOT / "reports" / "results" / "unsw_nb15_phase3_mlp_transfer_attack.json"
ROWS = PROJECT_ROOT / "artifacts" / "runs" / "unsw_nb15_phase3_mlp_transfer_attack_rows.csv"
PHASE2_REPORT = PROJECT_ROOT / "reports" / "results" / "unsw_nb15_phase2_mlp_caa_main_tcp_coherent.json"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures" / "phase3_mlp" / "transfer_baseline"
DEMO_TEST_ROWS = (59054, 693, 1365)


def create_plots() -> list[Path]:
    for path in (REPORT, ROWS, PHASE2_REPORT):
        if not path.is_file():
            raise FileNotFoundError(f"Fichier requis introuvable : {path}")
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    phase2 = json.loads(PHASE2_REPORT.read_text(encoding="utf-8"))
    rows = pd.read_csv(ROWS, low_memory=False)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    # Global detection/miss counts against the same 5,049 saved variants.
    detected = int(report["detected_by_defended"])
    missed = int(report["still_evaded_by_defended"])
    total = int(report["baseline_valid_evasions"])
    recall = float(report["transfer_robust_recall"])
    miss_rate = float(report["transfer_evasion_rate"])
    fig, ax = plt.subplots(figsize=(8.5, 4.7), layout="constrained")
    bars = ax.bar(["Détectées comme attaque", "Encore manquées"], [recall, miss_rate],
                  color=["#0f766e", "#d97706"], width=0.56)
    ax.bar_label(bars, labels=[f"{detected:,} — {recall:.2%}".replace(",", " "),
                              f"{missed:,} — {miss_rate:.2%}".replace(",", " ")],
                 padding=4, fontsize=10)
    ax.axhline(0.85, color="#1d4ed8", linestyle="--", label="Objectif de rappel : 85 %")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Part des variantes Phase 2")
    ax.set_title(f"MLP défendu sur les mêmes {total:,} évasions valides".replace(",", " "))
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    path = OUTPUT_DIR / "phase3_transfer_robust_recall.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(path)

    # Detection rates by UNSW-NB15 attack category.
    category = report["metrics_by_attack_category"]
    names = list(category)
    rates = np.asarray([category[name]["detection_rate"] for name in names], dtype=float)
    counts = np.asarray([category[name]["count"] for name in names], dtype=int)
    order = np.argsort(rates)
    fig, ax = plt.subplots(figsize=(14, max(5.2, 0.48 * len(names))), layout="constrained")
    bars = ax.barh(np.asarray(names)[order], rates[order], color="#2563eb")
    ax.bar_label(bars, labels=[f"{rates[i]:.1%} (n={counts[i]})" for i in order], padding=3, fontsize=8)
    ax.axvline(0.85, color="#0f766e", linestyle="--", label="Objectif global : 85 %")
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Variantes transférées détectées par le MLP défendu")
    ax.set_title("Détection des variantes Phase 2 par catégorie")
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=0.2)
    path = OUTPUT_DIR / "phase3_transfer_detection_by_category.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(path)

    # Three fixed examples: same rows and same Phase 2 perturbations, two models.
    examples = rows.set_index("test_row_index").loc[list(DEMO_TEST_ROWS)].reset_index()
    base_threshold = float(phase2["metrics"]["threshold"])
    defended_threshold = float(report["defended_threshold"])
    series = [
        ("Baseline propre", examples["clean_attack_probability"].to_numpy(), "#2563eb"),
        ("Baseline après CAA", examples["adversarial_attack_probability"].to_numpy(), "#ea580c"),
        ("Défendu propre", examples["defended_clean_attack_probability"].to_numpy(), "#0f766e"),
        ("Défendu sur même CAA", examples["defended_attack_probability_on_baseline_adversarial"].to_numpy(), "#7c3aed"),
    ]
    x = np.arange(len(examples))
    width = 0.19
    fig, ax = plt.subplots(figsize=(11, 5.3), layout="constrained")
    for i, (label, values, color) in enumerate(series):
        bars = ax.bar(x + (i - 1.5) * width, values, width, label=label, color=color)
        ax.bar_label(bars, labels=[f"{value:.2f}" for value in values], padding=2, fontsize=8)
    ax.axhline(base_threshold, color="#ea580c", linestyle="--", label=f"Seuil baseline = {base_threshold:.3f}")
    ax.axhline(defended_threshold, color="#0f766e", linestyle=":", label=f"Seuil défendu = {defended_threshold:.3f}")
    ax.set_xticks(x, [f"{row.attack_cat}\nligne {int(row.test_row_index)}" for row in examples.itertuples()])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Probabilité prédite : classe attaque")
    ax.set_title("Même variante CAA, baseline puis MLP défendu")
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="y", alpha=0.2)
    path = OUTPUT_DIR / "phase3_demo_three_transfer_cases.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(path)
    return outputs


def main() -> None:
    for path in create_plots():
        print(path.resolve())


if __name__ == "__main__":
    main()
