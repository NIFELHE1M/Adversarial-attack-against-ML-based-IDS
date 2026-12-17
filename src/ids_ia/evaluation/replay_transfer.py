"""Rejouer les évasions sauvegardées contre le MLP défendu et exporter les résultats."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from ids_ia.attacks.run_caa_mlp import MLPInputAdapter, _load_checkpoint

ROOT = Path(__file__).resolve().parents[3]
STEM = "unsw_nb15_phase2_mlp_caa_main_tcp_coherent"
PHASE2_ROWS = ROOT / f"artifacts/runs/{STEM}_rows.csv"
PHASE2_NPZ = ROOT / f"artifacts/runs/{STEM}.npz"
PHASE2_REPORT = ROOT / f"reports/results/{STEM}.json"
DEFENSE_REPORT = ROOT / "reports/results/unsw_nb15_mlp_adversarial_training.json"
ADAPTER = ROOT / "artifacts/runs/unsw_nb15_phase3_caa_adapter_defended.json"
MODEL = ROOT / "artifacts/models/unsw_nb15_mlp_adversarial.pt"
OUT_ROWS = ROOT / "artifacts/runs/unsw_nb15_phase3_mlp_transfer_attack_rows.csv"
OUT_REPORT = ROOT / "reports/results/unsw_nb15_phase3_mlp_transfer_attack.json"

def replay() -> dict:
    required = [PHASE2_ROWS, PHASE2_NPZ, PHASE2_REPORT, DEFENSE_REPORT, ADAPTER, MODEL]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    rows = pd.read_csv(PHASE2_ROWS, low_memory=False)
    phase2 = json.loads(PHASE2_REPORT.read_text(encoding="utf-8"))
    defense = json.loads(DEFENSE_REPORT.read_text(encoding="utf-8"))
    metadata = json.loads(ADAPTER.read_text(encoding="utf-8"))
    with np.load(PHASE2_NPZ, allow_pickle=False) as archive:
        clean = archive["X_clean_raw_coded"]
        modified = archive["X_adversarial_raw_coded"]
    if len(rows) != len(clean) or len(rows) != len(modified):
        raise ValueError("Le CSV et le NPZ de Phase 2 ne sont pas alignés")
    mask = rows["evasion_success"].astype(bool).to_numpy() & rows["constraints_satisfied"].astype(bool).to_numpy()
    model = MLPInputAdapter(_load_checkpoint(MODEL), metadata).eval()
    clean_scores = model.original_attack_probability(clean[mask])
    modified_scores = model.original_attack_probability(modified[mask])
    threshold = float(defense["selected_threshold"])
    detected = modified_scores >= threshold
    selected = rows.loc[mask].copy().reset_index(drop=True)
    selected["defended_clean_attack_probability"] = clean_scores
    selected["defended_clean_prediction"] = (clean_scores >= threshold).astype(int)
    selected["defended_attack_probability_on_baseline_adversarial"] = modified_scores
    selected["defended_prediction_on_baseline_adversarial"] = detected.astype(int)
    selected["defended_detected_transfer"] = detected
    by_category = {}
    for category, group in selected.groupby("attack_cat"):
        count = len(group)
        found = int(group["defended_detected_transfer"].sum())
        by_category[str(category)] = {"count": count, "detected_by_defended": found,
            "transfer_evasions": count-found, "detection_rate": found/count}
    total = len(selected); found = int(detected.sum())
    result = {"dataset": "UNSW-NB15", "model": "MLP adversarially fine-tuned",
        "attack": "transfer of saved valid CAA variants generated against the Phase 1 baseline",
        "source_phase2_cohort_size": len(rows), "baseline_valid_evasions": total,
        "detected_by_defended": found, "still_evaded_by_defended": total-found,
        "transfer_robust_recall": found/total, "transfer_evasion_rate": (total-found)/total,
        "baseline_threshold": float(phase2["metrics"]["threshold"]),
        "defended_threshold": threshold, "metrics_by_attack_category": by_category,
        "note": "Saved Phase 2 variants are replayed without generating new variants."}
    OUT_ROWS.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(OUT_ROWS, index=False)
    OUT_REPORT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result

if __name__ == "__main__":
    report = replay()
    print(json.dumps({key: report[key] for key in
        ("baseline_valid_evasions", "detected_by_defended", "still_evaded_by_defended", "transfer_robust_recall")},
        indent=2, ensure_ascii=False))
