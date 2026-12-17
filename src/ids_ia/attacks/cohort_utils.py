"""Chemins communs et scores du MLP pour les cohortes finales."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from ids_ia.models.mlp import IDSMLP

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "data/processed/unsw_nb15_binary.npz"
MODEL_DIR = PROJECT_ROOT / "artifacts/models"
RESULTS_DIR = PROJECT_ROOT / "reports/results"
TRAIN_CSV = PROJECT_ROOT / "data/raw/unsw_nb15/Training and Testing Sets/UNSW_NB15_training-set.csv"
TEST_CSV = PROJECT_ROOT / "data/raw/unsw_nb15/Training and Testing Sets/UNSW_NB15_testing-set.csv"

def _mlp_probabilities(X: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    checkpoint = torch.load(MODEL_DIR / "unsw_nb15_mlp_baseline.pt", map_location="cpu", weights_only=True)
    model = IDSMLP(input_dim=int(checkpoint["input_dim"]), dropout=float(checkpoint["dropout"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            batch = torch.from_numpy(X[start:start + batch_size].copy()).to(device)
            probabilities.append(torch.softmax(model(batch), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probabilities) if probabilities else np.empty(0, dtype=np.float32)
