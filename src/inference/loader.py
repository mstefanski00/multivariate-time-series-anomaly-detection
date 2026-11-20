"""Discover and load pretrained per-machine inference assets."""
import json
from pathlib import Path

import joblib
import torch

from src.models.lstm_ae import LSTMAutoencoder

ROOT = Path(__file__).resolve().parents[2]


def list_machines(config: dict) -> list[str]:
    models_dir = ROOT / config["paths"]["model_save"]
    scalers_dir = ROOT / config["paths"]["scaler_save"]

    if not models_dir.exists():
        return []

    stems = []
    for model_file in sorted(models_dir.glob("*.pth")):
        stem = model_file.stem
        if (scalers_dir / f"{stem}.pkl").exists():
            stems.append(stem)
    return stems


def load_pretrained(stem: str, config: dict):
    models_dir = ROOT / config["paths"]["model_save"]
    scalers_dir = ROOT / config["paths"]["scaler_save"]
    thresholds_dir = ROOT / config["paths"]["threshold_save"]

    model_path = models_dir / f"{stem}.pth"
    scaler_path = scalers_dir / f"{stem}.pkl"

    pot_path = thresholds_dir / f"{stem}_recalib_v12_v9_PA_MAX.json"
    if pot_path.exists():
        thr_path = pot_path
    else:
        thr_path = thresholds_dir / f"{stem}.json"

    if not thr_path.exists():
        raise FileNotFoundError(f"Brak pliku progów: {thr_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMAutoencoder(
        n_features=config["data"]["n_features"],
        hidden_dims=config["model"]["hidden_dims"],
        latent_dim=config["model"]["latent_dim"],
    ).to(device)
    # Checkpoints and joblib scalers are trusted project assets.
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    scaler = joblib.load(scaler_path)
    with open(thr_path) as f:
        thr_data = json.load(f)
    return model, scaler, thr_data["threshold"], thr_data.get("train_stats", {})
