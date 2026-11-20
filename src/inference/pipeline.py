"""Orchestrate preprocessing, model inference and frontend-ready results."""
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .detector import compute_reconstruction_scores
from .preprocessing import prepare_inference_data


def run_inference(
    _model: nn.Module,
    _device: torch.device,
    _scaler,
    file_bytes_test: bytes,
    filename: str,
    config: dict,
    threshold: float,
    train_stats: dict,
    top_k: int = 5,
):
    raw_test, labels_raw, windows, window_labels = prepare_inference_data(
        file_bytes_test, _scaler, config
    )
    test_loader = DataLoader(
        TensorDataset(
            torch.tensor(windows, dtype=torch.float32),
            torch.tensor(window_labels, dtype=torch.float32),
        ),
        batch_size=config["model"]["batch_size"],
        shuffle=False,
    )
    anomaly_score, error_matrix, reconstructed_scaled = compute_reconstruction_scores(
        _model, _device, test_loader, top_k
    )
    reconstructed_unscaled = _scaler.inverse_transform(reconstructed_scaled)
    results = {
        "anomaly_score": anomaly_score,
        "error_matrix": error_matrix,
        "reconstructed": reconstructed_unscaled,
        "labels": window_labels,
        "auto_threshold": threshold,
        "train_stats": train_stats,
        "window_size": config["data"]["window_size"],
    }
    raw_data_dict = {"raw_test": raw_test, "labels_test": labels_raw}
    return results, raw_data_dict
