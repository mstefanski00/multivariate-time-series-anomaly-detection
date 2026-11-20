"""Active inference scoring: per-feature L1, Top-K mean, rolling average."""
import numpy as np
import polars as pl
import torch
from torch import nn


def compute_reconstruction_scores(
    model: nn.Module,
    device: torch.device,
    test_loader,
    top_k: int,
):
    criterion_none = nn.L1Loss(reduction="none")
    agg_errors, per_feature_errors, reconstructions = [], [], []
    model.eval()
    with torch.no_grad():
        for batch_x, _ in test_loader:
            batch_x = batch_x.to(device)
            recon = model(batch_x)
            loss_matrix = criterion_none(recon, batch_x)
            feat_err = loss_matrix.mean(dim=1)
            k_val = min(top_k, feat_err.size(-1))
            e = torch.topk(feat_err, k=k_val, dim=1).values.mean(dim=1).cpu().numpy()
            agg_errors.append(e)
            per_feature_errors.append(feat_err.cpu().numpy())
            reconstructions.append(recon[:, -1, :].cpu().numpy())

    raw_errors = np.concatenate(agg_errors)
    smoothed_errors = (
        pl.Series("errors", raw_errors)
        .to_frame()
        .select(pl.col("errors").rolling_mean(window_size=5, min_samples=1))
        .get_column("errors")
        .to_numpy()
    )
    return smoothed_errors, np.concatenate(per_feature_errors), np.concatenate(reconstructions)
