"""Regression guard for the original thesis inference semantics.

This reference calculation is intentionally independent of the new inference modules.
Keep it unchanged when refactoring so accidental changes to scoring are detected.
"""
import io
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import load_config
from src.inference.loader import list_machines, load_pretrained
from src.inference.pipeline import run_inference
from src.data.dataset import align_labels_to_windows, create_sliding_windows

ROOT = Path(__file__).resolve().parents[1]


def legacy_reference(model, scaler, csv_bytes, config, top_k):
    """Independent transcription of the previously deployed inference algorithm."""
    frame = pl.read_csv(io.BytesIO(csv_bytes), null_values=["", "NA", "NaN"])
    if "label" not in frame.columns:
        frame = frame.with_columns(pl.lit(0).alias("label"))
    raw = frame.drop("label").cast(pl.Float32, strict=False).fill_null(0.0).to_numpy()
    labels = frame.get_column("label").cast(pl.Float32, strict=False).fill_null(0.0).to_numpy()
    window_size = config["data"]["window_size"]
    stride = config["data"]["stride"]
    windows = create_sliding_windows(scaler.transform(raw), window_size, stride)
    aligned = align_labels_to_windows(labels, window_size, stride)
    loader = DataLoader(
        TensorDataset(torch.tensor(windows, dtype=torch.float32),
                      torch.tensor(aligned, dtype=torch.float32)),
        batch_size=config["model"]["batch_size"], shuffle=False,
    )

    errors, features, last_reconstruction = [], [], []
    criterion = nn.L1Loss(reduction="none")
    model.eval()
    with torch.no_grad():
        for batch_x, _ in loader:
            reconstruction = model(batch_x)
            feature_error = criterion(reconstruction, batch_x).mean(dim=1)
            k = min(top_k, feature_error.size(-1))
            errors.append(torch.topk(feature_error, k=k, dim=1).values.mean(dim=1).numpy())
            features.append(feature_error.numpy())
            last_reconstruction.append(reconstruction[:, -1, :].numpy())

    score = (
        pl.Series("errors", np.concatenate(errors))
        .to_frame()
        .select(pl.col("errors").rolling_mean(window_size=5, min_samples=1))
        .get_column("errors")
        .to_numpy()
    )
    return {
        "anomaly_score": score,
        "error_matrix": np.concatenate(features),
        "reconstructed": scaler.inverse_transform(np.concatenate(last_reconstruction)),
        "labels": aligned,
        "raw_test": raw,
        "labels_test": labels,
    }


class TestLegacyInferenceRegression(unittest.TestCase):
    def test_real_smd_10_matches_reference(self):
        config = load_config()
        stem = next(s for s in list_machines(config) if "_id_10_" in s)
        sample = pl.read_csv(ROOT / "data/SMD_id_10_Facility.csv", n_rows=180)

        with mock.patch("torch.cuda.is_available", return_value=False):
            model, scaler, threshold, train_stats = load_pretrained(stem, config)
        for top_k, drop_labels in [(5, False), (2, False), (5, True)]:
            with self.subTest(top_k=top_k, drop_labels=drop_labels):
                test_frame = sample.drop("label") if drop_labels and "label" in sample.columns else sample
                csv_bytes = test_frame.write_csv().encode("utf-8")
                expected = legacy_reference(model, scaler, csv_bytes, config, top_k)
                actual, raw = run_inference(
                    model, torch.device("cpu"), scaler, csv_bytes,
                    "SMD_id_10_Facility.csv", config, threshold, train_stats, top_k=top_k
                )
                for key in ("anomaly_score", "error_matrix", "reconstructed", "labels"):
                    np.testing.assert_allclose(actual[key], expected[key], rtol=1e-6, atol=1e-6, err_msg=key)
                for key in ("raw_test", "labels_test"):
                    np.testing.assert_allclose(raw[key], expected[key], rtol=0, atol=0, err_msg=key)
                self.assertEqual(actual["auto_threshold"], threshold)
                self.assertEqual(actual["train_stats"], train_stats)
                self.assertEqual(actual["window_size"], config["data"]["window_size"])


if __name__ == "__main__":
    unittest.main()
