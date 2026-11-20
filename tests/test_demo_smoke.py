"""Regression smoke tests for the portfolio demo assets and active inference path."""
import io
import json
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
import polars as pl
import torch

from src.config import load_config
from src.inference.loader import list_machines, load_pretrained
from src.inference.pipeline import run_inference
from src.data.dataset import align_labels_to_windows, create_sliding_windows

ROOT = Path(__file__).resolve().parents[1]


class TestDemoAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config()
        cls.stems = list_machines(cls.config)

    def test_all_22_asset_sets_exist(self):
        self.assertEqual(len(self.stems), 22)
        self.assertEqual(len(list((ROOT / "data").glob("*.csv"))), 22)
        self.assertEqual(len(list((ROOT / "artifacts/models").glob("*.pth"))), 22)
        self.assertEqual(len(list((ROOT / "artifacts/scalers").glob("*.pkl"))), 22)
        self.assertEqual(len(list((ROOT / "artifacts/thresholds").glob("*.json"))), 22)
        for stem in self.stems:
            self.assertTrue((ROOT / "artifacts/scalers" / f"{stem}.pkl").is_file())
            threshold = ROOT / "artifacts/thresholds" / f"{stem}_recalib_v12_v9_PA_MAX.json"
            if not threshold.exists():
                threshold = ROOT / "artifacts/thresholds" / f"{stem}.json"
            self.assertTrue(threshold.is_file(), stem)
            payload = json.loads(threshold.read_text(encoding="utf-8"))
            self.assertTrue(np.isfinite(float(payload["threshold"])), stem)

    def test_windowing_and_label_alignment(self):
        data = np.arange(24, dtype=np.float32).reshape(8, 3)
        labels = np.array([0, 0, 1, 0, 0, 0, 1, 0])
        windows = create_sliding_windows(data, 3, 2)
        aligned = align_labels_to_windows(labels, 3, 2)
        self.assertEqual(windows.shape, (3, 3, 3))
        np.testing.assert_array_equal(aligned, [1, 1, 1])
        np.testing.assert_array_equal(windows[0], data[:3])

    def test_load_all_models_and_scalers(self):
        # These files are trusted artifacts maintained in this repository.
        with mock.patch("torch.cuda.is_available", return_value=False):
            for stem in self.stems:
                with self.subTest(stem=stem):
                    model, scaler, threshold, _ = load_pretrained(stem, self.config)
                    self.assertEqual(model.n_features, 38)
                    self.assertEqual(getattr(scaler, "n_features_in_", 38), 38)
                    self.assertTrue(np.isfinite(float(threshold)))

    def test_end_to_end_inference_on_demo_csv(self):
        # Small real-data slice keeps CI inexpensive while exercising the actual pipeline.
        stem = next(s for s in self.stems if "_id_10_" in s)
        csv_path = ROOT / "data/SMD_id_10_Facility.csv"
        self.assertTrue(csv_path.is_file())
        sample = pl.read_csv(csv_path, n_rows=180)
        buffer = io.BytesIO()
        buffer.write(sample.write_csv().encode("utf-8"))
        with mock.patch("torch.cuda.is_available", return_value=False):
            model, scaler, threshold, stats = load_pretrained(stem, self.config)
            results, raw = run_inference(
                model, torch.device("cpu"), scaler, buffer.getvalue(),
                csv_path.name, self.config, threshold, stats, top_k=5
            )
        expected = 180 - self.config["data"]["window_size"] + 1
        self.assertEqual(results["anomaly_score"].shape, (expected,))
        self.assertEqual(results["error_matrix"].shape, (expected, 38))
        self.assertEqual(results["reconstructed"].shape, (expected, 38))
        self.assertEqual(len(results["labels"]), expected)
        self.assertEqual(raw["raw_test"].shape, (180, 38))
        for name in ("anomaly_score", "error_matrix", "reconstructed"):
            self.assertTrue(np.isfinite(results[name]).all(), name)


if __name__ == "__main__":
    unittest.main()
