"""CSV preparation for the per-machine LSTM autoencoder.

Preserves the original windowing and optional-label behavior.
"""
import io

import polars as pl

from src.data.dataset import align_labels_to_windows, create_sliding_windows


def prepare_inference_data(file_bytes_test: bytes, scaler, config: dict):
    df_test = pl.read_csv(io.BytesIO(file_bytes_test), null_values=["", "NA", "NaN"])
    if "label" not in df_test.columns:
        df_test = df_test.with_columns(pl.lit(0).alias("label"))

    raw_test = df_test.drop("label").cast(pl.Float32, strict=False).fill_null(0.0).to_numpy()
    labels_raw = df_test.get_column("label").cast(pl.Float32, strict=False).fill_null(0.0).to_numpy()

    window_size = config["data"]["window_size"]
    stride = config["data"]["stride"]
    test_scaled = scaler.transform(raw_test)
    windows = create_sliding_windows(test_scaled, window_size, stride)
    window_labels = align_labels_to_windows(labels_raw, window_size, stride)
    return raw_test, labels_raw, windows, window_labels
