from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import yaml
from scipy.stats import genpareto
from torch.utils.data import DataLoader, TensorDataset

from src.data.dataset import align_labels_to_windows, create_sliding_windows
from src.models.lstm_ae import LSTMAutoencoder
from src.utils.metrics import evaluate

# Fixed settings from the final thesis recalibration (V12/V9).
TOP_K = 5
SMOOTHING_WINDOW = 5
BASE_QUANTILE = 0.98
RISK_Q = 1e-3
MIN_EXCESSES = 10
OUTPUT_SUFFIX = "topk5_pot"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate pretrained LSTM-AEs with L1 Top-5 and POT-GPD."
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/config.yaml")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--machine", type=str, default=None,
        help="Calibrate only the server with this exact full CSV filename stem.",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Replace an existing *generated* threshold file in artifacts_plain.",
    )
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers cannot be negative")
    return args


def parse_train_index(filename: str) -> int:
    parts = Path(filename).stem.split("_")
    try:
        pos = parts.index("tr")
        return int(parts[pos + 1])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"Missing tr_<row_count> in {filename}.") from exc


def parse_first_anomaly(filename: str) -> int | None:
    parts = Path(filename).stem.split("_")
    try:
        pos = parts.index("1st")
        return int(parts[pos + 1])
    except (ValueError, IndexError):
        return None


def load_raw(path: Path, n_features: int) -> tuple[np.ndarray, np.ndarray]:
    df = pl.read_csv(
        path, has_header=True, infer_schema_length=1000,
        null_values=["", "NA", "NaN"],
    )
    if df.width != n_features + 1:
        raise ValueError(
            f"Expected {n_features} sensors + 1 label column in {path.name}, "
            f"found {df.width} columns."
        )
    df = df.cast(pl.Float32, strict=False).fill_null(0.0)
    features = df[:, :-1].to_numpy()
    labels = df[:, -1].to_numpy()
    if not np.isfinite(features).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError(f"Invalid readings or labels in {path.name}.")
    return features, labels


def make_loader(
    scaled_rows: np.ndarray,
    window_size: int,
    stride: int,
    batch_size: int,
    workers: int,
) -> DataLoader:
    windows = create_sliding_windows(scaled_rows, window_size, stride)
    options = dict(
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(workers > 0),
    )
    return DataLoader(
        TensorDataset(torch.tensor(windows, dtype=torch.float32)),
        batch_size=batch_size, shuffle=False, **options,
    )


def collect_errors(
    model: nn.Module, loader: DataLoader, device: torch.device,
) -> np.ndarray:
    criterion = nn.L1Loss(reduction="none")
    errors = []
    model.eval()
    with torch.no_grad():
        for (x,) in loader:
            x = x.to(device)
            reconstructed = model(x)
            feature_error = criterion(reconstructed, x).mean(dim=1)
            k_val = min(TOP_K, feature_error.size(-1))
            window_error = (
                torch.topk(feature_error, k=k_val, dim=1)
                .values.mean(dim=1).cpu().numpy()
            )
            errors.append(window_error)

    raw_errors = np.concatenate(errors)
    smoothed_errors = (
        pl.Series("errors", raw_errors)
        .to_frame()
        .select(pl.col("errors").rolling_mean(
            window_size=SMOOTHING_WINDOW, min_samples=1,
        ))
        .get_column("errors")
        .to_numpy()
    )
    return smoothed_errors


def pot_threshold(errors: np.ndarray) -> tuple[float, dict]:
    n = len(errors)
    t = float(np.percentile(errors, BASE_QUANTILE * 100))
    peaks = errors[errors > t]
    excesses = peaks - t
    nt = len(excesses)

    if nt < MIN_EXCESSES:
        threshold = float(np.max(errors))
        return threshold, {"method": "fallback_max", "t": t, "Nt": nt}

    gamma, _loc, sigma = genpareto.fit(excesses, floc=0)
    term = (RISK_Q * n) / nt
    if term <= 0 or gamma == 0:
        zq = t - sigma * np.log(max(term, 1e-10))
    else:
        zq = t + (sigma / gamma) * (np.power(term, -gamma) - 1.0)

    stats = {
        "method": "POT_GPD",
        "base_t": t,
        "Nt": nt,
        "gamma": float(gamma),
        "sigma": float(sigma),
        "risk_q": RISK_Q,
        "threshold": float(zq),
    }
    return float(zq), stats


def main() -> None:
    args = parse_args()
    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # Keep paths consistent with scripts/train_all.py, separate from the demo.
    raw_dir = ROOT / config["paths"]["raw_data"]
    output_root = ROOT / "artifacts" / "artifacts_plain"
    models_dir = output_root / "models"
    scalers_dir = output_root / "scalers"
    thresholds_dir = output_root / "thresholds"
    results_dir = output_root / "results"

    files = sorted(raw_dir.glob("*.csv"))
    if args.machine is not None:
        files = [path for path in files if path.stem == args.machine]
    if not files:
        raise SystemExit(
            f"No matching full training CSVs in {raw_dir}. "
            "The shortened dashboard CSVs in data/ are not training inputs."
        )

    thresholds_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    n_features = config["data"]["n_features"]
    window_size = config["data"]["window_size"]
    stride = config["data"]["stride"]
    batch_size = config["model"]["batch_size"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary_rows = []

    print(f"Found {len(files)} training CSV(s) | Device: {device}")
    print("Scoring: L1 MAE + Top-5 + rolling mean(5) | Threshold: POT-GPD")

    for number, path in enumerate(files, 1):
        stem = path.stem
        print(f"[{number}/{len(files)}] {stem}")
        if "SMD_id_22_" in f"{stem}_":
            print("  SKIP: SMD-22 was excluded from the thesis evaluation.")
            continue

        try:
            train_end = parse_train_index(path.name)
            first_anomaly = parse_first_anomaly(path.name)
            features, labels = load_raw(path, n_features)

            if not (window_size <= train_end < len(features)):
                raise ValueError(f"Invalid training prefix tr_{train_end}.")
            if first_anomaly is not None and first_anomaly <= train_end:
                raise ValueError("First anomaly falls inside the training prefix.")
            if np.any(labels[:train_end] != 0):
                raise ValueError("Anomaly labels found inside the training prefix.")
            if len(features) - train_end < window_size:
                raise ValueError("Test subset is shorter than window_size.")

            model_path = models_dir / f"{stem}.pth"
            scaler_path = scalers_dir / f"{stem}.pkl"
            if not model_path.exists() or not scaler_path.exists():
                print("  SKIP: matching checkpoint or scaler is missing.")
                continue

            threshold_path = thresholds_dir / f"{stem}_recalib_{OUTPUT_SUFFIX}.json"
            if threshold_path.exists() and not args.force:
                print("  SKIP: generated threshold already exists (use --force).")
                continue

            # The entire normal prefix is used to fit the threshold, as in
            # the original recalibration. The scaler was fitted in training.
            scaler = joblib.load(scaler_path)
            train_scaled = scaler.transform(features[:train_end])
            test_scaled = scaler.transform(features[train_end:])
            train_loader = make_loader(
                train_scaled, window_size, stride, batch_size, args.workers,
            )
            test_loader = make_loader(
                test_scaled, window_size, stride, batch_size, args.workers,
            )

            model = LSTMAutoencoder(
                n_features=n_features,
                hidden_dims=config["model"]["hidden_dims"],
                latent_dim=config["model"]["latent_dim"],
            ).to(device)
            model.load_state_dict(torch.load(
                model_path, map_location=device, weights_only=True,
            ))

            train_scores = collect_errors(model, train_loader, device)
            test_scores = collect_errors(model, test_loader, device)
            threshold, threshold_stats = pot_threshold(train_scores)

            payload = {
                "threshold": threshold,
                "train_stats": threshold_stats,
                "train_end_idx": train_end,
            }
            threshold_path.write_text(
                json.dumps(payload, indent=2), encoding="utf-8",
            )
            print(f"  SAVED: {threshold_path.name} | threshold={threshold:.6f}")

            window_labels = align_labels_to_windows(
                labels[train_end:], window_size, stride,
            )
            row = {
                "machine": stem,
                "threshold": threshold,
                "method": threshold_stats["method"],
            }
            if len(np.unique(window_labels)) == 2:
                try:
                    metrics = evaluate(
                        scores=test_scores,
                        labels=window_labels.astype(int),
                        threshold=threshold,
                    )
                    row.update({
                        "aff_precision": metrics.affiliation_precision,
                        "aff_recall": metrics.affiliation_recall,
                        "aff_f1": metrics.affiliation_f1,
                        "vus_roc": metrics.vus_roc,
                        "vus_pr": metrics.vus_pr,
                        "point_f1": metrics.point_f1,
                        "roc_auc": metrics.roc_auc,
                    })
                    print(
                        f"  Aff-F1: {metrics.affiliation_f1:.4f} | "
                        f"VUS-ROC: {metrics.vus_roc:.4f} | "
                        f"VUS-PR: {metrics.vus_pr:.4f}"
                    )
                except ValueError as exc:
                    print(f"  WARN: evaluation unavailable: {exc}")
            else:
                print("  Evaluation skipped: test labels do not contain both classes.")

            summary_rows.append(row)
        except (ValueError, pl.exceptions.PolarsError) as exc:
            print(f"  SKIP: {exc}")
            continue

    if summary_rows:
        summary_path = results_dir / "recalibration_summary.csv"
        columns = list(dict.fromkeys(key for row in summary_rows for key in row))
        with open(summary_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"Recalibration summary: {summary_path}")
    else:
        print("No machines recalibrated.")


if __name__ == "__main__":
    main()
