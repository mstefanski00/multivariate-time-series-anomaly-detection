from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, TensorDataset

from src.data.dataset import create_sliding_windows
from src.models.lstm_ae import LSTMAutoencoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train per-server LSTM-AEs with normal-only 80/20 validation."
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/config.yaml")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--machine", type=str, default=None,
        help="Train only the machine whose complete CSV filename stem matches.",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Allow replacing generated artifacts in artifacts/artifacts_plain/.",
    )
    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers must not be negative")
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


def load_file(path: Path, n_features: int) -> tuple[np.ndarray, np.ndarray]:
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


def make_loaders(
    train_scaled: np.ndarray,
    val_scaled: np.ndarray,
    window_size: int,
    stride: int,
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader]:
    X_train = create_sliding_windows(train_scaled, window_size, stride)
    X_val = create_sliding_windows(val_scaled, window_size, stride)
    options = dict(
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
    )
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32)),
        batch_size=batch_size, shuffle=True, **options,
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val, dtype=torch.float32)),
        batch_size=batch_size, shuffle=False, **options,
    )
    return train_loader, val_loader


def train_one(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: dict,
    device: torch.device,
    stem: str,
    model_path: Path,
) -> dict:
    epochs = config["model"]["epochs"]
    patience = config["model"]["early_stopping_patience"]
    lr = config["model"]["learning_rate"]
    weight_decay = config["model"].get("weight_decay", 0.0)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6,
    )
    criterion = nn.HuberLoss(delta=1.0)

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_x), batch_x)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss_sum += loss.item()
        avg_train = train_loss_sum / len(train_loader)

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for (batch_x,) in val_loader:
                batch_x = batch_x.to(device)
                val_loss_sum += criterion(model(batch_x), batch_x).item()
        avg_val = val_loss_sum / len(val_loader)

        scheduler.step(avg_val)
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"  [{stem}] Epoch {epoch:3d}/{epochs} | "
                f"Train: {avg_train:.6f} | Val: {avg_val:.6f} | "
                f"LR: {optimizer.param_groups[0]['lr']:.2e}"
            )

        if np.isfinite(avg_val) and avg_val < best_val_loss:
            best_val_loss = avg_val
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(model.state_dict(), model_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"  [{stem}] Early stopping at epoch {epoch}.")
                break

    if best_epoch == 0:
        raise RuntimeError(f"[{stem}] No checkpoint could be selected.")
    print(
        f"  [{stem}] Best validation loss: {best_val_loss:.6f} "
        f"(epoch {best_epoch}) | Elapsed: {time.perf_counter()-start:.1f}s"
    )
    return {
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "epochs_trained": epoch,
    }


def main() -> None:
    args = parse_args()
    with open(args.config, encoding="utf-8") as file:
        config = yaml.safe_load(file)

    raw_dir = ROOT / config["paths"]["raw_data"]
    # Deliberately separate from artifacts/models and artifacts/scalers used by the app.
    output_root = ROOT / "artifacts" / "artifacts_plain"
    models_dir = output_root / "models"
    scalers_dir = output_root / "scalers"
    results_dir = output_root / "results"
    for directory in (models_dir, scalers_dir, results_dir):
        directory.mkdir(parents=True, exist_ok=True)

    files = sorted(raw_dir.glob("*.csv"))
    if args.machine is not None:
        files = [path for path in files if path.stem == args.machine]
    if not files:
        raise SystemExit(
            f"No matching full training CSVs in {raw_dir}. "
            "The shortened dashboard CSVs in data/ are not training inputs."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_features = config["data"]["n_features"]
    window_size = config["data"]["window_size"]
    stride = config["data"]["stride"]
    batch_size = config["model"]["batch_size"]
    summary_rows = []

    print(f"Found {len(files)} training CSV(s) | Device: {device}")

    for number, path in enumerate(files, 1):
        stem = path.stem
        print(f"[{number}/{len(files)}] {stem}")
        if re.search(r"(?:^|_)SMD_id_22(?:_|$)", stem):
            print("  SKIP: SMD-22 was excluded from the thesis evaluation.")
            continue

        try:
            train_end = parse_train_index(path.name)
            first_anomaly = parse_first_anomaly(path.name)
            features, labels = load_file(path, n_features)
            if not (0 < train_end < len(features)):
                raise ValueError(f"Invalid train index {train_end}.")
            if first_anomaly is not None and first_anomaly <= train_end:
                raise ValueError("First anomaly falls inside the training prefix.")
            if np.any(labels[:train_end] != 0):
                raise ValueError("Labeled anomalies found in the training prefix.")

            split = int(train_end * 0.8)
            train_rows = features[:split]
            val_rows = features[split:train_end]
            if len(train_rows) < window_size or len(val_rows) < window_size:
                raise ValueError(
                    f"Too few rows for window_size={window_size}: "
                    f"train={len(train_rows)}, val={len(val_rows)}."
                )

            model_path = models_dir / f"{stem}.pth"
            scaler_path = scalers_dir / f"{stem}.pkl"
            stats_path = results_dir / f"{stem}_training.json"
            if (model_path.exists() or scaler_path.exists()) and not args.force:
                print("  SKIP: model/scaler already exists (use --force to retrain).")
                continue

            scaler = RobustScaler()
            train_scaled = scaler.fit_transform(train_rows)
            val_scaled = scaler.transform(val_rows)
            train_loader, val_loader = make_loaders(
                train_scaled, val_scaled, window_size, stride, batch_size, args.workers
            )

            model = LSTMAutoencoder(
                n_features=n_features,
                hidden_dims=config["model"]["hidden_dims"],
                latent_dim=config["model"]["latent_dim"],
            ).to(device)
            params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(
                f"  Train: rows [0:{split}], {len(train_loader.dataset)} windows | "
                f"Val: rows [{split}:{train_end}], {len(val_loader.dataset)} windows | "
                f"Parameters: {params:,}"
            )
            if len(val_loader.dataset) < 10:
                print("  WARN: fewer than 10 validation windows; selection may be noisy.")

            # Avoid exposing an unfinished checkpoint as the final model artifact.
            temp_model_path = models_dir / f".{stem}.training.pth"
            try:
                stats = train_one(
                    model, train_loader, val_loader, config, device, stem,
                    temp_model_path,
                )
                joblib.dump(scaler, scaler_path)
                temp_model_path.replace(model_path)
            finally:
                if temp_model_path.exists():
                    temp_model_path.unlink()

            stats_path.write_text(
                json.dumps({
                    "machine": stem,
                    "train_end_idx": train_end,
                    "train_rows": len(train_rows),
                    "validation_rows": len(val_rows),
                    "split": "chronological_80_20",
                    "training_loss": "HuberLoss(delta=1.0)",
                    "scaler": "RobustScaler",
                    "best_epoch": stats["best_epoch"],
                    "best_val_loss": stats["best_val_loss"],
                    "epochs_trained": stats["epochs_trained"],
                }, indent=2),
                encoding="utf-8",
            )
            summary_rows.append({
                "machine": stem,
                "best_epoch": stats["best_epoch"],
                "best_val_loss": stats["best_val_loss"],
                "epochs_trained": stats["epochs_trained"],
            })
            print(f"  SAVED: {model_path.name}, {scaler_path.name}")
        except (ValueError, pl.exceptions.PolarsError) as exc:
            print(f"  SKIP: {exc}")

    if summary_rows:
        summary_path = results_dir / "training_summary.csv"
        with open(summary_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=summary_rows[0].keys())
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"Training summary: {summary_path}")
    else:
        print("No machines were trained.")


if __name__ == "__main__":
    main()
