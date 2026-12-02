# Multivariate Time-Series Anomaly Detection

**An interactive Streamlit dashboard for identifying and investigating unusual activity in multivariate server telemetry.** Built around an LSTM autoencoder, per-sensor reconstruction errors, and POT-GPD alert thresholds.

[![Python CI](https://github.com/mstefanski00/multivariate-time-series-anomaly-detection/actions/workflows/python-ci.yml/badge.svg)](https://github.com/mstefanski00/multivariate-time-series-anomaly-detection/actions/workflows/python-ci.yml)

This project originated as an MSc thesis on automated anomaly detection and visual analysis of multivariate time series. Compared to the original thesis implementation, this portfolio version is less academic and research-oriented and more accessible to a broader audience. The interface uses clearer, less scientific language, while the codebase has been cleaned up by removing leftover experimental code and redundant components. The core anomaly detection methodology, pretrained models and originally reported evaluation results remain unchanged.

> **Ready to try:** the repository includes 22 pretrained SMD models, their fitted scalers, saved thresholds, and matching demonstration CSV files. **No training or external dataset download is required to run the dashboard.**

## Features

- **Server selection:** choose one of the 22 packaged SMD server models.
- **Overview:** inspect anomaly scores over time, detected deviations, and the saved alert threshold.
- **Adjustable sensitivity:** explore the effect of changing the alert threshold or the number of sensors used for scoring - Top-K sensors mechanism.
- **Optional ground truth:** display reference anomaly intervals when the uploaded CSV contains a `label` column; hidden by default.
- **Sensor heatmap:** locate the sensors with the largest reconstruction errors in selected time windows.
- **Sensor details:** compare actual readings with the model's reconstruction and inspect each sensor's share of the total reconstruction error.
- **Cached inference:** reuse loaded models and previously computed results during Streamlit interactions.

## Project Design and Dataset

The system is designed around a **human-in-the-loop approach**, aiming to reduce the black-box nature of deep learning-based anomaly detection. Rather than simply classifying observations as anomalous, it supports a structured investigation process in which the user remains responsible for interpreting and validating the model's findings.

The analytical workflow consists of three stages:

1. **When? — Anomaly detection:** The system identifies potentially anomalous time periods using reconstruction errors and an adaptive detection threshold, allowing users to inspect when unusual activity occurred.

2. **Where? — Anomaly localization:** An interactive heatmap visualizes reconstruction errors across individual sensors, helping users identify which features exhibit the largest deviations and narrow down the area of investigation.

3. **What happened? — Human verification:** Users can inspect individual sensors by comparing actual readings with the model's reconstructed values. The application also displays each sensor's percentage contribution to the total reconstruction error, providing additional context for assessing detected anomalies.

This approach transforms anomaly detection from a simple alert-generation mechanism into an **interactive visual analytics workflow**, combining automated detection with human judgment.

From a technical perspective, the project follows a modular architecture that separates computationally intensive tensor operations, model inference, and anomaly detection logic from the Streamlit interface. This separation keeps the presentation layer focused on interactive exploration while improving code maintainability and extensibility.

Both model training and the interactive demo are based on the **Server Machine Dataset (SMD)**, included in the **TSB-AD multivariate time-series anomaly detection benchmark**. Originally introduced by Su et al. at **KDD 2019** as part of the OmniAnomaly research, SMD is a widely used benchmark for evaluating anomaly detection methods. The dataset contains server telemetry represented by 38 features per machine.

Some limitations arise directly from the dataset. Sensor identities are anonymized (displayed as `F01`–`F38`), and the available measurements are normalized to the 0–1 range rather than expressed in their original physical units. Consequently, the system can highlight anomalous periods and identify sensors contributing to reconstruction errors, but it cannot establish the physical root cause of a fault.

The goal is therefore not to replace domain experts, but to **support their decision-making by reducing the search space and making model outputs easier to investigate and interpret**.

## Quick start

**Recommended:** Python 3.11 (also used in CI).

```bash
git clone https://github.com/mstefanski00/multivariate-time-series-anomaly-detection.git
cd multivariate-time-series-anomaly-detection
```

On **Windows**, run `start.bat` from the repository root (or `./start.bat` from PowerShell).

On **Linux/macOS**, run:

```bash
bash start.sh
```

The startup scripts create or reuse a local Python virtual environment and start Streamlit. If you already have a virtual environment and need to update its dependencies, run `python -m pip install -r requirements.txt` manually.

**Alternative manual startup** (after activating your virtual environment):

```bash
python -m pip install -r requirements.txt
python -m streamlit run src/app/app.py
```

Streamlit prints a local URL. Open it in your browser.

### Try the bundled demo

1. Select **Server SMD-10** in the sidebar.
2. Upload `data/SMD_id_10_Facility.csv`.
3. Explore **Overview**, **Sensor heatmap**, and **Sensor details**.
4. Optionally turn on **Show known anomalies** to compare model alerts with the CSV's reference labels.

Each demo CSV should be analyzed with the corresponding server model. Uploaded data needs **38 numeric sensor columns** and may include a `label` column (`0` for normal, `1` for anomaly). The input must contain at least one full time window (100 rows with the default configuration).

## Detection pipeline

```text
CSV readings (38 sensors)
         |
         v
Preprocessing + saved per-server scaler
         |
         v
Sliding windows (size=100, stride=1)
         |
         v
Pretrained LSTM autoencoder -> reconstruction
         |
         v
Per-sensor mean absolute reconstruction error (L1 / MAE)
         |
         v
Mean of the 5 largest sensor errors per window (Top-5)
         |
         v
Rolling mean over 5 consecutive anomaly scores
         |
         v
Compare with saved POT-GPD threshold -> flagged windows
         |
         v
Streamlit charts + sensor-level investigation
```

The pretrained model is used for reconstruction. The **anomaly score** is derived from reconstruction error; a larger score indicates a larger discrepancy from the model's learned behavior. During calibration, the distribution of scores from normal training data is used to set the alert threshold with **Peaks Over Threshold (POT)** and a **Generalized Pareto Distribution (GPD)** fit. For insufficient tail observations, the original calibration falls back to the maximum observed training score.

The saved default thresholds were calibrated for **Top-5** scoring. Changing Top-K or moving the threshold in the dashboard is an **exploratory what-if operation**, not a newly calibrated operating point. For comparisons with the saved thresholds, use the default Top-5 setting.

### Model and scoring settings

| Component                   | Configuration                                             |
| --------------------------- | --------------------------------------------------------- |
| Data                        | 38 sensor channels                                        |
| LSTM-AE                     | Configured hidden dimensions `[64, 32]`, latent size `16` |
| Windowing                   | Length `100`, stride `1`                                  |
| Default anomaly score       | Top-5 per-sensor L1 reconstruction error                  |
| Score smoothing             | Rolling mean, 5 windows                                   |
| Saved thresholding approach | POT-GPD, base quantile `0.98`, risk level `0.001`         |
| Visualization               | Streamlit + Plotly                                        |

## Experimental Results

The anomaly detection pipeline was evaluated as part of the original MSc thesis using **21 machines from the Server Machine Dataset (SMD)**. The evaluation focused on range-aware metrics, which are better suited to time-series anomalies spanning multiple consecutive observations than conventional point-wise classification metrics.

The final LSTM-AE pipeline, combining **Top-5 reconstruction-error aggregation, temporal smoothing, and POT-GPD thresholding**, achieved the following mean results:

| Metric                |      Score |
| --------------------- | ---------: |
| **VUS-ROC**           | **0.7443** |
| **VUS-PR**            | **0.4734** |
| Affiliation Precision |     0.2565 |
| Affiliation Recall    |     0.6362 |
| Affiliation F1        |     0.2637 |

Compared with the baseline configuration evaluated in the thesis, the final detection pipeline increased Affiliation Recall from **0.5735 to 0.6362** (+6.27 percentage points), at the expense of lower precision and F1.

This trade-off aligns with the system's **human-in-the-loop design**: prioritizing the identification of potentially anomalous periods while providing visual tools for users to investigate and validate the model's alerts.

These results were reported in the original thesis experiments. The portfolio refactoring preserves the pretrained models and inference methodology; it does not involve retraining or independently reproducing the benchmark results.

## Repository structure

```text
.
├── artifacts/
│   ├── models/                  # 22 packaged pretrained checkpoints
│   ├── scalers/                 # fitted per-server scalers
│   └── thresholds/              # saved calibration thresholds
├── configs/config.yaml         # window and model configuration
├── data/                       # 22 bundled demonstration CSVs
├── scripts/
│   ├── train_all.py             # optional training of new models
│   └── recalibrate.py           # optional L1 + Top-5 + POT-GPD calibration
├── src/
│   ├── app/                     # Streamlit UI and caching
│   ├── inference/               # loading, preprocessing, scoring, pipeline
│   ├── models/                  # LSTM autoencoder architecture
│   ├── data/                    # sliding-window utilities
│   ├── utils/                   # evaluation metrics and helpers
│   └── xai/                     # additional explanation utilities
├── tests/                       # smoke and inference-regression tests
├── start.bat                    # Windows launcher
├── start.sh                     # Unix launcher
└── requirements.txt
```

## Optional: train and calibrate a new model

The optional training script uses a revised validation procedure and is not guaranteed to reproduce the original thesis checkpoints or evaluation results.

### 1. Obtain the full dataset

The project uses the **Server Machine Dataset (SMD)** subset of the multivariate **TSB-AD-M** benchmark:

- Benchmark repository: https://github.com/TheDatumOrg/TSB-AD
- Dataset download: https://www.thedatum.org/datasets/TSB-AD-M.zip
- Dataset conventions: https://github.com/TheDatumOrg/TSB-AD/blob/main/Datasets/README.md

Extract the full SMD CSV files to `data/raw/`, keeping their original names, e.g.:

```text
data/raw/066_SMD_id_10_Facility_tr_2634_1st_2734.csv
```

Here `tr_2634` identifies the boundary of the normal training prefix; `1st_2734` records the first anomaly position in the dataset's naming convention. The training scripts expect the complete source CSVs with 38 features and a final binary-label column, **not** the shortened dashboard files in `data/`.

The full training data and newly generated artifacts are intentionally excluded from Git by `.gitignore`.

### 2. Train a model

From the repository root:

```bash
python scripts/train_all.py --machine 066_SMD_id_10_Facility_tr_2634_1st_2734
```

The optional training implementation uses **RobustScaler**, **Huber loss (`delta=1.0`)**, a chronological **80/20 train/validation split** on the normal prefix, and **validation-loss-based early stopping**. The test period is not used to select the checkpoint. Dataset SMD-22 is excluded from this training workflow due to the data issue identified in the thesis.

### 3. Calibrate its threshold

```bash
python scripts/recalibrate.py --machine 066_SMD_id_10_Facility_tr_2634_1st_2734
```

This script applies the **same L1 / Top-5 / rolling-mean scoring** as the default dashboard, and fits a POT-GPD threshold from the normal prefix. It also reports available evaluation metrics on the held-out labeled data.

Both scripts store their outputs under `artifacts/artifacts_plain/` (ignored by Git), separate from the packaged dashboard models. **New artifacts are not automatically installed into the Streamlit server selector.** This prevents unverified experiments from replacing the historical demo.

## Evaluation and verification

The repository includes implementations of **Affiliation precision/recall/F1**, **VUS-ROC**, **VUS-PR**, and conventional point-wise metrics. These are evaluation tools; the dashboard itself is intended for visual investigation, not for estimating benchmark performance from an unlabeled upload.

To run the available automated tests **without retraining**:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

The CI workflow runs on Python 3.11 and checks Python compilation and automated tests, including packaged artifact loading, a small real-data inference run, Streamlit startup, and a regression comparison against the earlier inference implementation. **CI does not retrain the 22 models or reproduce the thesis benchmark experiments.**

## Limitations

- Scores and alert thresholds are **server-specific**. Use the model corresponding to the uploaded dataset.
- The 38 channels have generic identifiers; reconstruction errors indicate suspicious sensors but **do not prove causation**.
- The interface processes CSV uploads offline; it is **not a live monitoring or alert-delivery service**.
- Ground Truth is only displayed if reference labels are present in the uploaded file and is **not used to generate the model's predictions**.
- Saved thresholds correspond to the default Top-5 scoring configuration; other Top-K settings are exploratory.
- Reproducing model training requires the original full TSB-AD-M files; no benchmark retraining is performed during setup or CI.

## Background and dataset attribution

Developed by **Mikołaj Stefański** as part of an MSc thesis on automatic anomaly detection and visualization in multivariate time series. This repository is a portfolio-oriented refactoring of the research application, with the original pretrained artifacts preserved.

The SMD data is distributed through the **TSB-AD** benchmark. Please follow the benchmark's references and the underlying dataset's usage terms when using the data in other projects.
