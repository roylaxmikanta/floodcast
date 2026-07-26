# 🌊 FloodCast

> A two-stage hybrid ML pipeline for daily riverine streamflow forecasting,
> built toward real-time flood early warning across 367 river basins in India.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch)
![XGBoost](https://img.shields.io/badge/XGBoost-2.x-189AB4?style=flat-square)
![NSE](https://img.shields.io/badge/Raw%20Flow%20NSE-0.9996-brightgreen?style=flat-square)
![Stations](https://img.shields.io/badge/River%20Basins-367-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

---

## 📑 Table of Contents

1. [Overview](#-overview)
2. [The Core Problem](#-the-core-problem)
3. [Solution — Residual Learning Architecture](#-solution--residual-learning-architecture)
4. [Architecture Deep Dive](#-architecture-deep-dive)
5. [Feature Engineering](#-feature-engineering-50-features)
6. [Preprocessing Pipeline](#-preprocessing-pipeline)
7. [Training Details](#-training-details)
8. [Performance Results](#-performance-results)
9. [Per-Regime Analysis](#-per-regime-analysis)
10. [Project Structure](#-project-structure)
11. [Installation](#-installation)
12. [Quick Start — Inference](#-quick-start--inference)
13. [API Reference](#-api-reference)
14. [Model Artifacts](#-model-artifacts)
15. [Dataset](#-dataset)
16. [Legacy Version (v1)](#-legacy-version-v1)
17. [Tech Stack](#-tech-stack)
18. [Contributors](#-contributors)

---

## 🔍 Overview

**FloodCast** is a hybrid deep learning system that forecasts daily riverine streamflow and detects flood peaks with high precision across 367 river basins — with a **single unified model**, no station-specific tuning required.

It combines a **Long Short-Term Memory (LSTM) neural network** with an **XGBoost residual corrector** to overcome the fundamental limitation of single-model forecasting: the tendency to underpredict rare, extreme flood events.

**Key highlights:**

- 🎯 **Flood peak accuracy** — Top 5% peaks predicted with only **0.69% peak percentage error (PPE)**
- 📡 **Multi-basin generalization** — One model covers all 367 stations; worst station NSE = **0.9669**
- ⚙️ **Production-ready** — `StreamflowPredictor` class handles full preprocessing to final output in one call
- 🌿 **Physically informed** — Features encode real hydrology: routing lags, soil saturation, basin morphology, monsoon dynamics

---

## 🚨 The Core Problem

Most rivers are calm **95% of the time**. Flood peaks — the events that cause casualties and infrastructure loss — are statistically rare.

A naive neural network trained on this imbalanced data exhibits a well-known failure mode:

> **"Average-correct" bias** — The model learns to predict normal flows accurately while systematically **underpredicting extreme events**, precisely when accuracy is most critical.

| Problem | Effect |
|---|---|
| Rare flood peaks in training data | Model biased toward the common low-flow regime |
| Single-model capacity constraints | Cannot simultaneously capture slow baseflow dynamics AND sharp flood spikes |
| Standard loss functions (MSE/MAE) | Do not explicitly penalize underprediction of high-magnitude events |

---

## 💡 Solution — Residual Learning Architecture

FloodCast solves this with a **two-stage residual ensemble**:

```
Stage 1 — LSTM      →  learns temporal dynamics from 15-day sequences  →  baseline prediction
Stage 2 — XGBoost   →  learns the LSTM's systematic error patterns     →  correction term

Final Prediction  =  LSTM Output  +  XGBoost Correction
```

**Why this works:**

- The **LSTM** specializes in sequential memory: monsoon build-up, multi-day rainfall accumulation, upstream flow propagation
- The **XGBoost corrector** specializes in what the LSTM gets wrong: it sees the LSTM's own hidden state *plus* static basin properties (slope, land cover, upstream area, routing lags) that the LSTM cannot easily memorize across stations
- Together, they cover the full spectrum from slow baseflow to rapid flood peaks

**NSE improves from 0.43 → 0.92** on the delta target. All 367 stations reach NSE > **0.96**.

---

## 🏗️ Architecture Deep Dive

### Stage 1 — FloodLSTM (`src/flood_lstm.py`)

```
Input      →  Tensor [Batch × 15 timesteps × 32 dynamic features]
               ↓
           nn.LSTM(input=32, hidden=256, layers=2, dropout=0.2, bidirectional=False)
               ↓
           Extract last timestep hidden state  →  shape (Batch, 256)
               ↓
           LayerNorm(256)
               ↓
           Dropout(0.2)
               ↓
           Linear(256 → 128)  +  GELU activation
               ↓
           Dropout(0.2)
               ↓
           Linear(128 → 1)
               ↓
Output     →  lstm_pred_scaled (scalar)  +  last_normed hidden (256-dim, for XGBoost)
```

**Design decisions:**

| Choice | Reason |
|---|---|
| **LayerNorm** after LSTM | More stable than BatchNorm for variable-length sequences and small batch sizes |
| **GELU** activation | Smoother gradient landscape than ReLU for continuous regression targets |
| **Unidirectional** LSTM | Strictly causal — no future data leakage during inference |
| **`return_hidden=True`** mode | Exposes the 256-dim normalized hidden state as a rich feature for Stage 2 |

---

### Stage 2 — XGBoost Residual Corrector (`models/flood_xgb_corrector.json`)

```
Input      →  x_flat (42 engineered features)  concatenated with  LSTM hidden state (256-dim)
               →  Total input vector: shape (298,)
               ↓
           XGBRegressor  [best iteration: 313 / 1000]
               ↓
Output     →  xgb_correction_scaled  (residual in standardized delta space)
```

**Design decisions:**

| Choice | Reason |
|---|---|
| **LSTM hidden state as input** | XGBoost sees what the LSTM "understood" — allowing it to correct based on LSTM confidence |
| **Trained on residuals** | Target is `actual_delta_scaled − lstm_pred_scaled`, not the raw flow |
| **Scaled delta space** | Prevents large-magnitude events from dominating gradient updates |
| **Static basin features included** | Slope, land cover, routing lags — time-invariant but station-specific signals |

---

### Complete Inference Flow

```
Raw DataFrame (15 rows × raw feature columns)
        ↓
  [Step 1]  Yeo-Johnson transform   →  8 skewed columns  →  rename with _yj suffix
  [Step 2]  MinMax scale            →  10 antecedent / soil columns  →  range [0, 1]
  [Step 3]  Standard scale          →  15 delta / static / routing columns  →  (μ=0, σ=1)
        ↓
  [Step 4]  Slice dynamic_cols (32) across all 15 rows  →  x_dynamic: shape (15, 32)
  [Step 5]  Slice flat_cols (42) from last row only     →  x_flat: shape (42,)
        ↓
  [Step 6]  LSTM forward pass:
              x_dynamic → LSTM → lstm_pred_scaled  +  hidden (256-dim)
        ↓
  [Step 7]  XGBoost forward pass:
              concat(x_flat, hidden) → XGBoost → xgb_correction_scaled
        ↓
  [Step 8]  Combine:
              hybrid_delta_scaled = lstm_pred_scaled + xgb_correction_scaled
        ↓
  [Step 9]  Inverse transform:
              raw_delta = target_scaler.inverse_transform([[hybrid_delta_scaled]])
        ↓
  [Step 10] Final prediction:
              pred_raw_streamflow = prev_raw_streamflow + raw_delta   (m³/s)
```

---

## 🧬 Feature Engineering (50+ Features)

### Dynamic Features (32) — LSTM input, 15-day sliding window

| Category | Feature | Description |
|---|---|---|
| **Rainfall** | `rainfall_mm_log` | Log-transformed daily station rainfall |
| | `rainfall_mm_log_delta` | Day-over-day change in log rainfall |
| | `upstream_rain_mean_yj` | Yeo-Johnson mean upstream rainfall |
| | `weighted_upstream_rain_yj` | Distance-weighted upstream rainfall (YJ) |
| | `upstream_rain_lagged_dist_sink` | Upstream rain lagged by routing distance to outlet |
| **Antecedent Moisture** | `antecedent_rain_3d_sum` | 3-day cumulative rainfall |
| | `antecedent_rain_7d_sum` | 7-day cumulative rainfall |
| | `antecedent_rain_15d_sum` | 15-day cumulative rainfall |
| | `antecedent_rain_30d_sum` | 30-day cumulative rainfall |
| | `antecedent_rain_60d` | 60-day cumulative rainfall |
| | `antecedent_rain_ewm` | Exponentially weighted moving average of rainfall |
| | `antecedent_rain_30d_sum_log` | Log of 30-day cumulative rainfall |
| | `soil_saturation_score` | Composite soil wetness index |
| **Upstream Flow** | `upstream_weighted_streamflow_log` | Log of distance-weighted upstream streamflow |
| | `upstream_lag1_streamflow_log_delta` | 1-day lagged upstream flow delta |
| | `upstream_lag2_streamflow_log_delta` | 2-day lagged upstream flow delta |
| | `upstream_weighted_streamflow_log_delta` | Delta of weighted upstream log-flow |
| **Seasonal / Temporal** | `month_sin`, `month_cos` | Cyclical month encoding |
| | `doy_sin`, `doy_cos` | Cyclical day-of-year encoding |
| | `monsoon_intensity` | Intensity index during active monsoon period |
| | `monsoon_cumulative_rain` | Cumulative rainfall since monsoon onset |
| | `is_post_monsoon_saturated` | Binary flag for post-monsoon soil saturation state |
| **Flow Dynamics** | `flow_rate_of_change` | Rate of streamflow rise / recession |
| | `estimated_return_period` | Statistical return period of the current flow magnitude |
| **Interactions (YJ)** | `rain_slope_interaction_yj` | Rainfall × terrain slope |
| | `rain_urban_interaction_yj` | Rainfall × urban land cover fraction |
| | `rain_basin_size_interaction_yj` | Rainfall × upstream catchment area |
| | `rain_monthly_swc_interaction_yj` | Rainfall × monthly soil water content |
| | `uparea_upstream_rain_interaction_yj` | Basin area × upstream rainfall |
| | `antecedent_saturation_interaction` | Antecedent rainfall × soil saturation score |

---

### Flat Features (42) — XGBoost input, last timestep only

All 32 dynamic features from the final timestep, **plus** the following static basin attributes:

| Feature | Description |
|---|---|
| `UP_AREA_yj` | Upstream catchment area (Yeo-Johnson transformed) |
| `DIST_SINK` | Distance from the gauging station to the river mouth (km) |
| `slp_dg` | Mean basin slope in degrees |
| `slp_dg_uav` | UAV-resolution slope estimate |
| `for_pc` | Forest cover as a percentage of basin area |
| `urb_pc` | Urban area as a percentage of basin area |
| `attenuation_factor` | Flow attenuation coefficient derived from routing model |
| `flow_velocity_km_per_day` | Estimated lateral flow propagation velocity |
| `upstream_lag1_days` | Travel time from nearest upstream gauge (days) |
| `upstream_lag2_days` | Travel time from second upstream gauge (days) |

---

## ⚙️ Preprocessing Pipeline

> ⚠️ **All scalers were fit exclusively on the training split.** This is critical to prevent data leakage from the validation or test periods.

| Scaler | File | Type | Columns |
|---|---|---|---|
| **Yeo-Johnson Transformer** | `yj_transformer.pkl` | `PowerTransformer(method='yeo-johnson', standardize=True)` | 8 skewed raw cols (basin area, rainfall interactions, upstream rain) |
| **MinMax Scaler** | `mm_scaler.pkl` | `MinMaxScaler()` | 10 antecedent rainfall + soil saturation cols → [0, 1] |
| **Feature Scaler** | `feature_scaler.pkl` | `StandardScaler()` | 15 delta, static basin, and routing cols → (μ=0, σ=1) |
| **Target Scaler** | `target_scaler.pkl` | `StandardScaler()` | `streamflow_delta` (μ=0.0108, σ=144.7006) — **inverse only at inference** |

### Mandatory Preprocessing Order

```
Step 1  →  yj_transformer.transform(raw_cols)   →  rename columns to _yj suffix
Step 2  →  mm_scaler.transform(antecedent_cols)
Step 3  →  feature_scaler.transform(delta_static_routing_cols)
Step 4  →  extract dynamic_cols (32) across all 15 rows   →  x_dynamic (15, 32)
Step 5  →  extract flat_cols (42) from last row only       →  x_flat (42,)
```

---

## 🛠️ Training Details

### LSTM

| Hyperparameter | Value |
|---|---|
| Architecture | 2-layer LSTM · hidden size 256 · dropout 0.2 |
| Input sequence length | 15 days |
| Input features (dynamic) | 32 |
| Optimizer | AdamW · `lr=2e-3` · `weight_decay=1e-3` |
| LR Schedule | OneCycleLR — 30% linear warmup → cosine decay |
| Loss function | 60% Huber (δ=1.0) + 40% MAE · inverse-magnitude weighted |
| Numerical precision | Mixed precision (AMP — `torch.cuda.amp`) |
| Gradient clipping | max norm = 1.0 |
| Early stopping | patience = 10 epochs |
| Best epoch | 4 / 16 |
| Hardware | 2× NVIDIA Tesla T4 GPU (Kaggle) |

**Loss rationale:**

- **Huber loss** is robust to outliers while still penalizing large deviations more than MAE
- **MAE component** keeps absolute magnitude accuracy sharp
- **Inverse-magnitude weighting** amplifies the contribution of high-flow samples to counteract the natural class imbalance in training data

### XGBoost

| Hyperparameter | Value |
|---|---|
| Input dimension | 42 flat features + 256 LSTM hidden dims = **298 total** |
| Training target | LSTM residual — `actual_delta_scaled − lstm_pred_scaled` |
| Max boosting rounds | 1000 |
| Best iteration | **313** |

---

## 📊 Performance Results

### Overall Metrics

| Metric | LSTM Only | **Hybrid LSTM + XGBoost** |
|---|---|---|
| NSE (delta target) | 0.4265 | **0.9227** |
| RMSE (delta) | 0.8663 | **0.3180** |
| MAE (delta) | 0.2356 | **0.0564** |
| Raw Flow NSE | — | **0.9996** |
| KGE (Kling-Gupta Efficiency) | — | **0.9993** |
| Median per-station NSE | — | **0.9990** |
| Worst-station NSE | — | **0.9669** |
| Flood Peak Error (PPE, top 5%) | — | **0.69%** |

> All **367 stations** achieve NSE > 0.96 with the hybrid model. No station-specific fine-tuning was applied.

---

## 📈 Per-Regime Analysis

| Regime | Sample Count | LSTM NSE | Hybrid NSE | Gain |
|---|---|---|---|---|
| **Baseflow** (delta < 0.5) | 547,109 | −0.030 | 0.898 | **+0.928** |
| **Rising limb** (delta 0.5–2.0) | 68,693 | 0.423 | 0.982 | **+0.558** |
| **Flood peak** (delta > 2.0) | 26,962 | 0.417 | 0.915 | **+0.498** |

> The standalone LSTM achieves **negative NSE on baseflow** — worse than a simple mean predictor — underscoring how essential the XGBoost corrector is across all regimes, not just at flood peaks.

---

## 📁 Project Structure

```
floodcast/
│
├── src/
│   ├── flood_lstm.py             # FloodLSTM — PyTorch nn.Module definition
│   └── predictor.py              # StreamflowPredictor — full inference API
│
├── models/
│   ├── best_flood_lstm.pt        # Trained LSTM checkpoint (model_state + epoch)
│   ├── flood_xgb_corrector.json  # Serialized XGBoost residual corrector
│   └── model_config.json         # Architecture config, feature lists, scaler metadata
│
├── scalers/
│   ├── yj_transformer.pkl        # PowerTransformer — Yeo-Johnson (8 raw cols)
│   ├── mm_scaler.pkl             # MinMaxScaler — antecedent / soil cols
│   ├── feature_scaler.pkl        # StandardScaler — delta / static / routing cols
│   └── target_scaler.pkl         # StandardScaler — streamflow_delta (inverse only)
│
├── notebooks/
│   └── streamflow-pred-nb.ipynb  # Full end-to-end training notebook (Kaggle, 2× T4)
│
├── legacy_v1/                    # Earlier district-level classification system
│   ├── Model/
│   │   ├── Core/
│   │   │   ├── lgb_sentinel.pkl       # LightGBM high-recall sentinel model
│   │   │   ├── xgb_confirmator.pkl    # XGBoost high-precision confirmatory model
│   │   │   ├── feature_schema.json
│   │   │   ├── thresholds.json
│   │   │   └── predict.py
│   │   └── Model_Final_ver.ipynb
│   ├── requirements.txt
│   └── README.md
│
├── sample_io.json                # Verified sample inputs + expected outputs for testing
└── README.md
```

---

## 📦 Installation

### Requirements

- Python 3.10+
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/roylaxmikanta/floodcast.git
cd floodcast

# 2. Install PyTorch (CPU)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 3. Install remaining dependencies
pip install xgboost scikit-learn pandas numpy joblib
```

> For GPU inference, replace the PyTorch install URL with the appropriate CUDA build from [pytorch.org/get-started](https://pytorch.org/get-started/locally/).

---

## 🚀 Quick Start — Inference

### Option A — Raw DataFrame Input *(Recommended)*

Use this in production backends. The predictor handles all preprocessing internally.

```python
from src.predictor import StreamflowPredictor
import pandas as pd

# Initialise — loads all models and scalers automatically
predictor = StreamflowPredictor(deploy_dir="./", device="cpu")

# Prepare a 15-row DataFrame of RAW (unscaled) feature values
# Rows must be in chronological order; the last row is the prediction timestep
df_window = pd.DataFrame(...)          # shape: (15, <raw feature columns>)
prev_streamflow = 142.7                # observed flow at t-1 in m³/s

result = predictor.predict_from_raw(df_window, prev_streamflow)
print(result)
```

**Example output:**

```json
{
  "pred_raw_streamflow":    154.3,
  "pred_delta_raw":          11.6,
  "lstm_pred_scaled":        0.0812,
  "xgb_correction_scaled":  -0.0034,
  "hybrid_delta_scaled":     0.0778
}
```

---

### Option B — Pre-processed Arrays

Use when arrays are already scaled (e.g., replaying from `sample_io.json`).

```python
import numpy as np
from src.predictor import StreamflowPredictor

predictor = StreamflowPredictor(deploy_dir="./", device="cpu")

x_dynamic = np.load("x_dynamic.npy")   # shape: (15, 32) — already preprocessed
x_flat    = np.load("x_flat.npy")      # shape: (42,)    — already preprocessed

result = predictor.predict(x_dynamic, x_flat, prev_raw_streamflow=142.7)
print(result)
```

---

### Validate Against sample_io.json

```python
import json
import numpy as np
from src.predictor import StreamflowPredictor

predictor = StreamflowPredictor(deploy_dir="./", device="cpu")

with open("sample_io.json") as f:
    samples = json.load(f)

for s in samples[:5]:
    x_dyn  = np.array(s["x_dynamic_sample"], dtype=np.float32)
    x_flt  = np.array(s["x_flat_sample"],    dtype=np.float32)
    prev   = s["prev_raw_streamflow"]
    result = predictor.predict(x_dyn, x_flt, prev)
    print(f"Station {s['station_id']:>3d}  |  predicted = {result['pred_raw_streamflow']:.2f} m³/s")
```

---

## 📖 API Reference

### `StreamflowPredictor(deploy_dir, device="cpu")`

Loads all models and scalers from `deploy_dir`. Prints a readiness summary on init.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `deploy_dir` | `str` | — | Directory containing `models/`, `scalers/`, `model_config.json` |
| `device` | `str` | `"cpu"` | `"cpu"` or `"cuda"` |

---

#### `.predict_from_raw(df_window, prev_raw_streamflow) → dict`

Full pipeline: raw DataFrame → preprocessing → prediction.

| Parameter | Type | Shape | Description |
|---|---|---|---|
| `df_window` | `pd.DataFrame` | `(15, raw_cols)` | Chronological window of raw (unscaled) feature values |
| `prev_raw_streamflow` | `float` | scalar | Observed streamflow at t−1 in m³/s |

---

#### `.predict(x_dynamic, x_flat, prev_raw_streamflow) → dict`

Skips preprocessing — use pre-scaled arrays directly.

| Parameter | Type | Shape | Description |
|---|---|---|---|
| `x_dynamic` | `np.ndarray` | `(15, 32)` | Already-scaled dynamic feature sequence |
| `x_flat` | `np.ndarray` | `(42,)` | Already-scaled flat features (last timestep) |
| `prev_raw_streamflow` | `float` | scalar | Observed streamflow at t−1 in m³/s |

---

#### `.preprocess(df_window) → (x_dynamic, x_flat)`

Applies all 3 scalers to a raw DataFrame and returns arrays ready for model input.

| Parameter | Type | Shape |
|---|---|---|
| `df_window` | `pd.DataFrame` | `(15, raw_feature_cols)` |

**Returns:** `(x_dynamic: np.ndarray (15, 32), x_flat: np.ndarray (42,))`

---

#### Return Dictionary Keys (all methods)

| Key | Unit | Description |
|---|---|---|
| `pred_raw_streamflow` | m³/s | Final streamflow forecast |
| `pred_delta_raw` | m³/s | Day-over-day change |
| `lstm_pred_scaled` | — | LSTM output in scaled delta space |
| `xgb_correction_scaled` | — | XGBoost correction in scaled delta space |
| `hybrid_delta_scaled` | — | Combined prediction in scaled delta space |

---

## 🗄️ Model Artifacts

| File | Location | Size | Description |
|---|---|---|---|
| `best_flood_lstm.pt` | `models/` | — | PyTorch checkpoint: `model_state` dict + epoch metadata |
| `flood_xgb_corrector.json` | `models/` | ~1.1 MB | XGBoost booster in JSON format |
| `model_config.json` | `models/` | ~5.6 KB | Architecture params, dynamic/flat column lists, scaler metadata, inference notes |
| `yj_transformer.pkl` | `scalers/` | ~1.7 KB | Scikit-learn `PowerTransformer` (Yeo-Johnson, standardized) |
| `mm_scaler.pkl` | `scalers/` | ~1.8 KB | Scikit-learn `MinMaxScaler` |
| `feature_scaler.pkl` | `scalers/` | ~1.7 KB | Scikit-learn `StandardScaler` (delta / static / routing) |
| `target_scaler.pkl` | `scalers/` | ~895 B | Scikit-learn `StandardScaler` (streamflow_delta, inverse-only) |

> ⚠️ **Never refit these scalers on new data** without retraining the full pipeline from scratch. Column order in `model_config.json` is canonical and must not change.

---

## 📂 Dataset

The full dataset was created and processed on **Kaggle**, covering **367 river basins across India**.

**Data sources combined:**

- Daily streamflow observations from hydrological gauging stations
- Gridded rainfall (IMD / CHIRPS)
- Basin morphology attributes (GIS-derived: catchment area, slope, land cover, distance to outlet)
- Upstream network topology for routing lag estimation

**Split strategy:** Strictly chronological train / validation / test split — no shuffling, to prevent temporal leakage.

> The processed Kaggle dataset link will be added here once published. Raw data cannot be shared due to source restrictions.

---

## 🏛️ Legacy Version (v1)

The `legacy_v1/` folder contains an earlier **district-level flood classification** system developed as the v1 prototype:

| Stage | Model | Purpose |
|---|---|---|
| **Stage 1 — Sentinel** | LightGBM | High-recall early flagging of flood-risk situations |
| **Stage 2 — Confirmatory** | XGBoost | High-precision confirmation to suppress false alarms |

This system operated on **binary flood / no-flood classification** at the administrative district level, using static topography, soil type, land-use data, and dynamic rainfall signals with a threshold-based alert mechanism.

FloodCast v2 (this repository) supersedes it by shifting to **continuous streamflow regression** at the gauging station level, delivering substantially higher accuracy and operational utility.

---

## 🧰 Tech Stack

| Category | Technology |
|---|---|
| Deep Learning | PyTorch 2.x · `torch.cuda.amp` mixed precision |
| Gradient Boosting | XGBoost 2.x |
| Data Wrangling | Pandas · NumPy |
| Preprocessing | Scikit-learn — `PowerTransformer`, `MinMaxScaler`, `StandardScaler` |
| Serialization | Joblib (scalers) · JSON (XGBoost + config) |
| Training Platform | Kaggle Notebooks — 2× NVIDIA Tesla T4 GPU |
| Language | Python 3.10+ |

---

## 👥 Contributors

This project was jointly developed by:

| Name | Contribution |
|---|---|
| **Laxmikanta Roy** | Project Lead · Architecture Design · Feature Engineering |
| **Sridip Basu** | Model Development · Training Pipeline |
| **Harsh Jain** | Data Processing · Evaluation & Analysis |

---

*Built with the goal of giving communities earlier, more accurate flood warnings.*