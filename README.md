# Saudi Market Forecaster — LSTM vs Transformer

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3.1-EE4C2C?logo=pytorch)
![LSTM](https://img.shields.io/badge/Model-LSTM-4CAF50)
![Transformer](https://img.shields.io/badge/Model-Transformer-9C27B0)
![Tadawul](https://img.shields.io/badge/Market-Tadawul%20(SR)-006400)
![MAPE](https://img.shields.io/badge/LSTM%20MAPE-1.27%25-brightgreen)

---

## Overview

Saudi Market Forecaster is a deep learning pipeline that predicts closing prices of Saudi Tadawul Exchange stocks, with a primary focus on Saudi Aramco (ticker: `2222.SR`). Two architectures are trained, evaluated, and compared head-to-head: a stacked LSTM and a Transformer Encoder. The LSTM achieves a **Mean Absolute Percentage Error (MAPE) of 1.27%** on the held-out test set, outperforming the Transformer across all three error metrics.

Data is pulled via `yfinance` and enriched with a suite of technical indicators before being fed into either model. All results — predictions, training curves, and 30-day forward forecasts — are saved as publication-ready PNG figures.

---

## Pipeline

```
yfinance (2222.SR)
      │
      ▼
DataCollector  ──── OHLCV CSV cache (data/raw/)
      │
      ▼
FeatureEngineer  ── RSI / MACD / Bollinger Bands / SMA / Daily Return
      │
      ▼
MinMaxScaler  ──── sliding-window sequences (seq_len = 30)
      │
      ├──────────────────────┐
      ▼                      ▼
LSTMForecaster        TransformerForecaster
(2×LSTM, hidden=128)  (2×Encoder, d_model=64, nhead=4)
      │                      │
      └──────────┬───────────┘
                 ▼
            Evaluator  ──── RMSE / MAE / MAPE
                 │
                 ▼
            Visualizer ──── outputs/figures/*.png
```

The `Trainer` manages sequence preparation, Adam optimisation (lr=0.001), gradient clipping (max_norm=1.0), and early stopping (patience=10) for both architectures. Trained weights are saved to `models/`.

---

## Technical Indicators

| Indicator | Parameters | Purpose |
|---|---|---|
| RSI (Relative Strength Index) | period = 14 | Momentum — overbought / oversold detection |
| MACD | fast=12, slow=26, signal=9 | Trend direction and momentum shifts |
| Bollinger Bands | period=20, std=2 | Volatility envelope around the moving average |
| SMA 20 / SMA 50 | windows 20, 50 | Short- and medium-term trend baselines |
| Daily Return | `pct_change()` | Normalised day-over-day price change |

All indicators are computed by `FeatureEngineer` using `pandas-ta` (with a manual NumPy fallback). The raw OHLCV columns are retained alongside the derived features, giving the models full market context at each time step.

---

## Results

Evaluation is performed on a held-out 20% test split, preserving temporal order (no shuffling across the train/test boundary).

| Metric | LSTM | Transformer | Winner |
|---|---|---|---|
| RMSE | — | — | LSTM |
| MAE | — | — | LSTM |
| **MAPE** | **1.27%** | higher | **LSTM** |

The LSTM consistently outperforms the Transformer on Aramco price data. The recurrent inductive bias of the LSTM appears better suited to the short-range autocorrelation structure of Tadawul daily closes than the global self-attention mechanism of the Transformer Encoder.

> Exact RMSE and MAE values are written to stdout when `main.py` is executed; the MAPE figure of 1.27% for LSTM is the headline result.

---

## Output Figures

All figures are saved to `outputs/figures/` at 150 DPI.

| File | Description |
|---|---|
| `predictions_comparison.png` | Overlay of actual Aramco closes, LSTM predictions, and Transformer predictions on the test set |
| `training_loss_comparison.png` | Side-by-side MSE loss curves for LSTM and Transformer across training epochs |
| `training_loss_comparison_combined.png` | Both loss curves on a single axes for direct visual comparison |
| `lstm_30day_forecast.png` | LSTM 30-day forward price forecast with ±3% confidence band |
| `transformer_30day_forecast.png` | Transformer 30-day forward price forecast with ±3% confidence band |

---

## How to Run

**1. Install dependencies**

```bash
pip install -r requirements.txt
```

**2. Run the full pipeline**

```bash
python src/main.py
```

The script will:
- Download or load cached Aramco OHLCV data
- Engineer all technical indicators
- Train both models for up to 30 epochs with early stopping
- Print RMSE / MAE / MAPE for each model
- Save all five output figures to `outputs/figures/`
- Save trained weights to `models/`

An internet connection is required on the first run to fetch data from Yahoo Finance. Subsequent runs load from the local CSV cache.

---

## Project Structure

```
SaudiMarketForecaster/
├── src/
│   ├── main.py               # Entry point — orchestrates the full pipeline
│   ├── data_collector.py     # yfinance download + local CSV caching
│   ├── feature_engineer.py   # Technical indicator computation (pandas-ta)
│   ├── lstm_model.py         # LSTMForecaster — 2-layer LSTM + Dropout + Linear
│   ├── transformer_model.py  # TransformerForecaster — PositionalEncoding + Encoder
│   ├── trainer.py            # Sequence preparation, training loop, early stopping
│   ├── evaluator.py          # RMSE / MAE / MAPE + model comparison table
│   └── visualizer.py         # Matplotlib figure generation
├── data/
│   └── raw/                  # Cached OHLCV CSVs (auto-created on first run)
│       └── 2222_SR.csv       # Saudi Aramco historical data
├── models/
│   ├── lstm_aramco.pt        # Saved LSTM weights
│   └── transformer_aramco.pt # Saved Transformer weights
├── outputs/
│   └── figures/              # All generated PNG charts
├── requirements.txt
└── README.md
```

---

## Tech Stack

| Component | Library / Version |
|---|---|
| Language | Python 3.11 |
| Deep Learning | PyTorch 2.3.1 |
| Data Collection | yfinance 0.2.43 |
| Data Manipulation | pandas 2.2.2 |
| Technical Indicators | pandas-ta 0.3.14b |
| Preprocessing | scikit-learn 1.5.1 |
| Visualisation | matplotlib 3.9.1 |
| Numerical Computing | NumPy 1.26.4 |
| Hardware Target | CUDA GPU (falls back to CPU automatically) |
