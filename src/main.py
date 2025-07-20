# Main Program — Saudi Tadawul stock price forecasting system
# Performs data collection, feature engineering, training, evaluation, and visualization
import sys

# Ensure UTF-8 encoding for printing on Windows — must be first
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import os
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

# Add src directory to search path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_collector import DataCollector
from feature_engineer import FeatureEngineer
from lstm_model import LSTMForecaster
from transformer_model import TransformerForecaster
from trainer import Trainer
from evaluator import Evaluator
from visualizer import Visualizer

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR = os.path.join(BASE_DIR, "outputs", "figures")

# Main parameters
SYMBOL = '2222.SR'       # Aramco stock — most reliable
SEQ_LEN = 30             # Time sequence length
EPOCHS = 30              # Number of training epochs
BATCH_SIZE = 32          # Batch size
TRAIN_RATIO = 0.8        # Training data ratio


def main():
    """Main function — run the full forecasting pipeline"""

    print("\n" + "=" * 65)
    print("   Saudi Tadawul Stock Price Forecasting System")
    print("   Saudi Market Forecaster — LSTM & Transformer")
    print("=" * 65)

    # ===== Stage 1: Data Collection =====
    print("\n[1/6] Collecting Aramco stock data (2222.SR)...")
    collector = DataCollector()
    df_raw = collector.load_or_fetch(SYMBOL, period='2y')

    if df_raw is None or df_raw.empty:
        print("  Failed to load data — retrying with a longer period...")
        df_raw = collector.load_or_fetch(SYMBOL, period='5y')

    if df_raw is None or df_raw.empty:
        print("  Critical error: Cannot load stock data. Check internet connection.")
        sys.exit(1)

    print(f"  Raw data: {len(df_raw)} rows, {len(df_raw.columns)} columns")
    print(f"  Time period: from {df_raw.index[0].date()} to {df_raw.index[-1].date()}")

    # ===== Stage 2: Feature Engineering =====
    print("\n[2/6] Adding technical indicators...")
    engineer = FeatureEngineer()
    df_featured = engineer.add_features(df_raw)

    if len(df_featured) < SEQ_LEN * 3:
        print(f"  Warning: Insufficient data ({len(df_featured)} rows). Results may be inaccurate.")

    # ===== Stage 3: Scaling and Sequence Preparation =====
    print("\n[3/6] Scaling data and preparing sequences...")

    # Scale using MinMaxScaler
    scaler = MinMaxScaler(feature_range=(0, 1))
    df_scaled_values = scaler.fit_transform(df_featured.values)

    import pandas as pd
    df_scaled = pd.DataFrame(
        df_scaled_values,
        columns=df_featured.columns,
        index=df_featured.index
    )

    # Index of the Close column for later use
    target_col = 'Close'
    target_col_idx = df_featured.columns.get_loc(target_col)
    print(f"  Target column '{target_col}' index: {target_col_idx}")

    # Prepare sequences
    trainer = Trainer()
    X, y = trainer.prepare_sequences(df_scaled, target_col=target_col, seq_len=SEQ_LEN)

    # 80/20 split while preserving temporal order
    split_idx = int(len(X) * TRAIN_RATIO)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    print(f"  Training data: {X_train.shape} | Test data: {X_test.shape}")

    # Number of features
    input_size = X_train.shape[2]
    print(f"  Number of features (input_size): {input_size}")

    # ===== Stage 4: Train LSTM =====
    print("\n[4/6] Training LSTM model...")
    lstm_model = LSTMForecaster(
        input_size=input_size,
        hidden_size=128,
        num_layers=2,
        dropout=0.2
    )

    lstm_model, lstm_loss = trainer.train_model(
        lstm_model, X_train, y_train,
        epochs=EPOCHS,
        lr=0.001,
        batch_size=BATCH_SIZE,
        model_name="lstm_aramco"
    )

    # ===== Stage 5: Train Transformer =====
    print("\n[5/6] Training Transformer model...")
    transformer_model = TransformerForecaster(
        input_size=input_size,
        d_model=64,
        nhead=4,
        num_layers=2,
        dropout=0.1
    )

    transformer_model, transformer_loss = trainer.train_model(
        transformer_model, X_train, y_train,
        epochs=EPOCHS,
        lr=0.001,
        batch_size=BATCH_SIZE,
        model_name="transformer_aramco"
    )

    # ===== Stage 6: Evaluation and Visualization =====
    print("\n[6/6] Evaluating models and generating charts...")

    evaluator = Evaluator()
    visualizer = Visualizer(figures_dir=FIGURES_DIR)

    # Evaluate LSTM
    print("\n  Evaluating LSTM:")
    lstm_metrics = evaluator.evaluate(
        lstm_model, X_test, y_test, scaler, target_col_idx
    )
    print(f"  LSTM — RMSE: {lstm_metrics['RMSE']:.4f} | MAE: {lstm_metrics['MAE']:.4f} | MAPE: {lstm_metrics['MAPE']:.2f}%")

    # Evaluate Transformer
    print("\n  Evaluating Transformer:")
    transformer_metrics = evaluator.evaluate(
        transformer_model, X_test, y_test, scaler, target_col_idx
    )
    print(f"  Transformer — RMSE: {transformer_metrics['RMSE']:.4f} | MAE: {transformer_metrics['MAE']:.4f} | MAPE: {transformer_metrics['MAPE']:.2f}%")

    # Comparison table
    evaluator.compare_models(lstm_metrics, transformer_metrics)

    # ===== Generate Charts =====
    print("\n  Generating charts...")

    # 1. Plot predictions vs actual values
    predictions_path = os.path.join(FIGURES_DIR, "predictions_comparison.png")
    visualizer.plot_predictions(
        actual=lstm_metrics['actual'],
        lstm_pred=lstm_metrics['predicted'],
        transformer_pred=transformer_metrics['predicted'],
        title=f"Aramco ({SYMBOL}) — LSTM vs Transformer",
        save_path=predictions_path
    )

    # 2. Plot training loss curves
    loss_path = os.path.join(FIGURES_DIR, "training_loss_comparison.png")
    visualizer.plot_training_loss(
        lstm_loss=lstm_loss,
        transformer_loss=transformer_loss,
        save_path=loss_path
    )

    # 3. Plot 30-day future forecast — LSTM
    last_seq = X_test[-1]  # last known sequence
    lstm_forecast_path = os.path.join(FIGURES_DIR, "lstm_30day_forecast.png")
    visualizer.plot_forecast(
        model=lstm_model,
        last_sequence=last_seq,
        scaler=scaler,
        days=30,
        save_path=lstm_forecast_path,
        model_name="LSTM",
        target_col_idx=target_col_idx
    )

    # 4. Plot 30-day future forecast — Transformer
    transformer_forecast_path = os.path.join(FIGURES_DIR, "transformer_30day_forecast.png")
    visualizer.plot_forecast(
        model=transformer_model,
        last_sequence=last_seq,
        scaler=scaler,
        days=30,
        save_path=transformer_forecast_path,
        model_name="Transformer",
        target_col_idx=target_col_idx
    )

    # ===== Results Summary =====
    print("\n" + "=" * 65)
    print("   Run completed successfully — Results Summary")
    print("=" * 65)
    print(f"  Analyzed stock: Saudi Aramco ({SYMBOL})")
    print(f"  Training days: {len(X_train)}")
    print(f"  Test days: {len(X_test)}")
    print(f"\n  Charts saved in: {FIGURES_DIR}")

    # List generated files
    saved_files = []
    for fname in os.listdir(FIGURES_DIR):
        if fname.endswith('.png'):
            fpath = os.path.join(FIGURES_DIR, fname)
            fsize = os.path.getsize(fpath) / 1024
            saved_files.append((fname, fsize))
            print(f"    - {fname} ({fsize:.1f} KB)")

    print(f"\n  Total saved charts: {len(saved_files)} PNG files")
    print("=" * 65)


if __name__ == "__main__":
    main()
