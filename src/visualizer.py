# Visualizer — produces charts for predictions and training
import sys
import os
import numpy as np

# Ensure UTF-8 encoding for printing on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')
import torch
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for saving files
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# Configure font settings for chart titles
plt.rcParams['axes.unicode_minus'] = False


class Visualizer:
    """Visualization class — generates charts and saves them as PNG files"""

    def __init__(self, figures_dir=None):
        # Initialize chart save directory
        if figures_dir is None:
            BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            figures_dir = os.path.join(BASE_DIR, "outputs", "figures")
        self.figures_dir = figures_dir
        os.makedirs(self.figures_dir, exist_ok=True)

    def plot_predictions(self, actual, lstm_pred, transformer_pred, title, save_path):
        """
        Plot comparison between actual values and predictions from both models
        """
        print(f"  Generating predictions chart: {os.path.basename(save_path)}")

        fig, ax = plt.subplots(figsize=(14, 6))

        x = range(len(actual))

        # Plot actual values and predictions
        ax.plot(x, actual, label='Actual Prices', color='black',
                linewidth=2, alpha=0.8)
        ax.plot(x, lstm_pred, label='LSTM Predictions', color='blue',
                linewidth=1.5, linestyle='--', alpha=0.8)
        ax.plot(x, transformer_pred, label='Transformer Predictions', color='red',
                linewidth=1.5, linestyle=':', alpha=0.8)

        # Configure formatting
        ax.set_title(f'{title}\nActual vs Predicted Stock Prices', fontsize=14, fontweight='bold')
        ax.set_xlabel('Trading Days', fontsize=11)
        ax.set_ylabel('Price (SAR)', fontsize=11)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        print(f"  Chart saved to: {save_path}")
        return save_path

    def plot_forecast(self, model, last_sequence, scaler, days=30,
                      save_path=None, model_name="Model", target_col_idx=0):
        """
        Plot 30-day future price forecast
        """
        if save_path is None:
            save_path = os.path.join(self.figures_dir, f"{model_name}_30day_forecast.png")

        print(f"  Generating 30-day future forecast chart: {os.path.basename(save_path)}")

        device = next(model.parameters()).device
        model.eval()

        # Generate future predictions
        forecast = []
        current_seq = last_sequence.copy()

        with torch.no_grad():
            for _ in range(days):
                x = torch.FloatTensor(current_seq).unsqueeze(0).to(device)
                pred = model(x).cpu().numpy()[0, 0]
                forecast.append(pred)

                # Update sequence by shifting
                new_row = current_seq[-1].copy()
                new_row[target_col_idx] = pred
                current_seq = np.vstack([current_seq[1:], new_row])

        # Inverse transform to get original prices
        n_features = scaler.scale_.shape[0]
        forecast_array = np.array(forecast)
        dummy = np.zeros((len(forecast_array), n_features))
        dummy[:, target_col_idx] = forecast_array
        forecast_prices = scaler.inverse_transform(dummy)[:, target_col_idx]

        # Plot forecast
        fig, ax = plt.subplots(figsize=(12, 5))

        ax.plot(range(days), forecast_prices, color='green', linewidth=2,
                marker='o', markersize=4, label=f'{model_name} - 30-Day Forecast')
        ax.fill_between(range(days),
                        forecast_prices * 0.97,
                        forecast_prices * 1.03,
                        alpha=0.2, color='green', label='Confidence Band (±3%)')

        ax.set_title(f'{model_name} — 30-Day Future Price Forecast', fontsize=14, fontweight='bold')
        ax.set_xlabel('Days Ahead', fontsize=11)
        ax.set_ylabel('Predicted Price (SAR)', fontsize=11)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        print(f"  Forecast chart saved to: {save_path}")
        return save_path

    def plot_training_loss(self, lstm_loss, transformer_loss, save_path=None):
        """
        Plot training loss curves for both models
        """
        if save_path is None:
            save_path = os.path.join(self.figures_dir, "training_loss_comparison.png")

        print(f"  Generating training loss curves chart: {os.path.basename(save_path)}")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Plot LSTM loss
        axes[0].plot(lstm_loss, color='blue', linewidth=2)
        axes[0].set_title('LSTM Training Loss', fontsize=13, fontweight='bold')
        axes[0].set_xlabel('Epoch', fontsize=11)
        axes[0].set_ylabel('MSE Loss', fontsize=11)
        axes[0].grid(True, alpha=0.3)

        # Plot Transformer loss
        axes[1].plot(transformer_loss, color='red', linewidth=2)
        axes[1].set_title('Transformer Training Loss', fontsize=13, fontweight='bold')
        axes[1].set_xlabel('Epoch', fontsize=11)
        axes[1].set_ylabel('MSE Loss', fontsize=11)
        axes[1].grid(True, alpha=0.3)

        # Plot comparison on same axis
        fig2, ax2 = plt.subplots(figsize=(12, 5))
        ax2.plot(lstm_loss, color='blue', linewidth=2, label='LSTM Loss')
        ax2.plot(transformer_loss, color='red', linewidth=2, label='Transformer Loss')
        ax2.set_title('Training Loss Comparison: LSTM vs Transformer', fontsize=13, fontweight='bold')
        ax2.set_xlabel('Epoch', fontsize=11)
        ax2.set_ylabel('MSE Loss', fontsize=11)
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

        # Save combined comparison chart
        comparison_path = save_path.replace('.png', '_combined.png')
        fig2.tight_layout()
        fig2.savefig(comparison_path, dpi=150, bbox_inches='tight')
        plt.close(fig2)

        print(f"  Loss charts saved to: {save_path}")
        return save_path
