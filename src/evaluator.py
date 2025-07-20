# Evaluator — computes performance metrics and compares models
import sys
import numpy as np
import torch

# Ensure UTF-8 encoding for printing on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')


class Evaluator:
    """Evaluation class — computes RMSE, MAE, MAPE and compares models"""

    def __init__(self):
        # Determine the device to use
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def evaluate(self, model, X_test, y_test, scaler, target_col_idx=0):
        """
        Evaluate the model on test data
        Inputs: model, test data, scaler, target column index
        Outputs: dictionary containing RMSE, MAE, MAPE and predictions
        """
        print("  Evaluating model performance on test data...")

        model.eval()
        model = model.to(self.device)

        # Convert data to Tensors
        X_tensor = torch.FloatTensor(X_test).to(self.device)

        # Get predictions
        with torch.no_grad():
            predictions_scaled = model(X_tensor).cpu().numpy().flatten()

        # Inverse transform to get original values
        actual_original = self._inverse_transform(y_test, scaler, target_col_idx)
        predicted_original = self._inverse_transform(predictions_scaled, scaler, target_col_idx)

        # Ensure values are positive (stock prices)
        actual_original = np.maximum(actual_original, 1e-10)
        predicted_original = np.maximum(predicted_original, 1e-10)

        # Compute performance metrics
        rmse = np.sqrt(np.mean((actual_original - predicted_original) ** 2))
        mae = np.mean(np.abs(actual_original - predicted_original))
        mape = np.mean(np.abs((actual_original - predicted_original) / actual_original)) * 100

        return {
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'actual': actual_original,
            'predicted': predicted_original
        }

    def _inverse_transform(self, values, scaler, target_col_idx):
        """
        Inverse transform for a single column using the scaler
        """
        # Create a dummy array with the full number of features
        n_features = scaler.scale_.shape[0]
        dummy = np.zeros((len(values), n_features))
        dummy[:, target_col_idx] = values

        # Inverse transform and keep only the target column
        return scaler.inverse_transform(dummy)[:, target_col_idx]

    def compare_models(self, lstm_metrics, transformer_metrics):
        """
        Compare LSTM and Transformer model performance and print a comparison table
        """
        print("\n" + "=" * 60)
        print("         Model Performance Comparison Table")
        print("=" * 60)
        print(f"{'Metric':<15} {'LSTM':>15} {'Transformer':>15}")
        print("-" * 60)

        for metric in ['RMSE', 'MAE', 'MAPE']:
            lstm_val = lstm_metrics[metric]
            trans_val = transformer_metrics[metric]
            unit = "%" if metric == "MAPE" else ""
            print(f"{metric:<15} {lstm_val:>14.4f}{unit} {trans_val:>14.4f}{unit}")

        print("=" * 60)

        # Determine the best model
        if lstm_metrics['RMSE'] < transformer_metrics['RMSE']:
            print("  Best model: LSTM (lower RMSE)")
        else:
            print("  Best model: Transformer (lower RMSE)")
        print("=" * 60)
