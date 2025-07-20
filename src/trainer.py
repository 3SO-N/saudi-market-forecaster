# Trainer — handles data preparation and model training
import sys
import os
import numpy as np

# Ensure UTF-8 encoding for printing on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Base path for saving models
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")


class Trainer:
    """Training class — data preparation and model training with early stopping"""

    def __init__(self, models_dir=MODELS_DIR):
        # Initialize model save directory
        self.models_dir = models_dir
        os.makedirs(self.models_dir, exist_ok=True)

        # Determine device to use (GPU or CPU)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"  Training device: {self.device}")

    def prepare_sequences(self, df, target_col='Close', seq_len=30):
        """
        Prepare time sequences for training
        Inputs: scaled DataFrame, target column, sequence length
        Outputs: X (features), y (target values) as numpy arrays
        """
        print(f"  Preparing sequences of length {seq_len}...")

        # Verify target column exists
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found")

        values = df.values
        target_idx = df.columns.get_loc(target_col)

        X, y = [], []

        # Create sequences with sliding window
        for i in range(len(values) - seq_len):
            X.append(values[i:i + seq_len])
            y.append(values[i + seq_len, target_idx])

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32)

        print(f"  Dataset size: X={X.shape}, y={y.shape}")
        return X, y

    def train_model(self, model, X_train, y_train, epochs=30, lr=0.001,
                    batch_size=32, model_name="model"):
        """
        Train the model with early stopping
        Inputs: model, training data, training parameters
        Outputs: trained model and loss history
        """
        print(f"\n  Starting model training: {model_name}")
        print(f"  Epochs: {epochs} | Learning rate: {lr} | Batch size: {batch_size}")

        # Move model to appropriate device
        model = model.to(self.device)

        # Convert data to Tensors
        X_tensor = torch.FloatTensor(X_train).to(self.device)
        y_tensor = torch.FloatTensor(y_train).unsqueeze(1).to(self.device)

        # Create DataLoader
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # Optimizer and loss function
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.MSELoss()

        # Early stopping variables
        best_loss = float('inf')
        patience = 10
        patience_counter = 0
        best_model_state = None
        loss_history = []

        # Training loop
        for epoch in range(epochs):
            model.train()
            epoch_loss = 0.0
            num_batches = 0

            for X_batch, y_batch in loader:
                optimizer.zero_grad()
                predictions = model(X_batch)
                loss = criterion(predictions, y_batch)
                loss.backward()
                # Clip gradients to prevent explosion
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item()
                num_batches += 1

            avg_loss = epoch_loss / num_batches
            loss_history.append(avg_loss)

            # Print progress every 10 epochs
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch [{epoch + 1}/{epochs}] | Loss: {avg_loss:.6f}")

            # Check early stopping
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
                best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"  Early stopping at epoch {epoch + 1} — loss did not improve")
                    break

        # Restore best model state
        if best_model_state is not None:
            model.load_state_dict(best_model_state)

        # Save model
        model_path = os.path.join(self.models_dir, f"{model_name}.pt")
        torch.save(model.state_dict(), model_path)
        print(f"  Model saved to: {model_path}")
        print(f"  Best loss achieved: {best_loss:.6f}")

        return model, loss_history
