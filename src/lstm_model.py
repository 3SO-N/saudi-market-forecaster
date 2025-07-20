# LSTM Model — Long Short-Term Memory network for stock price forecasting
import torch
import torch.nn as nn


class LSTMForecaster(nn.Module):
    """
    Two-layer LSTM model for stock price forecasting
    Architecture: LSTM x 2 + Dropout + Linear
    """

    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.2):
        """
        Initialize the model
        input_size: number of features at each time step
        hidden_size: size of the hidden layer
        num_layers: number of LSTM layers
        dropout: dropout rate to reduce overfitting
        """
        super(LSTMForecaster, self).__init__()

        # Save model parameters
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Main LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )

        # Dropout layer
        self.dropout = nn.Dropout(dropout)

        # Final linear layer for forecasting
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        """
        Forward pass through the network
        x: input tensor of shape (batch_size, seq_len, input_size)
        Outputs: predictions of shape (batch_size, 1)
        """
        # Initialize hidden states with zeros
        batch_size = x.size(0)
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(x.device)

        # Pass through LSTM
        out, _ = self.lstm(x, (h0, c0))

        # Take only the last time step output
        out = out[:, -1, :]

        # Apply dropout
        out = self.dropout(out)

        # Final linear layer
        out = self.fc(out)

        return out
