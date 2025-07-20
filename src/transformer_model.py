# Transformer Model — Transformer Encoder for stock price forecasting
import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """Positional encoding layer to add temporal order information"""

    def __init__(self, d_model, dropout=0.1, max_len=500):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Compute positional encoding using sine and cosine
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Add batch dimension

        # Register encoding as a fixed buffer that does not change during training
        self.register_buffer('pe', pe)

    def forward(self, x):
        """Add positional encoding to inputs"""
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerForecaster(nn.Module):
    """
    Transformer Encoder model for stock price forecasting
    Architecture: Embedding + PositionalEncoding + TransformerEncoder x 2 + Linear
    """

    def __init__(self, input_size, d_model=64, nhead=4, num_layers=2, dropout=0.1):
        """
        Initialize the model
        input_size: number of features at each time step
        d_model: transformer model dimension
        nhead: number of attention heads
        num_layers: number of encoder layers
        dropout: dropout rate
        """
        super(TransformerForecaster, self).__init__()

        # Projection layer from input_size to d_model
        self.input_projection = nn.Linear(input_size, d_model)

        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, dropout)

        # Transformer encoder layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Final linear layer
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x):
        """
        Forward pass through the network
        x: input tensor of shape (batch_size, seq_len, input_size)
        Outputs: predictions of shape (batch_size, 1)
        """
        # Project features to d_model space
        x = self.input_projection(x)

        # Add positional encoding
        x = self.pos_encoding(x)

        # Pass through transformer encoder
        x = self.transformer_encoder(x)

        # Take last time step
        x = x[:, -1, :]

        # Final layer
        out = self.fc(x)

        return out
