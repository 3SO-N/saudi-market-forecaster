# Feature Engineer — adds technical indicators to data using the pandas-ta library
import sys
import pandas as pd
import numpy as np

# Ensure UTF-8 encoding for printing on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

try:
    import pandas_ta as ta
    PANDAS_TA_AVAILABLE = True
except ImportError:
    PANDAS_TA_AVAILABLE = False
    print("  Warning: pandas-ta library is not available, indicators will be calculated manually")


class FeatureEngineer:
    """Feature engineering class — adds technical indicators to raw data"""

    def add_features(self, df):
        """
        Add technical indicators to a DataFrame
        Inputs: DataFrame containing OHLCV
        Outputs: DataFrame with additional features
        """
        print("  Adding technical indicators...")
        df = df.copy()

        # Ensure Close column exists
        if 'Close' not in df.columns:
            raise ValueError("Close column not found in data")

        if PANDAS_TA_AVAILABLE:
            df = self._add_features_with_pandas_ta(df)
        else:
            df = self._add_features_manually(df)

        # Drop rows containing missing values after adding indicators
        rows_before = len(df)
        df.dropna(inplace=True)
        rows_after = len(df)
        print(f"  Dropped {rows_before - rows_after} rows containing missing values")
        print(f"  Final row count: {rows_after}")
        print(f"  Added columns: {list(df.columns)}")

        return df

    def _add_features_with_pandas_ta(self, df):
        """Add indicators using the pandas-ta library"""

        # RSI indicator with period 14
        rsi = ta.rsi(df['Close'], length=14)
        if rsi is not None:
            df['RSI'] = rsi
        else:
            df['RSI'] = self._calc_rsi(df['Close'], 14)

        # MACD indicator (12, 26, 9)
        macd_result = ta.macd(df['Close'], fast=12, slow=26, signal=9)
        if macd_result is not None and not macd_result.empty:
            # Extract main MACD column
            macd_cols = macd_result.columns.tolist()
            df['MACD'] = macd_result.iloc[:, 0]
            df['MACD_Signal'] = macd_result.iloc[:, 1]
            df['MACD_Hist'] = macd_result.iloc[:, 2]
        else:
            df['MACD'] = self._calc_macd(df['Close'])
            df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
            df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']

        # Bollinger Bands (20, 2)
        bb_result = ta.bbands(df['Close'], length=20, std=2)
        if bb_result is not None and not bb_result.empty:
            df['BB_Upper'] = bb_result.iloc[:, 0]
            df['BB_Mid'] = bb_result.iloc[:, 1]
            df['BB_Lower'] = bb_result.iloc[:, 2]
        else:
            sma20 = df['Close'].rolling(window=20).mean()
            std20 = df['Close'].rolling(window=20).std()
            df['BB_Upper'] = sma20 + 2 * std20
            df['BB_Mid'] = sma20
            df['BB_Lower'] = sma20 - 2 * std20

        # Simple moving averages
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()

        # Daily return
        df['Daily_Return'] = df['Close'].pct_change()

        return df

    def _add_features_manually(self, df):
        """Add indicators manually without pandas-ta"""

        # RSI indicator
        df['RSI'] = self._calc_rsi(df['Close'], 14)

        # MACD indicator
        df['MACD'] = self._calc_macd(df['Close'])
        df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
        df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']

        # Bollinger Bands
        sma20 = df['Close'].rolling(window=20).mean()
        std20 = df['Close'].rolling(window=20).std()
        df['BB_Upper'] = sma20 + 2 * std20
        df['BB_Mid'] = sma20
        df['BB_Lower'] = sma20 - 2 * std20

        # Moving averages
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()

        # Daily return
        df['Daily_Return'] = df['Close'].pct_change()

        return df

    def _calc_rsi(self, series, period=14):
        """Calculate RSI indicator manually"""
        delta = series.diff()
        gain = delta.where(delta > 0, 0.0).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(window=period).mean()
        rs = gain / (loss + 1e-10)
        return 100 - (100 / (1 + rs))

    def _calc_macd(self, series, fast=12, slow=26):
        """Calculate MACD manually"""
        ema_fast = series.ewm(span=fast).mean()
        ema_slow = series.ewm(span=slow).mean()
        return ema_fast - ema_slow
