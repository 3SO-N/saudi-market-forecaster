# Data Collector — downloads stock data from the Saudi Tadawul market via yfinance
import sys
import os
import time
import pandas as pd
import yfinance as yf

# Ensure UTF-8 encoding for printing on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

# Base path for saving raw data
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")

# Target Saudi stocks: Aramco, Al Rajhi, SABIC
SAUDI_STOCKS = ['2222.SR', '1120.SR', '2010.SR']


class DataCollector:
    """Data collection class from the Saudi Tadawul market"""

    def __init__(self, save_dir=RAW_DATA_DIR):
        # Initialize save directory
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

    def fetch_data(self, symbol, period='2y'):
        """
        Fetch stock data from yfinance
        Inputs: stock symbol and time period
        Outputs: DataFrame containing OHLCV
        """
        print(f"  Loading data for stock: {symbol} for period: {period}")
        try:
            # Attempt to download data with network error handling
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, timeout=30)

            if df is None or df.empty:
                print(f"  Warning: No data found for stock {symbol}")
                return None

            # Keep only required columns
            columns_to_keep = ['Open', 'High', 'Low', 'Close', 'Volume']
            df = df[columns_to_keep].copy()

            # Remove rows with missing values
            df.dropna(inplace=True)

            # Ensure index is DatetimeIndex
            df.index = pd.to_datetime(df.index)
            # Remove timezone info to avoid compatibility issues
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)

            print(f"  Loaded {len(df)} records for stock {symbol}")
            return df

        except Exception as e:
            print(f"  Error loading stock {symbol}: {e}")
            return None

    def load_or_fetch(self, symbol, period='2y'):
        """
        Load data from saved file if it exists, otherwise fetch from the internet
        """
        # Clean filename from special characters
        safe_symbol = symbol.replace('.', '_')
        file_path = os.path.join(self.save_dir, f"{safe_symbol}.csv")

        if os.path.exists(file_path):
            # Load from saved file
            print(f"  Loading data from saved file: {file_path}")
            try:
                df = pd.read_csv(file_path, index_col=0, parse_dates=True)
                print(f"  Loaded {len(df)} records from file")
                return df
            except Exception as e:
                print(f"  Error reading saved file: {e} — will re-fetch from internet")

        # Fetch data from internet and save
        df = self.fetch_data(symbol, period=period)

        if df is not None and not df.empty:
            try:
                df.to_csv(file_path)
                print(f"  Data saved to: {file_path}")
            except Exception as e:
                print(f"  Warning: File not saved: {e}")

        return df
