"""
Stock Data Downloader using yfinance
Downloads historical stock data for S&P 500 and Apple from Yahoo Finance
"""

import yfinance as yf
import pandas as pd
from datetime import datetime
import os

def download_stock_data():
    """
    Download stock data for S&P 500 and Apple from 2010-01-01 to 2023-12-31
    """
    # Define tickers and date range
    tickers = {
        '^GSPC': 'sp500.csv',  # S&P 500 Index
        'AAPL': 'apple.csv'    # Apple Inc.
    }
    
    start_date = '2010-01-01'
    end_date = '2023-12-31'
    
    print(f"Downloading stock data from {start_date} to {end_date}")
    print("=" * 60)
    
    # Create data directory if it doesn't exist
    data_dir = 'data'
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
    
    for ticker, filename in tickers.items():
        print(f"\nDownloading {ticker}...")
        
        try:
            # Download data using yfinance
            stock_data = yf.download(ticker, start=start_date, end=end_date, auto_adjust=False)
            
            # Handle MultiIndex columns (flatten them)
            if isinstance(stock_data.columns, pd.MultiIndex):
                stock_data.columns = [col[0] for col in stock_data.columns]
            
            # Reset index to make Date a column
            stock_data.reset_index(inplace=True)
            
            # Ensure Date column is properly parsed
            stock_data['Date'] = pd.to_datetime(stock_data['Date'])
            
            # Sort by date in ascending order
            stock_data = stock_data.sort_values('Date').reset_index(drop=True)
            
            # Check available columns
            print(f"Available columns: {list(stock_data.columns)}")
            
            # Ensure we have the required columns (rename if necessary)
            expected_columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
            
            # Create a mapping for any column name variations
            column_mapping = {}
            for col in stock_data.columns:
                col_lower = str(col).lower()
                if 'open' in col_lower:
                    column_mapping[col] = 'Open'
                elif 'high' in col_lower:
                    column_mapping[col] = 'High'
                elif 'low' in col_lower:
                    column_mapping[col] = 'Low'
                elif col_lower == 'close':
                    column_mapping[col] = 'Close'
                elif 'adj close' in col_lower or col_lower == 'adj close':
                    column_mapping[col] = 'Adj Close'
                elif 'volume' in col_lower:
                    column_mapping[col] = 'Volume'
            
            # Apply column mapping
            stock_data.rename(columns=column_mapping, inplace=True)
            
            # Select only the columns we need (in the right order)
            available_cols = [col for col in expected_columns if col in stock_data.columns]
            stock_data = stock_data[available_cols]
            
            # Save to CSV
            filepath = os.path.join(data_dir, filename)
            stock_data.to_csv(filepath, index=False)
            
            print(f"✓ Successfully downloaded {len(stock_data)} records for {ticker}")
            print(f"✓ Saved to: {filepath}")
            print(f"✓ Date range: {stock_data['Date'].min().date()} to {stock_data['Date'].max().date()}")
            
            # Display first few rows
            print(f"\nFirst 5 rows of {ticker}:")
            print(stock_data.head())
            print(f"\nLast 5 rows of {ticker}:")
            print(stock_data.tail())
            
            # Basic statistics
            print(f"\nBasic info for {ticker}:")
            print(f"Total trading days: {len(stock_data)}")
            print(f"Missing values: {stock_data.isnull().sum().sum()}")
            
        except Exception as e:
            print(f"✗ Error downloading {ticker}: {str(e)}")
    
    print("\n" + "=" * 60)
    print("Data download completed!")

def validate_data():
    """
    Validate the downloaded data files
    """
    print("\nValidating downloaded data...")
    
    data_files = ['data/sp500.csv', 'data/apple.csv']
    
    for file_path in data_files:
        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            df['Date'] = pd.to_datetime(df['Date'])
            
            print(f"\n{file_path}:")
            print(f"  Shape: {df.shape}")
            print(f"  Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")
            print(f"  Columns: {list(df.columns)}")
            print(f"  Missing values: {df.isnull().sum().sum()}")
            print(f"  Data types: {df.dtypes.to_dict()}")
        else:
            print(f"✗ File not found: {file_path}")

if __name__ == "__main__":
    # Download the data
    download_stock_data()
    
    # Validate the downloaded data
    validate_data()
