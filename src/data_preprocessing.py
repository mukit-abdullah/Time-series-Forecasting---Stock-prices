"""
Data Preprocessing and Feature Engineering Module
Handles data loading, cleaning, EDA, and feature creation for stock price forecasting
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

class StockDataPreprocessor:
    """
    Comprehensive data preprocessing class for stock price time series
    """
    
    def __init__(self, data_path=None, ticker_name=None):
        """
        Initialize the preprocessor
        
        Args:
            data_path (str): Path to the CSV file
            ticker_name (str): Name of the ticker for labeling
        """
        self.data_path = data_path
        self.ticker_name = ticker_name
        self.raw_data = None
        self.processed_data = None
        self.scaler = MinMaxScaler()
        self.feature_columns = []
        
    def load_data(self, data_path=None):
        """
        Load stock data from CSV file
        
        Args:
            data_path (str): Path to CSV file (optional if set in init)
        
        Returns:
            pd.DataFrame: Loaded data
        """
        if data_path:
            self.data_path = data_path
            
        if not self.data_path:
            raise ValueError("Data path must be provided")
            
        print(f"Loading data from: {self.data_path}")
        
        # Load data
        self.raw_data = pd.read_csv(self.data_path)
        
        # Parse dates and set as index
        self.raw_data['Date'] = pd.to_datetime(self.raw_data['Date'])
        self.raw_data.set_index('Date', inplace=True)
        
        # Sort by date
        self.raw_data.sort_index(inplace=True)
        
        print(f"✓ Loaded {len(self.raw_data)} records")
        print(f"✓ Date range: {self.raw_data.index.min().date()} to {self.raw_data.index.max().date()}")
        
        return self.raw_data
    
    def basic_info(self):
        """
        Display basic information about the dataset
        """
        if self.raw_data is None:
            print("No data loaded. Please load data first.")
            return
            
        print("\n" + "="*60)
        print(f"BASIC DATA INFORMATION - {self.ticker_name or 'Stock Data'}")
        print("="*60)
        
        print(f"Shape: {self.raw_data.shape}")
        print(f"Date Range: {self.raw_data.index.min().date()} to {self.raw_data.index.max().date()}")
        print(f"Total Trading Days: {len(self.raw_data)}")
        
        print("\nColumns:")
        for col in self.raw_data.columns:
            print(f"  - {col}: {self.raw_data[col].dtype}")
        
        print(f"\nMissing Values:")
        missing = self.raw_data.isnull().sum()
        for col, count in missing.items():
            if count > 0:
                print(f"  - {col}: {count} ({count/len(self.raw_data)*100:.2f}%)")
        
        if missing.sum() == 0:
            print("  ✓ No missing values found")
        
        print(f"\nBasic Statistics:")
        print(self.raw_data.describe())
        
    def handle_missing_values(self, method='forward_fill'):
        """
        Handle missing values in the dataset
        
        Args:
            method (str): Method to handle missing values
                         'forward_fill', 'backward_fill', 'interpolate', 'drop'
        """
        if self.raw_data is None:
            raise ValueError("No data loaded. Please load data first.")
        
        missing_before = self.raw_data.isnull().sum().sum()
        
        if missing_before == 0:
            print("✓ No missing values to handle")
            return
        
        print(f"Handling {missing_before} missing values using {method}")
        
        if method == 'forward_fill':
            self.raw_data.fillna(method='ffill', inplace=True)
        elif method == 'backward_fill':
            self.raw_data.fillna(method='bfill', inplace=True)
        elif method == 'interpolate':
            self.raw_data.interpolate(method='linear', inplace=True)
        elif method == 'drop':
            self.raw_data.dropna(inplace=True)
        else:
            raise ValueError("Invalid method. Choose from: forward_fill, backward_fill, interpolate, drop")
        
        missing_after = self.raw_data.isnull().sum().sum()
        print(f"✓ Missing values reduced from {missing_before} to {missing_after}")
    
    def create_features(self, target_column='Close', lag_periods=[1, 2, 3, 5, 10], 
                       rolling_windows=[5, 10, 20, 50], include_technical=True, 
                       include_calendar=True):
        """
        Create comprehensive features for time series forecasting
        
        Args:
            target_column (str): Target column for prediction
            lag_periods (list): Lag periods to create
            rolling_windows (list): Rolling window sizes for statistics
            include_technical (bool): Include technical indicators
            include_calendar (bool): Include calendar features
        """
        if self.raw_data is None:
            raise ValueError("No data loaded. Please load data first.")
        
        print("Creating features...")
        
        # Start with a copy of raw data
        self.processed_data = self.raw_data.copy()
        
        # 1. Price-based features
        self.processed_data['Returns'] = self.processed_data[target_column].pct_change()
        self.processed_data['Log_Returns'] = np.log(self.processed_data[target_column] / self.processed_data[target_column].shift(1))
        
        # 2. Lag features
        for lag in lag_periods:
            self.processed_data[f'{target_column}_Lag_{lag}'] = self.processed_data[target_column].shift(lag)
            self.processed_data[f'Returns_Lag_{lag}'] = self.processed_data['Returns'].shift(lag)
        
        # 3. Rolling statistics
        for window in rolling_windows:
            self.processed_data[f'{target_column}_MA_{window}'] = self.processed_data[target_column].rolling(window).mean()
            self.processed_data[f'{target_column}_STD_{window}'] = self.processed_data[target_column].rolling(window).std()
            self.processed_data[f'Volume_MA_{window}'] = self.processed_data['Volume'].rolling(window).mean()
        
        # 4. Technical indicators (if requested)
        if include_technical:
            # RSI (Relative Strength Index)
            delta = self.processed_data[target_column].diff()
            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
            rs = gain / loss
            self.processed_data['RSI'] = 100 - (100 / (1 + rs))
            
            # Bollinger Bands
            bb_window = 20
            bb_ma = self.processed_data[target_column].rolling(bb_window).mean()
            bb_std = self.processed_data[target_column].rolling(bb_window).std()
            self.processed_data['BB_Upper'] = bb_ma + (bb_std * 2)
            self.processed_data['BB_Lower'] = bb_ma - (bb_std * 2)
            self.processed_data['BB_Width'] = self.processed_data['BB_Upper'] - self.processed_data['BB_Lower']
            self.processed_data['BB_Position'] = (self.processed_data[target_column] - self.processed_data['BB_Lower']) / self.processed_data['BB_Width']
            
            # MACD
            exp1 = self.processed_data[target_column].ewm(span=12).mean()
            exp2 = self.processed_data[target_column].ewm(span=26).mean()
            self.processed_data['MACD'] = exp1 - exp2
            self.processed_data['MACD_Signal'] = self.processed_data['MACD'].ewm(span=9).mean()
            
        # 5. Calendar features (if requested)
        if include_calendar:
            self.processed_data['DayOfWeek'] = self.processed_data.index.dayofweek
            self.processed_data['Month'] = self.processed_data.index.month
            self.processed_data['Quarter'] = self.processed_data.index.quarter
            self.processed_data['DayOfYear'] = self.processed_data.index.dayofyear
            self.processed_data['IsMonthEnd'] = self.processed_data.index.is_month_end.astype(int)
            self.processed_data['IsQuarterEnd'] = self.processed_data.index.is_quarter_end.astype(int)
        
        # 6. Volatility features
        self.processed_data['High_Low_Pct'] = (self.processed_data['High'] - self.processed_data['Low']) / self.processed_data['Close']
        self.processed_data['Open_Close_Pct'] = (self.processed_data['Close'] - self.processed_data['Open']) / self.processed_data['Open']
        
        # Store feature column names (excluding target and original OHLCV)
        original_cols = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
        self.feature_columns = [col for col in self.processed_data.columns if col not in original_cols]
        
        print(f"✓ Created {len(self.feature_columns)} features")
        print(f"✓ Feature columns: {self.feature_columns[:10]}{'...' if len(self.feature_columns) > 10 else ''}")
        
        # Remove rows with NaN values created by feature engineering
        initial_rows = len(self.processed_data)
        self.processed_data.dropna(inplace=True)
        final_rows = len(self.processed_data)
        
        print(f"✓ Removed {initial_rows - final_rows} rows with NaN values")
        print(f"✓ Final dataset shape: {self.processed_data.shape}")
    
    def stationarity_test(self, column='Close', verbose=True):
        """
        Perform Augmented Dickey-Fuller test for stationarity
        
        Args:
            column (str): Column to test
            verbose (bool): Print detailed results
        
        Returns:
            dict: Test results
        """
        if self.processed_data is None:
            raise ValueError("No processed data available. Please create features first.")
        
        series = self.processed_data[column].dropna()
        
        # Perform ADF test
        adf_result = adfuller(series)
        
        results = {
            'adf_statistic': adf_result[0],
            'p_value': adf_result[1],
            'critical_values': adf_result[4],
            'is_stationary': adf_result[1] < 0.05
        }
        
        if verbose:
            print(f"\nStationarity Test for {column}")
            print("-" * 40)
            print(f"ADF Statistic: {results['adf_statistic']:.6f}")
            print(f"p-value: {results['p_value']:.6f}")
            print("Critical Values:")
            for key, value in results['critical_values'].items():
                print(f"\t{key}: {value:.3f}")
            
            if results['is_stationary']:
                print("✓ Series is stationary (reject null hypothesis)")
            else:
                print("✗ Series is non-stationary (fail to reject null hypothesis)")
        
        return results
    
    def plot_eda(self, target_column='Close', figsize=(15, 12)):
        """
        Create comprehensive EDA plots
        
        Args:
            target_column (str): Target column to analyze
            figsize (tuple): Figure size
        """
        if self.processed_data is None:
            raise ValueError("No processed data available. Please create features first.")
        
        fig, axes = plt.subplots(3, 2, figsize=figsize)
        fig.suptitle(f'Exploratory Data Analysis - {self.ticker_name or "Stock Data"}', fontsize=16)
        
        # 1. Price time series
        axes[0, 0].plot(self.processed_data.index, self.processed_data[target_column])
        axes[0, 0].set_title(f'{target_column} Price Over Time')
        axes[0, 0].set_ylabel('Price ($)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Returns distribution
        returns = self.processed_data['Returns'].dropna()
        axes[0, 1].hist(returns, bins=50, alpha=0.7, edgecolor='black')
        axes[0, 1].set_title('Returns Distribution')
        axes[0, 1].set_xlabel('Returns')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].axvline(returns.mean(), color='red', linestyle='--', label=f'Mean: {returns.mean():.4f}')
        axes[0, 1].legend()
        
        # 3. Volume over time
        axes[1, 0].plot(self.processed_data.index, self.processed_data['Volume'])
        axes[1, 0].set_title('Trading Volume Over Time')
        axes[1, 0].set_ylabel('Volume')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Price vs Volume scatter
        axes[1, 1].scatter(self.processed_data['Volume'], self.processed_data[target_column], alpha=0.5)
        axes[1, 1].set_title('Price vs Volume')
        axes[1, 1].set_xlabel('Volume')
        axes[1, 1].set_ylabel(f'{target_column} Price')
        
        # 5. ACF plot
        plot_acf(self.processed_data[target_column].dropna(), ax=axes[2, 0], lags=40)
        axes[2, 0].set_title('Autocorrelation Function (ACF)')
        
        # 6. PACF plot
        plot_pacf(self.processed_data[target_column].dropna(), ax=axes[2, 1], lags=40)
        axes[2, 1].set_title('Partial Autocorrelation Function (PACF)')
        
        plt.tight_layout()
        plt.show()
        
        # Additional statistics
        print(f"\n{target_column} Statistics:")
        print(f"Mean: ${self.processed_data[target_column].mean():.2f}")
        print(f"Std: ${self.processed_data[target_column].std():.2f}")
        print(f"Min: ${self.processed_data[target_column].min():.2f}")
        print(f"Max: ${self.processed_data[target_column].max():.2f}")
        
        print(f"\nReturns Statistics:")
        print(f"Mean: {returns.mean():.4f}")
        print(f"Std: {returns.std():.4f}")
        print(f"Skewness: {returns.skew():.4f}")
        print(f"Kurtosis: {returns.kurtosis():.4f}")
    
    def prepare_ml_data(self, target_column='Close', feature_columns=None, 
                       test_size=0.2, scale_features=True):
        """
        Prepare data for machine learning models
        
        Args:
            target_column (str): Target variable
            feature_columns (list): Features to use (None for all)
            test_size (float): Proportion of data for testing
            scale_features (bool): Whether to scale features
        
        Returns:
            tuple: (X_train, X_test, y_train, y_test, scaler)
        """
        if self.processed_data is None:
            raise ValueError("No processed data available. Please create features first.")
        
        # Select features
        if feature_columns is None:
            feature_columns = self.feature_columns
        
        # Prepare data
        data_clean = self.processed_data.dropna()
        X = data_clean[feature_columns]
        y = data_clean[target_column]
        
        # Split data (time series split - no shuffling)
        split_idx = int(len(data_clean) * (1 - test_size))
        
        X_train = X.iloc[:split_idx]
        X_test = X.iloc[split_idx:]
        y_train = y.iloc[:split_idx]
        y_test = y.iloc[split_idx:]
        
        # Scale features if requested
        scaler = None
        if scale_features:
            scaler = MinMaxScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            X_train = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
            X_test = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
        
        print(f"✓ Prepared ML data:")
        print(f"  Training set: {X_train.shape[0]} samples, {X_train.shape[1]} features")
        print(f"  Test set: {X_test.shape[0]} samples")
        print(f"  Train date range: {X_train.index.min().date()} to {X_train.index.max().date()}")
        print(f"  Test date range: {X_test.index.min().date()} to {X_test.index.max().date()}")
        
        return X_train, X_test, y_train, y_test, scaler
    
    def get_data_summary(self):
        """
        Get a comprehensive summary of the processed data
        
        Returns:
            dict: Data summary
        """
        if self.processed_data is None:
            return {"error": "No processed data available"}
        
        summary = {
            "ticker": self.ticker_name,
            "total_records": len(self.processed_data),
            "date_range": {
                "start": self.processed_data.index.min().date(),
                "end": self.processed_data.index.max().date()
            },
            "features_created": len(self.feature_columns),
            "feature_names": self.feature_columns,
            "missing_values": self.processed_data.isnull().sum().sum(),
            "price_stats": {
                "mean": self.processed_data['Close'].mean(),
                "std": self.processed_data['Close'].std(),
                "min": self.processed_data['Close'].min(),
                "max": self.processed_data['Close'].max()
            }
        }
        
        return summary
