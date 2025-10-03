"""
Test Script for Stock Forecasting Interface
Verifies that the interface works correctly with available data
"""

import sys
import os
sys.path.append('.')

from app.gradio_app import SimpleStockForecaster
import pandas as pd

def test_data_loading():
    """Test data loading functionality"""
    print("🔍 Testing Data Loading...")
    print("-" * 40)
    
    forecaster = SimpleStockForecaster()
    
    for stock_name in forecaster.available_stocks.keys():
        print(f"\nTesting {stock_name}:")
        data = forecaster.load_stock_data(stock_name)
        
        if isinstance(data, str):
            print(f"❌ Error: {data}")
        else:
            print(f"✅ Loaded successfully")
            print(f"   Shape: {data.shape}")
            print(f"   Date range: {data.index.min().date()} to {data.index.max().date()}")
            print(f"   Columns: {list(data.columns)}")
            print(f"   Latest price: ${data['Close'].iloc[-1]:.2f}")

def test_forecasting():
    """Test forecasting functionality"""
    print("\n🔮 Testing Forecasting Models...")
    print("-" * 40)
    
    forecaster = SimpleStockForecaster()
    
    # Test parameters
    test_cases = [
        ("Apple", "ARIMA", 10),
        ("S&P 500", "ARIMA", 15),
    ]
    
    for stock_name, model_name, horizon in test_cases:
        print(f"\nTesting {model_name} forecast for {stock_name} ({horizon} days):")
        
        try:
            summary, forecast_df, plot_b64 = forecaster.generate_forecast(
                stock_name, model_name, horizon
            )
            
            if forecast_df is not None and not forecast_df.empty:
                print("✅ Forecast generated successfully")
                print(f"   Forecast points: {len(forecast_df)}")
                print(f"   Price range: ${forecast_df['Predicted_Price'].min():.2f} - ${forecast_df['Predicted_Price'].max():.2f}")
                print("   First 3 predictions:")
                print(forecast_df.head(3)[['Date', 'Predicted_Price']].to_string(index=False))
            else:
                print("❌ Forecast failed")
                print(f"   Error: {summary}")
                
        except Exception as e:
            print(f"❌ Exception: {str(e)}")

def test_simple_moving_average():
    """Test fallback moving average method"""
    print("\n📊 Testing Simple Moving Average Fallback...")
    print("-" * 40)
    
    forecaster = SimpleStockForecaster()
    
    # Load Apple data
    data = forecaster.load_stock_data("Apple")
    
    if not isinstance(data, str):
        predictions = forecaster.simple_moving_average_forecast(data, forecast_horizon=10)
        
        print("✅ Moving average forecast generated")
        print(f"   Forecast points: {len(predictions)}")
        print(f"   Current price: ${data['Close'].iloc[-1]:.2f}")
        print(f"   Average forecast: ${np.mean(predictions):.2f}")
        print(f"   Price range: ${np.min(predictions):.2f} - ${np.max(predictions):.2f}")
    else:
        print(f"❌ Could not load data: {data}")

def display_system_info():
    """Display system information"""
    print("🖥️  System Information")
    print("-" * 40)
    
    # Check available packages
    packages = {
        'pandas': 'pandas',
        'numpy': 'numpy', 
        'matplotlib': 'matplotlib',
        'gradio': 'gradio',
        'statsmodels': 'statsmodels',
        'tensorflow': 'tensorflow',
        'prophet': 'prophet'
    }
    
    for name, module in packages.items():
        try:
            __import__(module)
            print(f"✅ {name}: Available")
        except ImportError:
            print(f"❌ {name}: Not available")
    
    # Check data files
    print(f"\n📁 Data Files:")
    data_dir = "data"
    if os.path.exists(data_dir):
        files = os.listdir(data_dir)
        for file in files:
            if file.endswith('.csv'):
                file_path = os.path.join(data_dir, file)
                size = os.path.getsize(file_path) / 1024  # KB
                print(f"✅ {file}: {size:.1f} KB")
    else:
        print("❌ Data directory not found")

def main():
    """Run all tests"""
    print("🧪 STOCK FORECASTING INTERFACE TESTS")
    print("=" * 60)
    
    # Import numpy here to avoid issues
    global np
    import numpy as np
    
    # Run tests
    display_system_info()
    test_data_loading()
    test_simple_moving_average()
    test_forecasting()
    
    print("\n" + "=" * 60)
    print("✅ Testing completed!")
    print("\nTo run the interface:")
    print("python app/gradio_app.py")

if __name__ == "__main__":
    main()
