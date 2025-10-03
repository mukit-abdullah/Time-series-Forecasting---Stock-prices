"""
Simple Interactive Stock Forecasting Interface
A basic web interface for stock price forecasting using multiple models
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io
import base64
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Try to import Gradio, fallback to simple interface if not available
try:
    import gradio as gr
    GRADIO_AVAILABLE = True
except ImportError:
    GRADIO_AVAILABLE = False
    print("Gradio not available. Creating simple interface...")

# Import our models
from src.data_preprocessing import StockDataPreprocessor
from src.evaluation import TimeSeriesEvaluator
from src.models.arima_model import ARIMAForecaster
from src.models.lstm_model import LSTMForecaster
from src.models.prophet_model import ProphetForecaster

class SimpleStockForecaster:
    """
    Simple stock forecasting interface
    """
    
    def __init__(self):
        self.data_path = "data/"
        self.available_stocks = {
            "S&P 500": "sp500.csv",
            "Apple": "apple.csv"
        }
        self.models = {
            "ARIMA": ARIMAForecaster(),
            "LSTM": LSTMForecaster(epochs=20, sequence_length=30),  # Reduced for speed
            "Prophet": ProphetForecaster()
        }
        
    def load_stock_data(self, stock_name):
        """Load and preprocess stock data"""
        try:
            file_path = os.path.join(self.data_path, self.available_stocks[stock_name])
            
            # Load data
            data = pd.read_csv(file_path)
            data['Date'] = pd.to_datetime(data['Date'])
            data.set_index('Date', inplace=True)
            data.sort_index(inplace=True)
            
            return data
        except Exception as e:
            return f"Error loading data: {str(e)}"
    
    def create_forecast_plot(self, data, predictions, forecast_dates, stock_name, model_name):
        """Create forecast visualization"""
        plt.figure(figsize=(12, 6))
        
        # Plot recent historical data (last 60 days)
        recent_data = data['Close'].tail(60)
        plt.plot(recent_data.index, recent_data.values, 'b-', label='Historical', linewidth=2)
        
        # Plot forecasts
        plt.plot(forecast_dates, predictions, 'r-', label=f'{model_name} Forecast', linewidth=2, marker='o')
        
        plt.title(f'{stock_name} - {model_name} Forecast')
        plt.xlabel('Date')
        plt.ylabel('Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        # Convert plot to base64 string for display
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
        buffer.seek(0)
        plot_data = buffer.getvalue()
        buffer.close()
        plt.close()
        
        return base64.b64encode(plot_data).decode()
    
    def simple_moving_average_forecast(self, data, forecast_horizon=20, window=20):
        """Simple moving average forecast as fallback"""
        recent_prices = data['Close'].tail(window)
        avg_price = recent_prices.mean()
        
        # Add some trend
        trend = (recent_prices.iloc[-1] - recent_prices.iloc[0]) / len(recent_prices)
        
        forecasts = []
        for i in range(forecast_horizon):
            forecast = avg_price + (trend * i)
            forecasts.append(forecast)
        
        return np.array(forecasts)
    
    def generate_forecast(self, stock_name, model_name, forecast_horizon):
        """Generate forecast using selected model"""
        try:
            # Load data
            data = self.load_stock_data(stock_name)
            if isinstance(data, str):  # Error message
                return data, None, None
            
            print(f"Generating {model_name} forecast for {stock_name}...")
            print(f"Data shape: {data.shape}")
            print(f"Date range: {data.index.min().date()} to {data.index.max().date()}")
            
            # Create forecast dates
            last_date = data.index[-1]
            forecast_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1),
                periods=forecast_horizon,
                freq='D'
            )
            
            # Generate predictions based on model
            if model_name == "ARIMA":
                try:
                    model = ARIMAForecaster()
                    predictions = model.predict_rolling(data, forecast_horizon)
                except Exception as e:
                    print(f"ARIMA failed: {e}, using moving average")
                    predictions = self.simple_moving_average_forecast(data, forecast_horizon)
            
            elif model_name == "LSTM":
                try:
                    model = LSTMForecaster(epochs=10, sequence_length=20)  # Quick training
                    predictions = model.predict_rolling(data, forecast_horizon)
                except Exception as e:
                    print(f"LSTM failed: {e}, using moving average")
                    predictions = self.simple_moving_average_forecast(data, forecast_horizon)
            
            elif model_name == "Prophet":
                try:
                    model = ProphetForecaster()
                    predictions = model.predict_rolling(data, forecast_horizon)
                except Exception as e:
                    print(f"Prophet failed: {e}, using moving average")
                    predictions = self.simple_moving_average_forecast(data, forecast_horizon)
            
            else:
                predictions = self.simple_moving_average_forecast(data, forecast_horizon)
            
            # Create forecast table
            forecast_df = pd.DataFrame({
                'Date': forecast_dates,
                'Predicted_Price': predictions,
                'Price_Change': np.diff(np.concatenate([[data['Close'].iloc[-1]], predictions]))
            })
            
            # Create plot
            plot_b64 = self.create_forecast_plot(data, predictions, forecast_dates, stock_name, model_name)
            
            # Create summary
            current_price = data['Close'].iloc[-1]
            avg_forecast = np.mean(predictions)
            price_change = avg_forecast - current_price
            percent_change = (price_change / current_price) * 100
            
            summary = f"""
            📊 **Forecast Summary for {stock_name}**
            
            **Current Price:** ${current_price:.2f}
            **Average Forecast:** ${avg_forecast:.2f}
            **Expected Change:** ${price_change:.2f} ({percent_change:+.2f}%)
            **Forecast Horizon:** {forecast_horizon} days
            **Model Used:** {model_name}
            
            **Price Range:**
            - Minimum: ${np.min(predictions):.2f}
            - Maximum: ${np.max(predictions):.2f}
            """
            
            return summary, forecast_df, plot_b64
            
        except Exception as e:
            error_msg = f"Error generating forecast: {str(e)}"
            print(error_msg)
            return error_msg, None, None

def create_gradio_interface():
    """Create Gradio interface"""
    forecaster = SimpleStockForecaster()
    
    def forecast_wrapper(stock_name, model_name, forecast_horizon):
        summary, forecast_df, plot_b64 = forecaster.generate_forecast(stock_name, model_name, forecast_horizon)
        
        if forecast_df is not None:
            # Convert plot to displayable format
            plot_html = f'<img src="data:image/png;base64,{plot_b64}" style="max-width:100%;">'
            return summary, forecast_df, plot_html
        else:
            return summary, pd.DataFrame(), "<p>No plot available</p>"
    
    # Create interface
    interface = gr.Interface(
        fn=forecast_wrapper,
        inputs=[
            gr.Dropdown(
                choices=list(forecaster.available_stocks.keys()),
                value="Apple",
                label="Select Stock"
            ),
            gr.Dropdown(
                choices=["ARIMA", "LSTM", "Prophet"],
                value="ARIMA",
                label="Select Model"
            ),
            gr.Slider(
                minimum=5,
                maximum=60,
                value=20,
                step=5,
                label="Forecast Horizon (days)"
            )
        ],
        outputs=[
            gr.Markdown(label="Forecast Summary"),
            gr.Dataframe(label="Forecast Table"),
            gr.HTML(label="Forecast Plot")
        ],
        title="📈 Stock Price Forecasting Dashboard",
        description="Generate stock price forecasts using ARIMA, LSTM, or Prophet models",
        examples=[
            ["Apple", "ARIMA", 20],
            ["S&P 500", "Prophet", 30],
            ["Apple", "LSTM", 15]
        ]
    )
    
    return interface

def create_simple_interface():
    """Create simple command-line interface if Gradio not available"""
    forecaster = SimpleStockForecaster()
    
    print("=" * 60)
    print("📈 STOCK PRICE FORECASTING SYSTEM")
    print("=" * 60)
    
    while True:
        print("\nAvailable Stocks:")
        for i, stock in enumerate(forecaster.available_stocks.keys(), 1):
            print(f"{i}. {stock}")
        
        try:
            stock_choice = int(input("\nSelect stock (number): ")) - 1
            stock_names = list(forecaster.available_stocks.keys())
            stock_name = stock_names[stock_choice]
        except (ValueError, IndexError):
            print("Invalid choice. Please try again.")
            continue
        
        print("\nAvailable Models:")
        models = ["ARIMA", "LSTM", "Prophet"]
        for i, model in enumerate(models, 1):
            print(f"{i}. {model}")
        
        try:
            model_choice = int(input("\nSelect model (number): ")) - 1
            model_name = models[model_choice]
        except (ValueError, IndexError):
            print("Invalid choice. Please try again.")
            continue
        
        try:
            forecast_horizon = int(input("\nForecast horizon (5-60 days): "))
            if not 5 <= forecast_horizon <= 60:
                print("Please enter a value between 5 and 60.")
                continue
        except ValueError:
            print("Invalid input. Please enter a number.")
            continue
        
        print(f"\nGenerating {model_name} forecast for {stock_name}...")
        print("-" * 40)
        
        summary, forecast_df, _ = forecaster.generate_forecast(stock_name, model_name, forecast_horizon)
        
        print(summary)
        
        if forecast_df is not None and not forecast_df.empty:
            print("\n📅 Forecast Table (First 10 days):")
            print(forecast_df.head(10).to_string(index=False))
        
        continue_choice = input("\nGenerate another forecast? (y/n): ").lower()
        if continue_choice != 'y':
            break
    
    print("\nThank you for using the Stock Forecasting System!")

def main():
    """Main function to run the interface"""
    if GRADIO_AVAILABLE:
        print("Starting Gradio interface...")
        interface = create_gradio_interface()
        interface.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=True,
            show_error=True
        )
    else:
        print("Gradio not available. Starting simple interface...")
        create_simple_interface()

if __name__ == "__main__":
    main()
