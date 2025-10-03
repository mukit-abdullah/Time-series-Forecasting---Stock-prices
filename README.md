# Time-Series Stock Price Forecasting Project

## 📌 Project Overview
This project implements a comprehensive time-series forecasting system to predict future stock closing prices using multiple modeling approaches. The project compares traditional statistical models (ARIMA/SARIMAX) with machine learning/deep learning models (LSTM) and Prophet for forecasting stock prices.

## 🎯 Objectives
- Forecast future stock closing prices using historical daily price data
- Compare performance of statistical vs ML/DL models
- Implement robust evaluation using rolling window (walk-forward) validation
- Deploy the best model as an interactive Gradio app on Hugging Face Spaces

## 📊 Dataset
- **S&P 500 Index (^GSPC)**: Market benchmark with long history
- **Apple Inc. (AAPL)**: Individual company stock
- **Time Period**: 2010-01-01 to 2023-12-31 (14 years)
- **Features**: Date, Open, High, Low, Close, Adj Close, Volume
- **Total Records**: 3,522 trading days per ticker

## 🛠️ Models Implemented
1. **ARIMA/SARIMAX**: Statistical time-series model with auto parameter selection
2. **LSTM Neural Network**: Deep learning approach for sequence prediction
3. **Prophet**: Facebook's time-series forecasting tool

## 📈 Evaluation Framework
- **Validation Method**: Rolling/Walk-forward validation
- **Forecast Horizon**: 20 trading days (~1 month)
- **Metrics**: RMSE, MAE, MAPE, Directional Accuracy
- **Window Type**: Expanding window validation

## 🏗️ Project Structure
```
datasynthis/
├── data/                          # Raw and processed datasets
│   ├── sp500.csv                 # S&P 500 historical data
│   └── apple.csv                 # Apple historical data
├── src/                          # Source code modules
│   ├── data_preprocessing.py     # Data cleaning and feature engineering
│   ├── models/                   # Model implementations
│   │   ├── arima_model.py       # ARIMA/SARIMAX implementation
│   │   ├── lstm_model.py        # LSTM neural network
│   │   └── prophet_model.py     # Prophet model
│   ├── evaluation.py            # Validation and metrics
│   └── visualization.py         # Plotting and reporting
├── notebooks/                    # Jupyter notebooks
│   └── stock_forecasting_analysis.ipynb
├── app/                         # Gradio deployment
│   └── gradio_app.py           # Interactive web application
├── models/                      # Saved trained models
├── results/                     # Output plots and reports
├── requirements.txt             # Python dependencies
├── data_downloader.py          # Data acquisition script
└── README.md                   # Project documentation
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Data
```bash
python data_downloader.py
```

### 3. Run Analysis
```bash
jupyter notebook notebooks/stock_forecasting_analysis.ipynb
```

### 4. Launch Gradio App
```bash
python app/gradio_app.py
```

## 📋 Requirements
- Python 3.8+
- TensorFlow 2.13+
- Prophet 1.1+
- pmdarima 2.0+
- Gradio 4.7+
- yfinance 0.2+

## 🎯 Key Features
- **Automated Data Pipeline**: Robust preprocessing with missing value handling
- **Feature Engineering**: Lag features, rolling statistics, technical indicators
- **Model Comparison**: Comprehensive evaluation across multiple model types
- **Interactive Deployment**: User-friendly Gradio interface
- **Professional Reporting**: Detailed analysis with visualizations

## 📊 Expected Deliverables
1. **Complete Implementation**: All models with proper validation
2. **Performance Analysis**: Comparative study with metrics and plots
3. **Interactive App**: Gradio deployment on Hugging Face Spaces
4. **Documentation**: Comprehensive analysis and findings report

## 🔗 Deployment
The final model will be deployed as **DataSynthis_ML_JobTask** on Hugging Face Spaces, allowing users to:
- Upload custom stock data CSV files
- Select forecasting models (ARIMA, Prophet, LSTM)
- Choose forecast horizons
- View interactive predictions and performance metrics

## 📝 License
This project is created for educational and demonstration purposes.
