# 📈 Stock Forecasting Interface Guide

## 🚀 Quick Start

### Option 1: Smart Launcher (Recommended)
```bash
python launch_interface.py
```
The launcher will automatically detect available packages and offer the best interface options.

### Option 2: Specific Interface
```bash
# Web Interface (HTML)
python launch_interface.py web

# Console Interface
python launch_interface.py console

# Gradio Interface (if available)
python launch_interface.py gradio
```

### Option 3: Direct Launch
```bash
# Test the system
python test_interface.py

# Web server
python app/simple_web_interface.py

# Console interface
python app/gradio_app.py
```

## 🎯 Interface Features

### **Web Interface** (Recommended)
- **URL**: http://localhost:8080
- **Features**:
  - Modern HTML5 interface
  - Real-time forecasting
  - Interactive plots
  - Forecast tables
  - Mobile-friendly design

### **Console Interface**
- **Features**:
  - Command-line interaction
  - Step-by-step guidance
  - Text-based results
  - Works on any system

### **Gradio Interface** (If available)
- **Features**:
  - Professional UI
  - Automatic sharing
  - Real-time updates
  - Export capabilities

## 📊 Available Models

### **ARIMA** (Statistical)
- **Best for**: Short-term forecasts, stable trends
- **Speed**: Fast (< 30 seconds)
- **Accuracy**: Good for linear trends

### **Prophet** (Facebook)
- **Best for**: Seasonal patterns, holidays
- **Speed**: Medium (30-60 seconds)
- **Accuracy**: Excellent for complex seasonality

### **LSTM** (Neural Network)
- **Best for**: Complex patterns, long sequences
- **Speed**: Slow (2-5 minutes)
- **Accuracy**: Good for non-linear patterns

## 📈 Available Stocks

### **Apple (AAPL)**
- **Period**: 2010-2023 (14 years)
- **Records**: 3,522 trading days
- **Latest Price**: $192.53

### **S&P 500 (^GSPC)**
- **Period**: 2010-2023 (14 years)
- **Records**: 3,522 trading days
- **Latest Price**: $4,769.83

## ⚙️ System Requirements

### **Minimum Requirements**
- Python 3.7+
- pandas, numpy, matplotlib
- 2GB RAM
- 1GB disk space

### **Recommended Setup**
- Python 3.8+
- All packages: statsmodels, tensorflow, prophet, gradio
- 8GB RAM
- 5GB disk space

## 🔧 Troubleshooting

### **Common Issues**

#### "Package not found"
- **Solution**: The system uses fallback methods when packages are missing
- **Impact**: Some models may use simplified algorithms

#### "Port already in use"
- **Solution**: Change port in `simple_web_interface.py` line 200
- **Alternative**: Use console interface

#### "Data not found"
- **Solution**: Run `python data_downloader.py` first
- **Check**: Ensure `data/` folder contains CSV files

### **Performance Tips**

#### **For Faster Results**
- Use ARIMA model (fastest)
- Reduce forecast horizon (5-20 days)
- Use console interface

#### **For Better Accuracy**
- Use Prophet model
- Increase forecast horizon (20-60 days)
- Install all optional packages

## 📋 Interface Comparison

| Feature | Web Interface | Console | Gradio |
|---------|---------------|---------|--------|
| **Ease of Use** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **Visual Appeal** | ⭐⭐⭐⭐ | ⭐ | ⭐⭐⭐⭐⭐ |
| **Speed** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| **Compatibility** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| **Features** | ⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐⭐⭐ |

## 🎯 Usage Examples

### **Quick Forecast**
1. Launch: `python launch_interface.py`
2. Select: Apple, ARIMA, 20 days
3. Result: Fast, reliable forecast

### **Detailed Analysis**
1. Launch: `python launch_interface.py web`
2. Select: S&P 500, Prophet, 30 days
3. Result: Comprehensive forecast with seasonality

### **Batch Testing**
1. Run: `python test_interface.py`
2. Review: System capabilities and sample forecasts
3. Choose: Best interface for your needs

## 📞 Support

### **Test System**
```bash
python test_interface.py
```

### **Check Data**
```bash
python data_downloader.py
```

### **Verify Interface**
```bash
python launch_interface.py console
```

---

**🎉 Ready to forecast? Choose your interface and start predicting stock prices!**
