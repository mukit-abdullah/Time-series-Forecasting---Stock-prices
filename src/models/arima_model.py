"""
ARIMA/SARIMAX Model Implementation
Simple ARIMA implementation with grid search for parameter selection
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.stats.diagnostic import acorr_ljungbox
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    print("Warning: statsmodels not available. Using simple forecasting methods.")

import warnings
warnings.filterwarnings('ignore')

class ARIMAForecaster:
    """
    ARIMA/SARIMAX model with automatic parameter selection
    """
    
    def __init__(self, seasonal=False, seasonal_period=None, max_p=5, max_d=2, max_q=5):
        """
        Initialize ARIMA forecaster
        
        Args:
            seasonal (bool): Whether to use seasonal ARIMA (SARIMAX)
            seasonal_period (int): Seasonal period (e.g., 252 for yearly seasonality in daily data)
            max_p (int): Maximum AR order
            max_d (int): Maximum differencing order
            max_q (int): Maximum MA order
        """
        self.seasonal = seasonal
        self.seasonal_period = seasonal_period
        self.max_p = max_p
        self.max_d = max_d
        self.max_q = max_q
        self.model = None
        self.fitted_model = None
        self.order = None
        self.seasonal_order = None
        self.aic = None
        self.bic = None
        
    def auto_select_parameters(self, data, target_column='Close', verbose=True):
        """
        Automatically select optimal ARIMA parameters using grid search
        
        Args:
            data (pd.DataFrame): Time series data
            target_column (str): Target column name
            verbose (bool): Print selection process
        
        Returns:
            tuple: (order, seasonal_order, aic)
        """
        if not STATSMODELS_AVAILABLE:
            print("Using default ARIMA(1,1,1) parameters")
            self.order = (1, 1, 1)
            self.seasonal_order = None
            return self.order, self.seasonal_order, None
        
        if verbose:
            print("Starting grid search for ARIMA parameter selection...")
        
        # Prepare time series
        ts = data[target_column].dropna()
        
        best_aic = float('inf')
        best_order = None
        best_seasonal_order = None
        
        # Grid search parameters
        p_values = range(0, min(self.max_p + 1, 4))  # Limit to reduce computation
        d_values = range(0, min(self.max_d + 1, 3))
        q_values = range(0, min(self.max_q + 1, 4))
        
        try:
            for p in p_values:
                for d in d_values:
                    for q in q_values:
                        try:
                            if self.seasonal and self.seasonal_period:
                                # Try seasonal ARIMA
                                model = SARIMAX(
                                    ts,
                                    order=(p, d, q),
                                    seasonal_order=(1, 1, 1, self.seasonal_period),
                                    enforce_stationarity=False,
                                    enforce_invertibility=False
                                )
                            else:
                                # Try non-seasonal ARIMA
                                model = ARIMA(
                                    ts,
                                    order=(p, d, q),
                                    enforce_stationarity=False,
                                    enforce_invertibility=False
                                )
                            
                            fitted_model = model.fit()
                            
                            if fitted_model.aic < best_aic:
                                best_aic = fitted_model.aic
                                best_order = (p, d, q)
                                if self.seasonal and self.seasonal_period:
                                    best_seasonal_order = (1, 1, 1, self.seasonal_period)
                                
                                if verbose:
                                    print(f"New best: ARIMA{best_order}, AIC: {best_aic:.2f}")
                        
                        except:
                            continue
            
            if best_order is None:
                # Fallback to simple ARIMA(1,1,1)
                best_order = (1, 1, 1)
                best_seasonal_order = None
                if verbose:
                    print("Grid search failed, using default ARIMA(1,1,1)")
            
            self.order = best_order
            self.seasonal_order = best_seasonal_order
            self.aic = best_aic if best_aic != float('inf') else None
            
            if verbose:
                print(f"✓ Selected ARIMA{self.order}")
                if self.seasonal_order:
                    print(f"✓ Seasonal order: {self.seasonal_order}")
                if self.aic:
                    print(f"✓ AIC: {self.aic:.2f}")
            
            return self.order, self.seasonal_order, self.aic
            
        except Exception as e:
            print(f"Error in parameter selection: {str(e)}")
            # Fallback to simple ARIMA(1,1,1)
            self.order = (1, 1, 1)
            self.seasonal_order = None
            return self.order, self.seasonal_order, None
    
    def fit(self, data, target_column='Close', auto_select=True):
        """
        Fit ARIMA model to data
        
        Args:
            data (pd.DataFrame): Training data
            target_column (str): Target column name
            auto_select (bool): Whether to auto-select parameters
        
        Returns:
            fitted model
        """
        print(f"Fitting ARIMA model...")
        
        # Prepare time series
        ts = data[target_column].dropna()
        
        # Auto-select parameters if requested
        if auto_select:
            self.auto_select_parameters(data, target_column, verbose=True)
        
        # Ensure we have parameters
        if self.order is None:
            self.order = (1, 1, 1)
            print("Using default ARIMA(1,1,1) parameters")
        
        try:
            # Fit the model
            if self.seasonal and self.seasonal_order:
                self.model = SARIMAX(
                    ts,
                    order=self.order,
                    seasonal_order=self.seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False
                )
            else:
                self.model = ARIMA(
                    ts,
                    order=self.order,
                    enforce_stationarity=False,
                    enforce_invertibility=False
                )
            
            self.fitted_model = self.model.fit()
            
            print(f"✓ Model fitted successfully")
            print(f"✓ AIC: {self.fitted_model.aic:.2f}")
            print(f"✓ BIC: {self.fitted_model.bic:.2f}")
            print(f"✓ Log-likelihood: {self.fitted_model.llf:.2f}")
            
            return self.fitted_model
            
        except Exception as e:
            print(f"Error fitting ARIMA model: {str(e)}")
            raise
    
    def forecast(self, steps=20, confidence_level=0.95):
        """
        Generate forecasts
        
        Args:
            steps (int): Number of steps to forecast
            confidence_level (float): Confidence level for intervals
        
        Returns:
            tuple: (forecasts, confidence_intervals)
        """
        if self.fitted_model is None:
            raise ValueError("Model must be fitted before forecasting")
        
        try:
            # Generate forecasts
            forecast_result = self.fitted_model.forecast(
                steps=steps,
                alpha=1-confidence_level
            )
            
            # Get confidence intervals
            conf_int = self.fitted_model.get_forecast(steps=steps).conf_int(alpha=1-confidence_level)
            
            forecasts = forecast_result.values if hasattr(forecast_result, 'values') else forecast_result
            
            return forecasts, conf_int
            
        except Exception as e:
            print(f"Error generating forecasts: {str(e)}")
            # Return simple forecasts without confidence intervals
            forecasts = self.fitted_model.forecast(steps=steps)
            return forecasts, None
    
    def predict_rolling(self, train_data, forecast_horizon, target_column='Close'):
        """
        Generate predictions for rolling window validation
        
        Args:
            train_data (pd.DataFrame): Training data
            forecast_horizon (int): Number of periods to forecast
            target_column (str): Target column name
        
        Returns:
            np.array: Predictions
        """
        try:
            # Fit model on training data
            self.fit(train_data, target_column, auto_select=True)
            
            # Generate forecasts
            forecasts, _ = self.forecast(steps=forecast_horizon)
            
            return forecasts
            
        except Exception as e:
            print(f"Error in rolling prediction: {str(e)}")
            # Return naive forecast (last value repeated)
            last_value = train_data[target_column].iloc[-1]
            return np.full(forecast_horizon, last_value)
    
    def diagnostic_plots(self, figsize=(15, 10)):
        """
        Generate diagnostic plots for the fitted model
        
        Args:
            figsize (tuple): Figure size
        """
        if self.fitted_model is None:
            print("Model must be fitted before generating diagnostics")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('ARIMA Model Diagnostics', fontsize=16)
        
        # 1. Residuals plot
        residuals = self.fitted_model.resid
        axes[0, 0].plot(residuals)
        axes[0, 0].set_title('Residuals')
        axes[0, 0].set_ylabel('Residuals')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Residuals histogram
        axes[0, 1].hist(residuals, bins=30, alpha=0.7, edgecolor='black')
        axes[0, 1].set_title('Residuals Distribution')
        axes[0, 1].set_xlabel('Residuals')
        axes[0, 1].set_ylabel('Frequency')
        
        # 3. Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title('Q-Q Plot')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. ACF of residuals
        from statsmodels.graphics.tsaplots import plot_acf
        plot_acf(residuals, ax=axes[1, 1], lags=20)
        axes[1, 1].set_title('ACF of Residuals')
        
        plt.tight_layout()
        plt.show()
        
        # Statistical tests
        print("\nDiagnostic Tests:")
        print("-" * 30)
        
        # Ljung-Box test for autocorrelation in residuals
        try:
            lb_stat, lb_pvalue = acorr_ljungbox(residuals, lags=10, return_df=False)
            print(f"Ljung-Box test p-value: {lb_pvalue:.4f}")
            if lb_pvalue > 0.05:
                print("✓ No significant autocorrelation in residuals")
            else:
                print("✗ Significant autocorrelation detected in residuals")
        except:
            print("Could not perform Ljung-Box test")
        
        # Normality test
        try:
            from scipy.stats import jarque_bera
            jb_stat, jb_pvalue = jarque_bera(residuals)
            print(f"Jarque-Bera test p-value: {jb_pvalue:.4f}")
            if jb_pvalue > 0.05:
                print("✓ Residuals appear normally distributed")
            else:
                print("✗ Residuals may not be normally distributed")
        except:
            print("Could not perform Jarque-Bera test")
        
        # Basic residual statistics
        print(f"\nResidual Statistics:")
        print(f"Mean: {residuals.mean():.6f}")
        print(f"Std: {residuals.std():.4f}")
        print(f"Skewness: {stats.skew(residuals):.4f}")
        print(f"Kurtosis: {stats.kurtosis(residuals):.4f}")
    
    def plot_forecast(self, data, target_column='Close', forecast_steps=20, figsize=(12, 6)):
        """
        Plot historical data with forecasts
        
        Args:
            data (pd.DataFrame): Historical data
            target_column (str): Target column name
            forecast_steps (int): Number of forecast steps
            figsize (tuple): Figure size
        """
        if self.fitted_model is None:
            print("Model must be fitted before plotting forecasts")
            return
        
        # Generate forecasts
        forecasts, conf_int = self.forecast(steps=forecast_steps)
        
        # Create forecast dates
        last_date = data.index[-1]
        forecast_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1),
            periods=forecast_steps,
            freq='D'
        )
        
        # Plot
        plt.figure(figsize=figsize)
        
        # Historical data (last 100 points for clarity)
        recent_data = data[target_column].tail(100)
        plt.plot(recent_data.index, recent_data.values, 'b-', label='Historical', linewidth=2)
        
        # Forecasts
        plt.plot(forecast_dates, forecasts, 'r-', label='Forecast', linewidth=2)
        
        # Confidence intervals
        if conf_int is not None:
            plt.fill_between(
                forecast_dates,
                conf_int.iloc[:, 0],
                conf_int.iloc[:, 1],
                alpha=0.3,
                color='red',
                label='95% Confidence Interval'
            )
        
        plt.title(f'ARIMA{self.order} Forecast')
        plt.xlabel('Date')
        plt.ylabel('Price')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
    
    def get_model_summary(self):
        """
        Get model summary information
        
        Returns:
            dict: Model summary
        """
        if self.fitted_model is None:
            return {"error": "Model not fitted"}
        
        summary = {
            "model_type": "SARIMAX" if self.seasonal else "ARIMA",
            "order": self.order,
            "seasonal_order": self.seasonal_order,
            "aic": self.fitted_model.aic,
            "bic": self.fitted_model.bic,
            "log_likelihood": self.fitted_model.llf,
            "n_observations": self.fitted_model.nobs,
            "parameters": dict(zip(self.fitted_model.param_names, self.fitted_model.params))
        }
        
        return summary
    
    def save_model(self, filepath):
        """
        Save the fitted model
        
        Args:
            filepath (str): Path to save the model
        """
        if self.fitted_model is None:
            print("No fitted model to save")
            return
        
        try:
            self.fitted_model.save(filepath)
            print(f"✓ Model saved to {filepath}")
        except Exception as e:
            print(f"Error saving model: {str(e)}")
    
    def load_model(self, filepath):
        """
        Load a saved model
        
        Args:
            filepath (str): Path to the saved model
        """
        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAXResults
            from statsmodels.tsa.arima.model import ARIMAResults
            
            self.fitted_model = SARIMAXResults.load(filepath)
            print(f"✓ Model loaded from {filepath}")
        except Exception as e:
            print(f"Error loading model: {str(e)}")
