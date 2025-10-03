"""
Prophet Model Implementation
Facebook's Prophet for time series forecasting
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    print("Warning: Prophet not available. Using simple forecasting methods.")

import warnings
warnings.filterwarnings('ignore')

class ProphetForecaster:
    """
    Prophet model for time series forecasting
    """
    
    def __init__(self, yearly_seasonality=True, weekly_seasonality=True, 
                 daily_seasonality=False, changepoint_prior_scale=0.05,
                 seasonality_prior_scale=10.0, holidays_prior_scale=10.0):
        """
        Initialize Prophet forecaster
        
        Args:
            yearly_seasonality (bool): Include yearly seasonality
            weekly_seasonality (bool): Include weekly seasonality
            daily_seasonality (bool): Include daily seasonality
            changepoint_prior_scale (float): Changepoint flexibility
            seasonality_prior_scale (float): Seasonality flexibility
            holidays_prior_scale (float): Holiday effects flexibility
        """
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.changepoint_prior_scale = changepoint_prior_scale
        self.seasonality_prior_scale = seasonality_prior_scale
        self.holidays_prior_scale = holidays_prior_scale
        
        self.model = None
        self.is_fitted = False
        
    def prepare_data(self, data, target_column='Close'):
        """
        Prepare data for Prophet (requires 'ds' and 'y' columns)
        
        Args:
            data (pd.DataFrame): Time series data
            target_column (str): Target column name
        
        Returns:
            pd.DataFrame: Prophet-formatted data
        """
        prophet_data = pd.DataFrame()
        prophet_data['ds'] = data.index
        prophet_data['y'] = data[target_column].values
        
        # Remove any missing values
        prophet_data = prophet_data.dropna()
        
        return prophet_data
    
    def fit(self, data, target_column='Close', verbose=True):
        """
        Fit Prophet model to data
        
        Args:
            data (pd.DataFrame): Training data
            target_column (str): Target column name
            verbose (bool): Print training progress
        
        Returns:
            fitted model
        """
        if not PROPHET_AVAILABLE:
            print("Prophet not available. Cannot train Prophet model.")
            return None
        
        print(f"Training Prophet model...")
        
        # Prepare data
        prophet_data = self.prepare_data(data, target_column)
        
        if len(prophet_data) == 0:
            raise ValueError("No valid data available for training")
        
        print(f"Training on {len(prophet_data)} data points")
        print(f"Date range: {prophet_data['ds'].min().date()} to {prophet_data['ds'].max().date()}")
        
        # Initialize Prophet model
        self.model = Prophet(
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=self.daily_seasonality,
            changepoint_prior_scale=self.changepoint_prior_scale,
            seasonality_prior_scale=self.seasonality_prior_scale,
            holidays_prior_scale=self.holidays_prior_scale
        )
        
        # Add custom seasonalities if needed
        if len(prophet_data) > 252 * 2:  # At least 2 years of data
            self.model.add_seasonality(name='monthly', period=30.5, fourier_order=5)
        
        # Fit the model
        if verbose:
            self.model.fit(prophet_data)
        else:
            # Suppress Prophet's verbose output
            import logging
            logging.getLogger('prophet').setLevel(logging.WARNING)
            self.model.fit(prophet_data)
            logging.getLogger('prophet').setLevel(logging.INFO)
        
        self.is_fitted = True
        
        print(f"✓ Prophet model training completed")
        
        return self.model
    
    def predict(self, steps=20, freq='D'):
        """
        Generate predictions
        
        Args:
            steps (int): Number of steps to predict
            freq (str): Frequency of predictions ('D' for daily)
        
        Returns:
            pd.DataFrame: Predictions with confidence intervals
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        if not PROPHET_AVAILABLE:
            # Return dummy predictions
            dates = pd.date_range(start=pd.Timestamp.now(), periods=steps, freq=freq)
            return pd.DataFrame({
                'ds': dates,
                'yhat': np.full(steps, 100.0),
                'yhat_lower': np.full(steps, 95.0),
                'yhat_upper': np.full(steps, 105.0)
            })
        
        # Create future dataframe
        future = self.model.make_future_dataframe(periods=steps, freq=freq)
        
        # Make predictions
        forecast = self.model.predict(future)
        
        # Return only the forecasted period
        return forecast.tail(steps)
    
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
            self.fit(train_data, target_column, verbose=False)
            
            # Generate forecasts
            forecast_df = self.predict(steps=forecast_horizon)
            forecasts = forecast_df['yhat'].values
            
            return forecasts
            
        except Exception as e:
            print(f"Error in Prophet rolling prediction: {str(e)}")
            # Return naive forecast (last value repeated)
            last_value = train_data[target_column].iloc[-1]
            return np.full(forecast_horizon, last_value)
    
    def plot_forecast(self, data, target_column='Close', forecast_steps=20, figsize=(12, 8)):
        """
        Plot historical data with forecasts
        
        Args:
            data (pd.DataFrame): Historical data
            target_column (str): Target column name
            forecast_steps (int): Number of forecast steps
            figsize (tuple): Figure size
        """
        if not self.is_fitted:
            print("Model must be fitted before plotting forecasts")
            return
        
        # Generate forecasts
        forecast_df = self.predict(steps=forecast_steps)
        
        # Create the plot
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot historical data (last 100 points for clarity)
        recent_data = data[target_column].tail(100)
        ax.plot(recent_data.index, recent_data.values, 'b-', label='Historical', linewidth=2)
        
        # Plot forecasts
        ax.plot(forecast_df['ds'], forecast_df['yhat'], 'r-', label='Prophet Forecast', linewidth=2)
        
        # Plot confidence intervals
        ax.fill_between(
            forecast_df['ds'],
            forecast_df['yhat_lower'],
            forecast_df['yhat_upper'],
            alpha=0.3,
            color='red',
            label='95% Confidence Interval'
        )
        
        ax.set_title('Prophet Forecast')
        ax.set_xlabel('Date')
        ax.set_ylabel('Price')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
    
    def plot_components(self, data, target_column='Close', figsize=(12, 10)):
        """
        Plot Prophet model components
        
        Args:
            data (pd.DataFrame): Historical data
            target_column (str): Target column name
            figsize (tuple): Figure size
        """
        if not self.is_fitted:
            print("Model must be fitted before plotting components")
            return
        
        if not PROPHET_AVAILABLE:
            print("Prophet not available. Cannot plot components.")
            return
        
        # Create future dataframe for the entire period
        prophet_data = self.prepare_data(data, target_column)
        future = self.model.make_future_dataframe(periods=0)
        forecast = self.model.predict(future)
        
        # Plot components
        fig = self.model.plot_components(forecast, figsize=figsize)
        plt.tight_layout()
        plt.show()
    
    def get_changepoints(self):
        """
        Get detected changepoints
        
        Returns:
            pd.DataFrame: Changepoints with their effects
        """
        if not self.is_fitted:
            return {"error": "Model not fitted"}
        
        if not PROPHET_AVAILABLE:
            return {"error": "Prophet not available"}
        
        # Get changepoints
        changepoints = self.model.changepoints
        deltas = self.model.params['delta'].mean(axis=0)
        
        changepoint_df = pd.DataFrame({
            'changepoint': changepoints,
            'delta': deltas
        })
        
        # Sort by absolute delta (impact)
        changepoint_df['abs_delta'] = np.abs(changepoint_df['delta'])
        changepoint_df = changepoint_df.sort_values('abs_delta', ascending=False)
        
        return changepoint_df
    
    def cross_validation(self, data, target_column='Close', initial='730 days', 
                        period='180 days', horizon='30 days'):
        """
        Perform cross-validation
        
        Args:
            data (pd.DataFrame): Historical data
            target_column (str): Target column name
            initial (str): Initial training period
            period (str): Period between cutoff dates
            horizon (str): Forecast horizon
        
        Returns:
            pd.DataFrame: Cross-validation results
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before cross-validation")
        
        if not PROPHET_AVAILABLE:
            print("Prophet not available. Cannot perform cross-validation.")
            return None
        
        try:
            from prophet.diagnostics import cross_validation, performance_metrics
            
            # Prepare data
            prophet_data = self.prepare_data(data, target_column)
            
            # Perform cross-validation
            df_cv = cross_validation(
                self.model, 
                initial=initial, 
                period=period, 
                horizon=horizon
            )
            
            # Calculate performance metrics
            df_p = performance_metrics(df_cv)
            
            print("Cross-validation Performance Metrics:")
            print(df_p.describe())
            
            return df_cv, df_p
            
        except Exception as e:
            print(f"Error in cross-validation: {str(e)}")
            return None
    
    def get_model_summary(self):
        """
        Get model summary information
        
        Returns:
            dict: Model summary
        """
        if not self.is_fitted:
            return {"error": "Model not fitted"}
        
        summary = {
            "model_type": "Prophet",
            "yearly_seasonality": self.yearly_seasonality,
            "weekly_seasonality": self.weekly_seasonality,
            "daily_seasonality": self.daily_seasonality,
            "changepoint_prior_scale": self.changepoint_prior_scale,
            "seasonality_prior_scale": self.seasonality_prior_scale,
            "holidays_prior_scale": self.holidays_prior_scale,
            "n_changepoints": len(self.model.changepoints) if PROPHET_AVAILABLE else 0
        }
        
        return summary
    
    def save_model(self, filepath):
        """
        Save the fitted model
        
        Args:
            filepath (str): Path to save the model
        """
        if not self.is_fitted:
            print("No fitted model to save")
            return
        
        try:
            import joblib
            joblib.dump(self.model, filepath)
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
            import joblib
            self.model = joblib.load(filepath)
            self.is_fitted = True
            print(f"✓ Model loaded from {filepath}")
        except Exception as e:
            print(f"Error loading model: {str(e)}")
