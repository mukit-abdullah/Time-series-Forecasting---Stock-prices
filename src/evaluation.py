"""
Model Evaluation and Validation Framework
Implements rolling window validation and comprehensive metrics for time series forecasting
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class TimeSeriesEvaluator:
    """
    Comprehensive evaluation framework for time series forecasting models
    """
    
    def __init__(self, forecast_horizon=20, validation_type='expanding'):
        """
        Initialize the evaluator
        
        Args:
            forecast_horizon (int): Number of periods to forecast
            validation_type (str): 'expanding' or 'sliding' window
        """
        self.forecast_horizon = forecast_horizon
        self.validation_type = validation_type
        self.results = {}
        
    def calculate_metrics(self, y_true, y_pred):
        """
        Calculate comprehensive forecasting metrics
        
        Args:
            y_true (array-like): Actual values
            y_pred (array-like): Predicted values
        
        Returns:
            dict: Dictionary of metrics
        """
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Remove any NaN values
        mask = ~(np.isnan(y_true) | np.isnan(y_pred))
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        
        if len(y_true) == 0:
            return {
                'RMSE': np.nan,
                'MAE': np.nan,
                'MAPE': np.nan,
                'Directional_Accuracy': np.nan,
                'R2': np.nan,
                'Bias': np.nan,
                'Theil_U': np.nan
            }
        
        # Basic metrics
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        
        # Directional Accuracy
        if len(y_true) > 1:
            true_direction = np.diff(y_true) > 0
            pred_direction = np.diff(y_pred) > 0
            directional_accuracy = np.mean(true_direction == pred_direction) * 100
        else:
            directional_accuracy = np.nan
        
        # R-squared
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else np.nan
        
        # Bias
        bias = np.mean(y_pred - y_true)
        
        # Theil's U statistic
        numerator = np.sqrt(np.mean((y_pred - y_true) ** 2))
        denominator = np.sqrt(np.mean(y_true ** 2)) + np.sqrt(np.mean(y_pred ** 2))
        theil_u = numerator / denominator if denominator != 0 else np.nan
        
        return {
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape,
            'Directional_Accuracy': directional_accuracy,
            'R2': r2,
            'Bias': bias,
            'Theil_U': theil_u
        }
    
    def rolling_window_validation(self, data, target_column, model_func, 
                                 min_train_size=252, step_size=1):
        """
        Perform rolling window validation
        
        Args:
            data (pd.DataFrame): Time series data
            target_column (str): Target column name
            model_func (callable): Function that takes (train_data, test_size) and returns predictions
            min_train_size (int): Minimum training size (default: 1 year = 252 trading days)
            step_size (int): Step size for rolling window
        
        Returns:
            dict: Validation results
        """
        print(f"Starting rolling window validation...")
        print(f"Forecast horizon: {self.forecast_horizon} days")
        print(f"Validation type: {self.validation_type}")
        print(f"Minimum training size: {min_train_size} days")
        
        # Prepare data
        data_clean = data.dropna()
        total_size = len(data_clean)
        
        # Calculate number of validation windows
        max_start_idx = total_size - self.forecast_horizon - min_train_size
        n_windows = max(1, max_start_idx // step_size)
        
        print(f"Total data points: {total_size}")
        print(f"Number of validation windows: {n_windows}")
        
        # Storage for results
        all_predictions = []
        all_actuals = []
        window_metrics = []
        
        for i in range(0, max_start_idx, step_size):
            window_num = i // step_size + 1
            print(f"\nProcessing window {window_num}/{n_windows}")
            
            # Define training and test indices
            if self.validation_type == 'expanding':
                train_start = 0
                train_end = min_train_size + i
            else:  # sliding window
                train_start = i
                train_end = min_train_size + i
            
            test_start = train_end
            test_end = test_start + self.forecast_horizon
            
            # Extract data
            train_data = data_clean.iloc[train_start:train_end]
            test_data = data_clean.iloc[test_start:test_end]
            
            if len(test_data) < self.forecast_horizon:
                print(f"Insufficient test data for window {window_num}, skipping...")
                continue
            
            print(f"  Train: {train_data.index[0].date()} to {train_data.index[-1].date()} ({len(train_data)} days)")
            print(f"  Test:  {test_data.index[0].date()} to {test_data.index[-1].date()} ({len(test_data)} days)")
            
            try:
                # Get predictions from model
                predictions = model_func(train_data, self.forecast_horizon)
                
                if len(predictions) != len(test_data):
                    print(f"  Warning: Prediction length mismatch. Expected {len(test_data)}, got {len(predictions)}")
                    continue
                
                # Store results
                actuals = test_data[target_column].values
                all_predictions.extend(predictions)
                all_actuals.extend(actuals)
                
                # Calculate metrics for this window
                window_metrics_dict = self.calculate_metrics(actuals, predictions)
                window_metrics_dict['window'] = window_num
                window_metrics_dict['train_start'] = train_data.index[0]
                window_metrics_dict['train_end'] = train_data.index[-1]
                window_metrics_dict['test_start'] = test_data.index[0]
                window_metrics_dict['test_end'] = test_data.index[-1]
                window_metrics.append(window_metrics_dict)
                
                print(f"  RMSE: {window_metrics_dict['RMSE']:.4f}")
                print(f"  MAE: {window_metrics_dict['MAE']:.4f}")
                print(f"  MAPE: {window_metrics_dict['MAPE']:.2f}%")
                
            except Exception as e:
                print(f"  Error in window {window_num}: {str(e)}")
                continue
        
        # Calculate overall metrics
        overall_metrics = self.calculate_metrics(all_actuals, all_predictions)
        
        # Create results summary
        results = {
            'overall_metrics': overall_metrics,
            'window_metrics': pd.DataFrame(window_metrics),
            'predictions': np.array(all_predictions),
            'actuals': np.array(all_actuals),
            'n_windows': len(window_metrics),
            'forecast_horizon': self.forecast_horizon,
            'validation_type': self.validation_type
        }
        
        print(f"\n" + "="*60)
        print("ROLLING WINDOW VALIDATION RESULTS")
        print("="*60)
        print(f"Completed {len(window_metrics)} validation windows")
        print(f"Overall RMSE: {overall_metrics['RMSE']:.4f}")
        print(f"Overall MAE: {overall_metrics['MAE']:.4f}")
        print(f"Overall MAPE: {overall_metrics['MAPE']:.2f}%")
        print(f"Overall Directional Accuracy: {overall_metrics['Directional_Accuracy']:.2f}%")
        print(f"Overall R²: {overall_metrics['R2']:.4f}")
        
        return results
    
    def compare_models(self, model_results, model_names=None):
        """
        Compare multiple models' performance
        
        Args:
            model_results (dict): Dictionary of model results
            model_names (list): List of model names (optional)
        
        Returns:
            pd.DataFrame: Comparison table
        """
        if model_names is None:
            model_names = list(model_results.keys())
        
        comparison_data = []
        
        for name in model_names:
            if name in model_results:
                metrics = model_results[name]['overall_metrics']
                comparison_data.append({
                    'Model': name,
                    'RMSE': metrics['RMSE'],
                    'MAE': metrics['MAE'],
                    'MAPE': metrics['MAPE'],
                    'Directional_Accuracy': metrics['Directional_Accuracy'],
                    'R²': metrics['R2'],
                    'Bias': metrics['Bias'],
                    'Theil_U': metrics['Theil_U']
                })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Rank models (lower is better for most metrics, higher for R² and Directional Accuracy)
        comparison_df['RMSE_Rank'] = comparison_df['RMSE'].rank()
        comparison_df['MAE_Rank'] = comparison_df['MAE'].rank()
        comparison_df['MAPE_Rank'] = comparison_df['MAPE'].rank()
        comparison_df['DA_Rank'] = comparison_df['Directional_Accuracy'].rank(ascending=False)
        comparison_df['R2_Rank'] = comparison_df['R2'].rank(ascending=False)
        
        # Calculate average rank
        rank_columns = ['RMSE_Rank', 'MAE_Rank', 'MAPE_Rank', 'DA_Rank', 'R2_Rank']
        comparison_df['Average_Rank'] = comparison_df[rank_columns].mean(axis=1)
        comparison_df['Overall_Rank'] = comparison_df['Average_Rank'].rank()
        
        # Sort by overall rank
        comparison_df = comparison_df.sort_values('Overall_Rank')
        
        return comparison_df
    
    def plot_validation_results(self, results, model_name="Model", figsize=(15, 10)):
        """
        Plot comprehensive validation results
        
        Args:
            results (dict): Results from rolling_window_validation
            model_name (str): Name of the model
            figsize (tuple): Figure size
        """
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle(f'{model_name} - Rolling Window Validation Results', fontsize=16)
        
        # 1. Actual vs Predicted scatter plot
        axes[0, 0].scatter(results['actuals'], results['predictions'], alpha=0.6)
        min_val = min(results['actuals'].min(), results['predictions'].min())
        max_val = max(results['actuals'].max(), results['predictions'].max())
        axes[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        axes[0, 0].set_xlabel('Actual Values')
        axes[0, 0].set_ylabel('Predicted Values')
        axes[0, 0].set_title('Actual vs Predicted')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Add R² to the plot
        r2 = results['overall_metrics']['R2']
        axes[0, 0].text(0.05, 0.95, f'R² = {r2:.4f}', transform=axes[0, 0].transAxes, 
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # 2. Residuals plot
        residuals = results['actuals'] - results['predictions']
        axes[0, 1].scatter(results['predictions'], residuals, alpha=0.6)
        axes[0, 1].axhline(y=0, color='r', linestyle='--')
        axes[0, 1].set_xlabel('Predicted Values')
        axes[0, 1].set_ylabel('Residuals')
        axes[0, 1].set_title('Residuals vs Predicted')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Metrics over validation windows
        if len(results['window_metrics']) > 1:
            window_df = results['window_metrics']
            axes[1, 0].plot(window_df['window'], window_df['RMSE'], 'o-', label='RMSE')
            axes[1, 0].plot(window_df['window'], window_df['MAE'], 's-', label='MAE')
            axes[1, 0].set_xlabel('Validation Window')
            axes[1, 0].set_ylabel('Error')
            axes[1, 0].set_title('Error Metrics Over Time')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        else:
            axes[1, 0].text(0.5, 0.5, 'Single validation window', 
                           ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Error Metrics Over Time')
        
        # 4. Error distribution
        axes[1, 1].hist(residuals, bins=30, alpha=0.7, edgecolor='black')
        axes[1, 1].axvline(residuals.mean(), color='red', linestyle='--', 
                          label=f'Mean: {residuals.mean():.4f}')
        axes[1, 1].set_xlabel('Residuals')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Residuals Distribution')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Print summary statistics
        print(f"\n{model_name} - Validation Summary:")
        print("-" * 50)
        print(f"Number of validation windows: {results['n_windows']}")
        print(f"Total predictions: {len(results['predictions'])}")
        print(f"RMSE: {results['overall_metrics']['RMSE']:.4f}")
        print(f"MAE: {results['overall_metrics']['MAE']:.4f}")
        print(f"MAPE: {results['overall_metrics']['MAPE']:.2f}%")
        print(f"Directional Accuracy: {results['overall_metrics']['Directional_Accuracy']:.2f}%")
        print(f"R²: {results['overall_metrics']['R2']:.4f}")
        print(f"Bias: {results['overall_metrics']['Bias']:.4f}")
        
        # Residual statistics
        print(f"\nResidual Statistics:")
        print(f"Mean: {residuals.mean():.4f}")
        print(f"Std: {residuals.std():.4f}")
        print(f"Skewness: {stats.skew(residuals):.4f}")
        print(f"Kurtosis: {stats.kurtosis(residuals):.4f}")
    
    def plot_model_comparison(self, comparison_df, figsize=(12, 8)):
        """
        Plot model comparison results
        
        Args:
            comparison_df (pd.DataFrame): Comparison results from compare_models
            figsize (tuple): Figure size
        """
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('Model Performance Comparison', fontsize=16)
        
        models = comparison_df['Model']
        
        # 1. RMSE comparison
        axes[0, 0].bar(models, comparison_df['RMSE'])
        axes[0, 0].set_title('Root Mean Square Error (RMSE)')
        axes[0, 0].set_ylabel('RMSE')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. MAE comparison
        axes[0, 1].bar(models, comparison_df['MAE'])
        axes[0, 1].set_title('Mean Absolute Error (MAE)')
        axes[0, 1].set_ylabel('MAE')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. MAPE comparison
        axes[1, 0].bar(models, comparison_df['MAPE'])
        axes[1, 0].set_title('Mean Absolute Percentage Error (MAPE)')
        axes[1, 0].set_ylabel('MAPE (%)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 4. Directional Accuracy comparison
        axes[1, 1].bar(models, comparison_df['Directional_Accuracy'])
        axes[1, 1].set_title('Directional Accuracy')
        axes[1, 1].set_ylabel('Accuracy (%)')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
        
        # Print ranking
        print("\nModel Ranking (1 = Best):")
        print("-" * 40)
        for _, row in comparison_df.iterrows():
            print(f"{int(row['Overall_Rank'])}. {row['Model']} (Avg Rank: {row['Average_Rank']:.2f})")
    
    def save_results(self, results, model_name, filepath):
        """
        Save validation results to file
        
        Args:
            results (dict): Validation results
            model_name (str): Model name
            filepath (str): File path to save
        """
        # Prepare data for saving
        save_data = {
            'model_name': model_name,
            'overall_metrics': results['overall_metrics'],
            'forecast_horizon': results['forecast_horizon'],
            'validation_type': results['validation_type'],
            'n_windows': results['n_windows']
        }
        
        # Save window metrics if available
        if len(results['window_metrics']) > 0:
            results['window_metrics'].to_csv(f"{filepath}_window_metrics.csv", index=False)
        
        # Save predictions vs actuals
        pred_df = pd.DataFrame({
            'actual': results['actuals'],
            'predicted': results['predictions']
        })
        pred_df.to_csv(f"{filepath}_predictions.csv", index=False)
        
        print(f"✓ Results saved to {filepath}_*.csv")
