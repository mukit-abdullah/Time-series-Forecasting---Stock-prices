"""
LSTM Neural Network Model Implementation
Deep learning approach for time series forecasting
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("Warning: TensorFlow not available. Using simple forecasting methods.")

import warnings
warnings.filterwarnings('ignore')

class LSTMForecaster:
    """
    LSTM neural network for time series forecasting
    """
    
    def __init__(self, sequence_length=60, lstm_units=50, dropout_rate=0.2, 
                 epochs=100, batch_size=32, validation_split=0.2):
        """
        Initialize LSTM forecaster
        
        Args:
            sequence_length (int): Length of input sequences
            lstm_units (int): Number of LSTM units
            dropout_rate (float): Dropout rate for regularization
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
            validation_split (float): Validation split ratio
        """
        self.sequence_length = sequence_length
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.validation_split = validation_split
        
        self.model = None
        self.scaler = MinMaxScaler()
        self.history = None
        self.is_fitted = False
        
    def create_sequences(self, data, target_column='Close'):
        """
        Create sequences for LSTM training
        
        Args:
            data (pd.DataFrame): Time series data
            target_column (str): Target column name
        
        Returns:
            tuple: (X, y) sequences
        """
        # Extract target values
        values = data[target_column].values.reshape(-1, 1)
        
        # Scale the data
        scaled_values = self.scaler.fit_transform(values)
        
        X, y = [], []
        
        for i in range(self.sequence_length, len(scaled_values)):
            X.append(scaled_values[i-self.sequence_length:i, 0])
            y.append(scaled_values[i, 0])
        
        return np.array(X), np.array(y)
    
    def build_model(self, input_shape):
        """
        Build LSTM model architecture
        
        Args:
            input_shape (tuple): Input shape for the model
        
        Returns:
            keras.Model: Compiled LSTM model
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for LSTM model")
        
        model = Sequential([
            LSTM(self.lstm_units, return_sequences=True, input_shape=input_shape),
            Dropout(self.dropout_rate),
            
            LSTM(self.lstm_units, return_sequences=True),
            Dropout(self.dropout_rate),
            
            LSTM(self.lstm_units, return_sequences=False),
            Dropout(self.dropout_rate),
            
            Dense(25),
            Dense(1)
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mean_squared_error',
            metrics=['mae']
        )
        
        return model
    
    def fit(self, data, target_column='Close', verbose=True):
        """
        Fit LSTM model to data
        
        Args:
            data (pd.DataFrame): Training data
            target_column (str): Target column name
            verbose (bool): Print training progress
        
        Returns:
            training history
        """
        if not TENSORFLOW_AVAILABLE:
            print("TensorFlow not available. Cannot train LSTM model.")
            return None
        
        print(f"Training LSTM model...")
        print(f"Sequence length: {self.sequence_length}")
        print(f"LSTM units: {self.lstm_units}")
        print(f"Epochs: {self.epochs}")
        
        # Create sequences
        X, y = self.create_sequences(data, target_column)
        
        if len(X) == 0:
            raise ValueError(f"Not enough data to create sequences. Need at least {self.sequence_length + 1} data points.")
        
        print(f"Created {len(X)} training sequences")
        
        # Reshape X for LSTM input (samples, time steps, features)
        X = X.reshape((X.shape[0], X.shape[1], 1))
        
        # Build model
        self.model = self.build_model((X.shape[1], 1))
        
        if verbose:
            print("\nModel Architecture:")
            self.model.summary()
        
        # Define callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1 if verbose else 0
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1 if verbose else 0
            )
        ]
        
        # Train model
        self.history = self.model.fit(
            X, y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=self.validation_split,
            callbacks=callbacks,
            verbose=1 if verbose else 0
        )
        
        self.is_fitted = True
        
        print(f"✓ Model training completed")
        print(f"✓ Final training loss: {self.history.history['loss'][-1]:.6f}")
        print(f"✓ Final validation loss: {self.history.history['val_loss'][-1]:.6f}")
        
        return self.history
    
    def predict(self, data, target_column='Close', steps=1):
        """
        Generate predictions
        
        Args:
            data (pd.DataFrame): Input data
            target_column (str): Target column name
            steps (int): Number of steps to predict
        
        Returns:
            np.array: Predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        if not TENSORFLOW_AVAILABLE:
            # Fallback to simple prediction
            last_value = data[target_column].iloc[-1]
            return np.full(steps, last_value)
        
        # Get the last sequence_length values
        values = data[target_column].values.reshape(-1, 1)
        scaled_values = self.scaler.transform(values)
        
        # Take the last sequence_length values
        last_sequence = scaled_values[-self.sequence_length:]
        
        predictions = []
        current_sequence = last_sequence.copy()
        
        for _ in range(steps):
            # Reshape for prediction
            X_pred = current_sequence.reshape((1, self.sequence_length, 1))
            
            # Make prediction
            pred_scaled = self.model.predict(X_pred, verbose=0)
            
            # Store prediction
            predictions.append(pred_scaled[0, 0])
            
            # Update sequence for next prediction
            current_sequence = np.roll(current_sequence, -1)
            current_sequence[-1] = pred_scaled[0, 0]
        
        # Inverse transform predictions
        predictions = np.array(predictions).reshape(-1, 1)
        predictions = self.scaler.inverse_transform(predictions)
        
        return predictions.flatten()
    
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
            forecasts = self.predict(train_data, target_column, steps=forecast_horizon)
            
            return forecasts
            
        except Exception as e:
            print(f"Error in LSTM rolling prediction: {str(e)}")
            # Return naive forecast (last value repeated)
            last_value = train_data[target_column].iloc[-1]
            return np.full(forecast_horizon, last_value)
    
    def plot_training_history(self, figsize=(12, 4)):
        """
        Plot training history
        
        Args:
            figsize (tuple): Figure size
        """
        if self.history is None:
            print("No training history available")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Plot loss
        ax1.plot(self.history.history['loss'], label='Training Loss')
        ax1.plot(self.history.history['val_loss'], label='Validation Loss')
        ax1.set_title('Model Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot MAE
        ax2.plot(self.history.history['mae'], label='Training MAE')
        ax2.plot(self.history.history['val_mae'], label='Validation MAE')
        ax2.set_title('Model MAE')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('MAE')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Print final metrics
        final_train_loss = self.history.history['loss'][-1]
        final_val_loss = self.history.history['val_loss'][-1]
        final_train_mae = self.history.history['mae'][-1]
        final_val_mae = self.history.history['val_mae'][-1]
        
        print(f"\nFinal Training Metrics:")
        print(f"Loss: {final_train_loss:.6f}")
        print(f"MAE: {final_train_mae:.6f}")
        
        print(f"\nFinal Validation Metrics:")
        print(f"Loss: {final_val_loss:.6f}")
        print(f"MAE: {final_val_mae:.6f}")
        
        # Check for overfitting
        if final_val_loss > final_train_loss * 1.5:
            print("\n⚠️  Warning: Possible overfitting detected (val_loss >> train_loss)")
        else:
            print("\n✓ Model appears to be well-fitted")
    
    def plot_predictions(self, data, target_column='Close', forecast_steps=20, figsize=(12, 6)):
        """
        Plot historical data with predictions
        
        Args:
            data (pd.DataFrame): Historical data
            target_column (str): Target column name
            forecast_steps (int): Number of forecast steps
            figsize (tuple): Figure size
        """
        if not self.is_fitted:
            print("Model must be fitted before plotting predictions")
            return
        
        # Generate predictions
        predictions = self.predict(data, target_column, steps=forecast_steps)
        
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
        
        # Predictions
        plt.plot(forecast_dates, predictions, 'r-', label='LSTM Forecast', linewidth=2)
        
        plt.title('LSTM Forecast')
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
        if not self.is_fitted:
            return {"error": "Model not fitted"}
        
        summary = {
            "model_type": "LSTM",
            "sequence_length": self.sequence_length,
            "lstm_units": self.lstm_units,
            "dropout_rate": self.dropout_rate,
            "epochs_trained": len(self.history.history['loss']) if self.history else 0,
            "final_train_loss": self.history.history['loss'][-1] if self.history else None,
            "final_val_loss": self.history.history['val_loss'][-1] if self.history else None,
            "parameters": self.model.count_params() if self.model else 0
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
        
        if not TENSORFLOW_AVAILABLE:
            print("TensorFlow not available. Cannot save model.")
            return
        
        try:
            self.model.save(filepath)
            # Also save the scaler
            import joblib
            joblib.dump(self.scaler, f"{filepath}_scaler.pkl")
            print(f"✓ Model saved to {filepath}")
        except Exception as e:
            print(f"Error saving model: {str(e)}")
    
    def load_model(self, filepath):
        """
        Load a saved model
        
        Args:
            filepath (str): Path to the saved model
        """
        if not TENSORFLOW_AVAILABLE:
            print("TensorFlow not available. Cannot load model.")
            return
        
        try:
            from tensorflow.keras.models import load_model
            import joblib
            
            self.model = load_model(filepath)
            self.scaler = joblib.load(f"{filepath}_scaler.pkl")
            self.is_fitted = True
            print(f"✓ Model loaded from {filepath}")
        except Exception as e:
            print(f"Error loading model: {str(e)}")
