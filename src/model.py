from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
import numpy as np
import pandas as pd
import joblib
import os

class ModelTrainer:
    def __init__(self, model_dir='models'):
        self.model_dir = model_dir
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
        
        # Initialize XGBoost Regressor
        self.model = XGBRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )
        self.feature_cols = []

    def train(self, df, target_col='target', test_size=0.2):
        """
        Trains the model using a time-based split.
        """
        # Exclude non-feature columns
        exclude_cols = ['target', 'future_close', 'Open', 'High', 'Low', 'Close', 'Volume', 'Adj Close']
        self.feature_cols = [c for c in df.columns if c not in exclude_cols]
        
        X = df[self.feature_cols]
        y = df[target_col]
        
        # Time Series Split (manual simple split for this demo)
        split_idx = int(len(df) * (1 - test_size))
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
        
        print(f"Training on {len(X_train)} samples, Testing on {len(X_test)} samples.")
        
        self.model.fit(X_train, y_train)
        
        # Evaluation
        train_preds = self.model.predict(X_train)
        test_preds = self.model.predict(X_test)
        
        rmse = np.sqrt(mean_squared_error(y_test, test_preds))
        mae = mean_absolute_error(y_test, test_preds)
        
        print(f"Train RMSE: {np.sqrt(mean_squared_error(y_train, train_preds)):.4f}")
        print(f"Test RMSE: {rmse:.4f}")
        print(f"Test MAE: {mae:.4f}")
        
        return self.model, X_test, y_test, test_preds

    def save_model(self, version='v1'):
        path = os.path.join(self.model_dir, f'xgb_regressor_{version}.joblib')
        joblib.dump(self.model, path)
        print(f"Model saved to {path}")

    def load_model(self, version='v1'):
        path = os.path.join(self.model_dir, f'xgb_regressor_{version}.joblib')
        self.model = joblib.load(path)
        print(f"Model loaded from {path}")

    def predict(self, df):
        # Ensure we only use the features trained on
        X = df[self.feature_cols]
        return self.model.predict(X)
