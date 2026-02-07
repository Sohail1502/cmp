from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import numpy as np
import ta

class FeatureEngineer:
    def __init__(self):
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))
        self.feature_cols = []

    def add_technical_indicators(self, df):
        """
        Adds technical indicators to the dataframe.
        """
        df = df.copy()
        
        # Ensure we have data
        if df.empty:
            return df
        
        # --- Trend Indicators ---
        df['sma_20'] = ta.trend.sma_indicator(df['Close'], window=20)
        df['sma_50'] = ta.trend.sma_indicator(df['Close'], window=50)
        df['ema_12'] = ta.trend.ema_indicator(df['Close'], window=12)
        df['ema_26'] = ta.trend.ema_indicator(df['Close'], window=26)
        
        # --- Momentum Indicators ---
        df['rsi'] = ta.momentum.rsi(df['Close'], window=14)
        df['macd'] = ta.trend.macd(df['Close'])
        df['macd_signal'] = ta.trend.macd_signal(df['Close'])
        df['stoch_k'] = ta.momentum.stoch(df['High'], df['Low'], df['Close'], window=14, smooth_window=3)
        df['stoch_d'] = ta.momentum.stoch_signal(df['High'], df['Low'], df['Close'], window=14, smooth_window=3)
        
        # --- Volatility Indicators ---
        df['bb_high'] = ta.volatility.bollinger_hband(df['Close'], window=20, window_dev=2)
        df['bb_low'] = ta.volatility.bollinger_lband(df['Close'], window=20, window_dev=2)
        df['atr'] = ta.volatility.average_true_range(df['High'], df['Low'], df['Close'], window=14)
        
        # --- Volume Indicators ---
        if 'Volume' in df.columns:
            df['obv'] = ta.volume.on_balance_volume(df['Close'], df['Volume'])

        # --- Statistical & Price Features ---
        df['pct_change'] = df['Close'].pct_change()
        df['log_ret'] = np.log(df['Close'] / df['Close'].shift(1))
        
        # Rolling Stats
        df['rolling_std_20'] = df['Close'].rolling(window=20).std()
        df['rolling_mean_20'] = df['Close'].rolling(window=20).mean()
        df['momentum_10'] = df['Close'] / df['Close'].shift(10) - 1

        # --- Lag Features ---
        for lag in range(1, 8): 
            df[f'close_lag_{lag}'] = df['Close'].shift(lag)
            df[f'return_lag_{lag}'] = df['pct_change'].shift(lag)

        return df

    def scale_data(self, df, feature_cols=None):
        """
        Scales the data using MinMaxScaler.
        Separate scaler for features and target.
        """
        if feature_cols:
            self.feature_cols = feature_cols
        else:
             # Exclude targets and non-numeric
            exclude = ['target', 'future_close', 'Date']
            self.feature_cols = [c for c in df.columns if c not in exclude and np.issubdtype(df[c].dtype, np.number)]
        
        # Replace infs
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        
        scaled_data = self.scaler.fit_transform(df[self.feature_cols])
        df_scaled = pd.DataFrame(scaled_data, columns=self.feature_cols, index=df.index)
        
        # Scale target if present
        if 'target' in df.columns:
            target_reshaped = df['target'].values.reshape(-1, 1)
            target_scaled = self.target_scaler.fit_transform(target_reshaped)
            df_scaled['target'] = target_scaled.flatten()
        
        return df_scaled, self.scaler, self.target_scaler

    def create_sequences(self, data, target, time_steps=60):
        """
        Creates sequences for LSTM.
        data: Feature matrix (numpy array or DF)
        target: Target vector
        time_steps: Number of lookback steps
        
        Returns: 
        X: (Samples, TimeSteps, Features)
        y: (Samples,)
        """
        # Convert to numpy if needed
        X_data = data.values if isinstance(data, pd.DataFrame) else data
        y_data = target.values if isinstance(target, (pd.DataFrame, pd.Series)) else target
        
        X, y = [], []
        for i in range(len(X_data) - time_steps):
            X.append(X_data[i:(i + time_steps)])
            y.append(y_data[i + time_steps])
            
        return np.array(X), np.array(y)

    def create_target(self, df, lookforward=7):
        """
        Creates the target variable for Regression.
        Target: Future Return or Future Price.
        We will use Future Price for this simple implementation to map directly to user request.
        """
        df = df.copy()
        # Future close price
        df['future_close'] = df['Close'].shift(-lookforward)
        
        # Target: The actual future price
        df['target'] = df['future_close']
        
        # Remove the 'future_close' column to avoid data leakage if not needed (it is the target)
        # df.drop(columns=['future_close'], inplace=True)
        
        return df

    def prepare_data(self, df):
        """
        Full pipeline: add indicators, create target, drop NaNs.
        """
        df = self.add_technical_indicators(df)
        df = self.create_target(df)
        df.dropna(inplace=True)
        return df

if __name__ == "__main__":
    # Test stub
    pass
