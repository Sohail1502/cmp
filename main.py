from src.data_loader import DataLoader
from src.features import FeatureEngineer
from src.model import ModelTrainer
# from src.dl_model import LSTMModel
from src.backtest import Backtester
from src.terminal_utils import plot_ascii_chart
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse

def plot_predictions(dates, actual, predicted, title, filename="prediction_vs_actual.png"):
    plt.figure(figsize=(12, 6))
    plt.plot(dates, actual, label='Actual Price', color='blue', alpha=0.7)
    plt.plot(dates, predicted, label='Predicted Price', color='orange', alpha=0.7, linestyle='--')
    plt.title(title)
    plt.xlabel('Date')
    plt.ylabel('Price ($)')
    plt.legend()
    plt.grid(True)
    plt.savefig(filename)
    print(f"Prediction comparison plot saved to {filename}")

def main():
    parser = argparse.ArgumentParser(description='Crypto Trading Bot')
    parser.add_argument('--ticker', type=str, default='BTC-USD', help='Ticker symbol')
    parser.add_argument('--days', type=int, default=7, help='Prediction horizon in days')
    parser.add_argument('--model', type=str, default='xgb', choices=['xgb', 'lstm'], help='Model type: xgb or lstm')
    parser.add_argument('--epochs', type=int, default=20, help='Epochs for LSTM')
    parser.add_argument('--train', action='store_true', help='Train the model')
    args = parser.parse_args()

    print(f"--- Starting Crypto Bot for {args.ticker} (Model: {args.model.upper()}) ---")
    
    # 1. Load Data
    loader = DataLoader()
    raw_df = loader.fetch_data(args.ticker)
    current_price = loader.get_current_price(args.ticker)
    print(f"Current Live Price: ${current_price:,.2f}")
    # 1.1 Load Fear and Greed Index
    fg_df = loader.fetch_fear_and_greed()
    if fg_df is not None:
        print(f"Fear & Greed Index loaded. Shape: {fg_df.shape}")
        # Merge
        # F&G has no timezone, crypto might have one. Align indices.
        if raw_df.index.tz is not None and fg_df.index.tz is None:
             fg_df.index = fg_df.index.tz_localize(raw_df.index.tz)
        
        raw_df = raw_df.join(fg_df, how='left')
        
        # Forward fill F&G data as it is daily
        raw_df['fng_value'] = raw_df['fng_value'].ffill()
        raw_df['fng_class'] = raw_df['fng_class'].ffill()
        
        # Drop fng_class for now as models expect numeric, or we could encode it. 
        # For simplicity in this iteration, we use fng_value only or drop NaNs effectively later
        raw_df.drop(columns=['fng_class'], inplace=True)
    else:
        print("Warning: Could not load Fear & Greed Index.")


    # 2. Feature Engineering
    fe = FeatureEngineer()
    df = fe.add_technical_indicators(raw_df)
    df = fe.create_target(df, lookforward=args.days)
    df.dropna(inplace=True)
    
    print(f"Data processed. Shape: {df.shape}")

    # variables to hold final arrays for plotting/backtesting
    final_test_dates = None
    final_actual_prices = None
    final_predicted_prices = None

    # 3. Model Training & Prediction Logic
    if args.model == 'xgb':
        # XGBoost Flow
        trainer = ModelTrainer()
        print(f"Training XGBoost Regressor...")
        model, X_test, y_test, predictions = trainer.train(df)
        trainer.save_model()
        
        # Backtest Signals
        test_close_prices = df.loc[X_test.index, 'Close']
        signals = (predictions > test_close_prices).astype(int)
        test_signals = pd.Series(signals.values, index=X_test.index)
        
        # For Plotting
        final_test_dates = X_test.index
        final_actual_prices = test_close_prices.values
        final_predicted_prices = predictions
        
        # Future Prediction
        latest_data = df.iloc[[-1]]
        latest_close = latest_data['Close'].values[0]
        pred_future_price = trainer.predict(latest_data)[0]

    elif args.model == 'lstm':
        # LSTM Flow
        # Scale Data first
        df_scaled, scaler, target_scaler = fe.scale_data(df)
        
        # Create Sequences
        time_steps = 60
        target_col = 'target'
        X, y = fe.create_sequences(df_scaled.drop(columns=[target_col] if target_col in df_scaled else []), df_scaled[target_col], time_steps)
        
        # Split
        train_size = int(len(X) * 0.8)
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]
        
        # Train
        from src.dl_model import LSTMModel
        trainer = LSTMModel()
        print(f"Training LSTM Model ({args.epochs} epochs)...")
        trainer.train(X_train, y_train, X_val=X_test, y_val=y_test, epochs=args.epochs)
        trainer.save_model()
        
        # Predictions (Scaled)
        predictions_scaled = trainer.predict(X_test)
        
        # Inverse Transform Predictions using target_scaler
        pred_unscaled = target_scaler.inverse_transform(predictions_scaled).flatten()
        
        # Backtest Signals
        test_index = df.index[train_size + time_steps : train_size + time_steps + len(X_test)]
        test_close_prices = df.loc[test_index, 'Close']
        
        signals = (pred_unscaled > test_close_prices.values).astype(int)
        test_signals = pd.Series(signals, index=test_index)
        
        # For Plotting
        final_test_dates = test_index
        final_actual_prices = test_close_prices.values
        final_predicted_prices = pred_unscaled

        # Future Prediction
        last_sequence = df_scaled.iloc[-time_steps:].drop(columns=[target_col]).values
        last_sequence = last_sequence.reshape((1, time_steps, last_sequence.shape[1]))
        
        pred_scaled = trainer.predict(last_sequence)
        pred_future_price = target_scaler.inverse_transform(pred_scaled)[0][0]
        
        latest_close = df['Close'].iloc[-1]

    # --- Plotting ---
    if final_predicted_prices is not None:
        plot_predictions(
            final_test_dates, 
            final_actual_prices, 
            final_predicted_prices, 
            f'Actual vs Predicted Price ({args.ticker}) - {args.model.upper()}',
            filename='prediction_vs_actual.png'
        )
        
    if final_predicted_prices is not None and final_actual_prices is not None:
        # Correlation
        correlation = np.corrcoef(final_actual_prices, final_predicted_prices)[0, 1]
        print(f"\nCorrelation between Actual and Predicted: {correlation:.4f}")
        
        # Terminal Plot
        print(f"\n--- Terminal Graph (Actual: @, Predicted: .) ---")
        plot_ascii_chart(
            [final_actual_prices, final_predicted_prices], 
            labels=['Actual', 'Predicted'],
            height=20,
            width=100
        )

    # 4. Backtesting
    print("\n--- Running Backtest on Test Data ---")
    bt = Backtester(commission=0.001, slippage=0.001)
    # Get subset of prices matching test signals
    test_prices_df = df.loc[test_signals.index]
    bt_results = bt.run_backtest(test_prices_df, test_signals)
    metrics = bt.calculate_metrics(bt_results)
    
    for k, v in metrics.items():
        print(f"{k}: {v:.2f}")
    
    bt.plot_results(bt_results)

    # 5. Report
    price_change = pred_future_price - latest_close
    pct_change = (price_change / latest_close) * 100
    signal = "BUY" if pred_future_price > latest_close else "SELL"
    
    print(f"\n======================================")
    print(f"PREDICTION FOR {args.days} DAYS AHEAD")
    print(f"Current Close: ${latest_close:,.2f}")
    live_price = loader.get_current_price(args.ticker)
    print(f"Current Price Now: ${live_price:,.2f}")
    time_now = pd.Timestamp.now()
    # Attempt to get latest F&G from loader or df?
    # Since we didn't store loader in a var accessible here easily without re-fetching or using df
    # Let's peek at the df latest
    if 'fng_value' in df.columns:
        latest_fng = df['fng_value'].iloc[-1]
        print(f"Current Fear & Greed: {latest_fng:.0f}")

    print(f"Predicted Price: ${pred_future_price:,.2f}")
    print(f"Expected Change: {pct_change:+.2f}%")

    # Altcoin Season Index
    alt_index = loader.calculate_current_altseason_index()
    if alt_index is not None:
        print(f"Altcoin Season Index: {alt_index} (Simulated)")

    print(f"Signal: {signal}")
    print(f"DISCLAIMER: Trading crypto involves high risk. This is for research only.")
    print(f"======================================")

if __name__ == "__main__":
    main()
