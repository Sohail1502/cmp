# Crypto Trading Bot with Advanced Sentiment Analysis

A Python-based cryptocurrency trading bot that uses Machine Learning (XGBoost, LSTM) and advanced market sentiment indicators to predict price movements and generate trading signals.

## 🚀 Key Features

### 1. Advanced Machine Learning
- **XGBoost Regressor**: For robust structured data prediction.
- **LSTM (Deep Learning)**: Neural networks for time-series sequence prediction.

### 2. Market Sentiment Analysis
- **Fear & Greed Index**: Automatically fetches the daily "Crypto Fear & Greed Index" from [Alternative.me](https://alternative.me/crypto/fear-and-greed-index/).
    - **Logic**: Integrates this sentiment data as a feature in the model training pipeline to detect market tops (Extreme Greed) and bottoms (Extreme Fear).
    - **Source**: `src/data_loader.py` `fetch_fear_and_greed()`.

### 3. Market Cycle Analysis
- **Altcoin Season Index (Simulated)**: A custom-built index to determine if it's "Altcoin Season" (when altcoins outperform Bitcoin).
    - **Method**: Calculates the percentage of the Top 10 Altcoins (ETH, BNB, SOL, etc.) that have outperformed BTC over the last 90 days.
    - **Output**: A score from 0-100. High scores (>75) indicate Altcoin Season.
    - **Source**: `src/data_loader.py` `calculate_current_altseason_index()`.

### 4. Technical Analysis
- **Indicators**: RSI, MACD, Bollinger Bands, ATR, Moving Averages (SMA/EMA), and more.
- **Lag Features**: Past price returns to capture temporal dependency.

### 5. Backtesting Engine
- Simulates trading with transaction costs (commission & slippage).
- Calculates Sharpe Ratio, Max Drawdown, and Total Return.

---

## 📂 Project Structure

```
├── main.py                 # Entry point: Run this to train/predict
├── requirements.txt        # Python dependencies
├── src/
│   ├── data_loader.py      # Fetches price data (Yahoo Finance) & Sentiment APIs
│   ├── features.py         # Technical indicators & Feature Engineering
│   ├── model.py            # XGBoost Model definition
│   ├── dl_model.py         # LSTM Model definition
│   └── backtest.py         # Backtesting engine logic
└── models/                 # Saved trained models
```

## 🛠️ Installation & Usage

1.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Bot**
    Get a prediction for Bitcoin (BTC-USD) for the next 7 days:
    ```bash
    python main.py --ticker BTC-USD --days 7 --model xgb
    ```

    **Options:**
    - `--model`: `xgb` (default) or `lstm`.
    - `--train`: Retrain the model on latest data.
    - `--days`: Number of days to look ahead (default 7).

3.  **View Results**
    - The script prints a summary report including the **Current Price**, **Fear & Greed Index**, **Altseason Index**, and **Buy/Sell Signal**.
    - Plots are saved as `prediction_vs_actual.png` and `backtest_results.png`.

---

## ⚠️ Disclaimer
This software is for **educational and research purposes only**. Do not use it as financial advice. Cryptocurrency trading involves significant risk.
