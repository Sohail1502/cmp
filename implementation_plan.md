# Implementation Plan - Advanced Crypto Trading Bot

## User Review Required
> [!IMPORTANT]
> **Deep Learning Dependencies**: I will use `tensorflow` (Keras) for the LSTM/GRU models as it's user-friendly and widely used.
>
> **Data Limitations**: External data like "Fear & Greed Index" and "On-chain metrics" usually require specific API keys (e.g., Glassnode, Alternative.meas). I will focus on **Price-derived** advanced features first. If you have API keys, we can add them later.

## Proposed Changes

### 1. Advanced Feature Engineering
#### [MODIFY] [features.py](file:///c:/Users/MOHAMMAD%20RIZWAN/.gemini/antigravity/scratch/crypto_trading_bot/src/features.py)
- **Technical Indicators**: Add Stochastic Oscillator, On-Balance Volume (OBV).
- **Statistical Features**: Add Rolling Variance (Volatility), Rolling Mean, Momentum.
- **Lag Features**: Add lagged columns for Close price and key indicators (e.g., `Close_lag_1`, `RSI_lag_1`).
- **Scaling**: Implement `MinMaxScaler` or `StandardScaler`. Deep Learning models require normalized data.

### 2. Deep Learning Models
#### [NEW] `src/dl_model.py`
- Create a class `LSTMModel` (and optionally `GRUModel`).
- Architecture:
    - Input Layer (Window Size, Features)
    - LSTM Layers (with Dropout)
    - Dense Output Layer (Prediction)

#### [MODIFY] [model.py](file:///c:/Users/MOHAMMAD%20RIZWAN/.gemini/antigravity/scratch/crypto_trading_bot/src/model.py)
- Refactor to support multiple model types.
- Add logic to switch between `XGBRegressor` and `LSTMModel`.

### 3. Data Sequencing for Time Series
#### [MODIFY] [data_loader.py](file:///c:/Users/MOHAMMAD%20RIZWAN/.gemini/antigravity/scratch/crypto_trading_bot/src/data_loader.py)
- LSTM requires 3D input `(Samples, Time Steps, Features)`.
- Add a helper to convert the dataframe into sequences.

### 4. Robust Backtesting
#### [MODIFY] [backtest.py](file:///c:/Users/MOHAMMAD%20RIZWAN/.gemini/antigravity/scratch/crypto_trading_bot/src/backtest.py)
- Add `commission` parameter (default 0.001 for 0.1%).
- Add `slippage` parameter.
- Logic update: Returns calculation must subtract fees on every trade (Change in signal).

### 5. Main Execution
#### [MODIFY] [main.py](file:///c:/Users/MOHAMMAD%20RIZWAN/.gemini/antigravity/scratch/crypto_trading_bot/main.py)
- Add arguments: `--model` (xgb/lstm), `--fee` (0.001).
- Integrate the new pipeline.

## Verification Plan
### Automated Tests
- Run `python main.py --model lstm --days 7 --train` to verify deep learning training.
- Check backtest results to see if fees reduce the total return (sanity check).

### Manual Verification
- Review the loss curves (train vs validation) for the LSTM model.
