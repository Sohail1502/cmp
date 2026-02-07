# Walkthrough - Advanced Crypto Bot (Deep Learning & Visualization)

I have successfully upgraded the bot to an **Advanced Architecture** featuring Deep Learning, robust feature engineering, realistic backtesting, and performance visualization.

## Key Upgrades

### 1. Visualization
-   **Graphic Output**: New plot `prediction_vs_actual.png` generated after every run.
-   **Content**: Directly compares the **Actual Price** (Blue) vs **Predicted Price** (Orange) over the test period.
-   **Usage**: Run the bot, then check the file `prediction_vs_actual.png`.

### 2. Deep Learning (LSTM)
-   **LSTM Model**: `src/dl_model.py`.
-   **Usage**: Run with `--model lstm --epochs 20`.

### 3. Advanced Feature Engineering
-   **Features**: Stochastic, MACD, Bollinger Bands, ATR, OBV, Rolling stats, Lags.
-   **Scaling**: MinMax scaling for Deep Learning.

### 4. Realistic Backtesting
-   **Fees**: Accounts for 0.1% commission and slippage.

## How to Run

### Generate Plot with XGBoost
```bash
python main.py --model xgb
```

### Generate Plot with LSTM
```bash
python main.py --model lstm --epochs 20
```

## Visualizations

### Actual vs Predicted Price
![Comparison of Actual vs Predicted Prices](/C:/Users/MOHAMMAD%20RIZWAN/.gemini/antigravity/brain/b0dd1c4a-7dbf-4fc5-b7a8-539a256a0660/prediction_vs_actual.png)

### Backtest Performance
![Backtest Equity Curve](/C:/Users/MOHAMMAD%20RIZWAN/.gemini/antigravity/brain/b0dd1c4a-7dbf-4fc5-b7a8-539a256a0660/backtest_results.png)

## Files
-   `prediction_vs_actual.png`: The requested graph.
-   `backtest_results.png`: Equity curve.
