# Tasks

- [x] Check project structure and entry point <!-- id: 0 -->
    - [x] Understand data fetching `src/data_loader.py` <!-- id: 0.1 -->
    - [x] Understand feature engineering `src/features.py` <!-- id: 0.2 -->
    - [x] Understand model target `src/model.py` <!-- id: 0.3 -->
- [x] Create Implementation Plan <!-- id: 1 -->
- [x] Implement Current Price Display <!-- id: 2 -->
- [x] Implement 1-Week Ahead Prediction <!-- id: 3 -->
- [x] Refine Buy/Sell Signals <!-- id: 4 -->
- [x] Verify changes <!-- id: 5 -->

## Phase 1: Feature Engineering Expansion
- [x] Implement missing Technical Indicators (Stochastic, OBV) <!-- id: 1.1 -->
- [x] Implement Rolling Window Statistics (Volatility, Mean, Momentum) <!-- id: 1.2 -->
- [x] Implement Lag Features (Prices, Indicators) <!-- id: 1.3 -->
- [x] Implement Data Normalization (Scaling) <!-- id: 1.4 -->

## Phase 2: Deep Learning Models (LSTM/GRU)
- [x] create `src/models/dl_models.py` for LSTM/GRU architecture <!-- id: 2.1 -->
- [x] Update `src/data_loader.py` or feature engineer to create sequences (sliding window) <!-- id: 2.2 -->
- [x] Update `model.py` to handle training Deep Learning models <!-- id: 2.3 -->

## Phase 3: Robust Backtesting
- [x] Update `Backtester` to include Transaction Fees (0.1%) <!-- id: 3.1 -->
- [x] Update `Backtester` to include Slippage <!-- id: 3.2 -->
- [x] Implement "HOLD" logic thresholds <!-- id: 3.3 -->

## Phase 4: Model Management & Optimization
- [x] Implement Model Selection/Switching (CLI args for LSTM vs XGBoost) <!-- id: 4.1 -->
- [x] Add Risk Disclaimer and Performance Metrics <!-- id: 4.2 -->
- [x] Verify with LSTM run <!-- id: 4.3 -->
- [x] Implement Actual vs Predicted Graph <!-- id: 4.4 -->
