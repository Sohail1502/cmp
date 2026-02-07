import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

class Backtester:
    def __init__(self, initial_capital=10000, commission=0.001, slippage=0.001):
        self.initial_capital = initial_capital
        self.commission = commission
        self.slippage = slippage

    def run_backtest(self, df, signals, price_col='Close'):
        """
        Vectorized backtest with costs.
        signals: Series of 1 (Buy/Hold), -1 (Sell/Short - if supported), 0 (Cash).
        For this simplified version: 1 = In Market, 0 = Out of Market.
        """
        backtest_df = df.copy()
        backtest_df['signal'] = signals
        
        # Calculate market returns
        backtest_df['market_return'] = backtest_df[price_col].pct_change()
        
        # Shift signal to align with return (Signal t determines exposure for return t+1)
        # Position: 1 if signal was 1 yesterday.
        backtest_df['position'] = backtest_df['signal'].shift(1).fillna(0)
        
        # Raw Strategy Return
        backtest_df['strategy_return'] = backtest_df['position'] * backtest_df['market_return']
        
        # Calculate Transaction Costs
        # Trade occurs when position changes
        backtest_df['position_change'] = backtest_df['position'].diff().abs()
        # Cost = |Change| * (Commission + Slippage)
        # Assuming simplified cost model relative to capital deployed
        backtest_df['costs'] = backtest_df['position_change'] * (self.commission + self.slippage)
        
        # Net Strategy Return
        backtest_df['net_strategy_return'] = backtest_df['strategy_return'] - backtest_df['costs']
        
        # Cumulative returns
        backtest_df['cumulative_market'] = (1 + backtest_df['market_return']).cumprod() * self.initial_capital
        backtest_df['cumulative_strategy'] = (1 + backtest_df['net_strategy_return'].fillna(0)).cumprod() * self.initial_capital
        
        return backtest_df

    def calculate_metrics(self, backtest_df):
        metrics = {}
        strat_ret = backtest_df['strategy_return']
        
        # CAG (approx) / Total Return
        total_return = (backtest_df['cumulative_strategy'].iloc[-1] - self.initial_capital) / self.initial_capital
        metrics['Total Return (%)'] = total_return * 100
        
        # Sharpe Ratio (assuming 0 risk-free rate for simplicity, annualized)
        metrics['Sharpe Ratio'] = strat_ret.mean() / strat_ret.std() * np.sqrt(252)
        
        # Max Drawdown
        cum_ret = backtest_df['cumulative_strategy']
        running_max = cum_ret.cummax()
        drawdown = (cum_ret - running_max) / running_max
        metrics['Max Drawdown (%)'] = drawdown.min() * 100
        
        return metrics

    def plot_results(self, backtest_df, save_path='backtest_results.png'):
        plt.figure(figsize=(12, 6))
        plt.plot(backtest_df.index, backtest_df['cumulative_market'], label='Market (Buy & Hold)')
        plt.plot(backtest_df.index, backtest_df['cumulative_strategy'], label='ML Strategy')
        plt.title('Equity Curve: ML Strategy vs Market')
        plt.legend()
        plt.grid()
        plt.savefig(save_path)
        print(f"Backtest plot saved to {save_path}")
