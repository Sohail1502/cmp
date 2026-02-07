import os

with open('main.py', 'r') as f:
    content = f.read()

# 1. Add import
if 'from src.terminal_utils import plot_ascii_chart' not in content:
    content = content.replace('from src.backtest import Backtester', 'from src.backtest import Backtester\nfrom src.terminal_utils import plot_ascii_chart')

# 2. Add plotting logic
search_block = """            f'Actual vs Predicted Price ({args.ticker}) - {args.model.upper()}',
            filename='prediction_vs_actual.png'
        )"""

replace_block = """            f'Actual vs Predicted Price ({args.ticker}) - {args.model.upper()}',
            filename='prediction_vs_actual.png'
        )
        
    if final_predicted_prices is not None and final_actual_prices is not None:
        # Correlation
        correlation = np.corrcoef(final_actual_prices, final_predicted_prices)[0, 1]
        print(f"\\nCorrelation between Actual and Predicted: {correlation:.4f}")
        
        # Terminal Plot
        print(f"\\n--- Terminal Graph (Actual: @, Predicted: .) ---")
        plot_ascii_chart(
            [final_actual_prices, final_predicted_prices], 
            labels=['Actual', 'Predicted'],
            height=20,
            width=100
        )"""

if search_block in content:
    content = content.replace(search_block, replace_block)
    print("Patched main.py successfully")
else:
    print("Could not find search block")

with open('main.py', 'w') as f:
    f.write(content)
