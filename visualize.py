import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

def plot_backtest_results(equity_csv="logs/equity_curve.csv", trade_csv="logs/trade_log.csv"):
    if not os.path.exists(equity_csv):
        print(f"Error: {equity_csv} not found. Run backtest first.")
        return

    # Load data
    eq = pd.read_csv(equity_csv)
    eq['ts'] = pd.to_datetime(eq['ts'])
    eq.set_index('ts', inplace=True)

    trades = None
    if os.path.exists(trade_csv):
        trades = pd.read_csv(trade_csv)
        trades['ts'] = pd.to_datetime(trades['ts'])

    # Calculate drawdown
    eq['rolling_max'] = eq['balance'].cummax()
    eq['drawdown'] = (eq['balance'] - eq['rolling_max']) / eq['rolling_max']

    # Create figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [3, 1]})
    fig.patch.set_facecolor('#f8f9fa')
    
    # 1. Equity Curve
    ax1.plot(eq.index, eq['balance'], color='#2ca02c', linewidth=2, label='Portfolio Balance')
    
    # Plot trades if available
    if trades is not None and not trades.empty:
        buys = trades[trades['side'] == 'BUY']
        sells = trades[trades['side'] == 'SELL']
        
        # Plot buy markers
        if not buys.empty:
            buy_balances = eq.loc[buys['ts'], 'balance'] if all(t in eq.index for t in buys['ts']) else [eq.iloc[eq.index.get_indexer([t], method='nearest')[0]]['balance'] for t in buys['ts']]
            ax1.scatter(buys['ts'], buy_balances, marker='^', color='green', s=100, zorder=5, label='Buy Signal')
            
        # Plot sell markers
        if not sells.empty:
            sell_balances = eq.loc[sells['ts'], 'balance'] if all(t in eq.index for t in sells['ts']) else [eq.iloc[eq.index.get_indexer([t], method='nearest')[0]]['balance'] for t in sells['ts']]
            ax1.scatter(sells['ts'], sell_balances, marker='v', color='red', s=100, zorder=5, label='Sell/Close')

    ax1.set_title('Machine Learning Trading Strategy: Equity Curve', fontsize=16, fontweight='bold', pad=20)
    ax1.set_ylabel('Balance (Normalized to 1.0)', fontsize=12)
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend(loc='upper left', fontsize=10)
    
    # 2. Drawdown
    ax2.fill_between(eq.index, eq['drawdown'] * 100, 0, color='#d62728', alpha=0.3)
    ax2.plot(eq.index, eq['drawdown'] * 100, color='#d62728', linewidth=1)
    ax2.set_title('Drawdown (%)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Drawdown (%)', fontsize=12)
    ax2.set_xlabel('Date', fontsize=12)
    ax2.grid(True, linestyle='--', alpha=0.7)
    
    # Formatting dates
    for ax in [ax1, ax2]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax.xaxis.set_tick_params(rotation=45)
        ax.set_facecolor('#ffffff')

    plt.tight_layout()
    
    # Save plot
    output_path = 'logs/backtest_report.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Professional chart saved to: {output_path}")
    
    # Try to show it if display is available
    try:
        plt.show(block=False)
        plt.pause(3)
        plt.close()
    except Exception:
        pass

if __name__ == "__main__":
    plot_backtest_results()
