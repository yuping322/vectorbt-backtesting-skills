"""
EMA Crossover Parameter Optimization - VectorBT + yfinance
Strategy: Buy when Fast EMA crosses above Slow EMA, sell on cross below.
Symbol: RELIANCE.NS (Reliance Industries Ltd. on NSE)
Interval: 1d (Daily)
Optimization: Grid search across Fast EMA (5-50) and Slow EMA (10-60)
Indicators: TA-Lib EMA exclusively.
Fees: Indian delivery equity model (0.111% + Rs 20/order).
Benchmark: NIFTY 50 Index (^NSEI) via yfinance.
"""

import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import talib as tl
import vectorbt as vbt
from dotenv import find_dotenv, load_dotenv
from tqdm import tqdm

# --- Config ---
script_dir = Path(__file__).resolve().parent
load_dotenv(find_dotenv(), override=False)
project_root = Path(find_dotenv()).resolve().parent
rules_dir = project_root / ".agents" / "skills" / "vectorbt-expert" / "rules"
if str(rules_dir) not in sys.path:
    sys.path.insert(0, str(rules_dir))

from market_data import MarketDataConfig, fetch_market_data, get_default_benchmark

SYMBOL = "RELIANCE.NS"  # NSE ticker for yfinance
MARKET = os.getenv("DEFAULT_MARKET", "CN")
PROVIDER = "yfinance"
EXCHANGE = None
INTERVAL = "1d"
INIT_CASH = 1_000_000
FEES = 0.00111              # 0.111% per side (Indian delivery: STT + statutory)
FIXED_FEES = 20             # Rs 20 per order (entry and exit)
ALLOCATION = 0.75
BENCHMARK_SYMBOL = "^NSEI"  # NIFTY 50 Index (yfinance)
BENCHMARK_PROVIDER = "yfinance"
BENCHMARK_EXCHANGE = None

# Parameter ranges
FAST_EMA_RANGE = range(5, 51, 5)    # 5, 10, 15, 20, 25, 30, 35, 40, 45, 50
SLOW_EMA_RANGE = range(10, 61, 5)   # 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60

# --- Fetch Data ---
end_date = datetime.now()
start_date = end_date - timedelta(days=365 * 3)

print(f"Fetching {SYMBOL} {INTERVAL} data from {start_date.date()} to {end_date.date()}")

data_config = MarketDataConfig(
    market=MARKET,
    provider=PROVIDER,
    exchange=EXCHANGE,
    benchmark_symbol=BENCHMARK_SYMBOL,
    benchmark_exchange=BENCHMARK_EXCHANGE,
    benchmark_provider=BENCHMARK_PROVIDER,
)

df = fetch_market_data(
    symbol=SYMBOL,
    interval=INTERVAL,
    start_date=start_date,
    end_date=end_date,
    config=data_config,
)

close = df["close"]
print(f"Data loaded: {len(df)} bars from {df.index[0].date()} to {df.index[-1].date()}")

# --- Simple exrem function ---
def exrem(buy, sell):
    """Remove excessive signals - alternating buy/sell only"""
    buy = buy.copy()
    sell = sell.copy()
    position = 0
    for i in range(len(buy)):
        if buy.iloc[i] and position == 0:
            position = 1
        elif buy.iloc[i] and position == 1:
            buy.iloc[i] = False
        elif sell.iloc[i] and position == 1:
            position = 0
        elif sell.iloc[i] and position == 0:
            sell.iloc[i] = False
    return buy, sell

# --- Optimization Loop ---
print(f"\nOptimizing EMA Crossover: Fast EMA {list(FAST_EMA_RANGE)}, Slow EMA {list(SLOW_EMA_RANGE)}")
print(f"Total combinations: {len(FAST_EMA_RANGE) * len(SLOW_EMA_RANGE)}")

results = []

for fast_ema in tqdm(FAST_EMA_RANGE, desc="Optimizing"):
    for slow_ema in SLOW_EMA_RANGE:
        # Skip invalid combinations (fast must be < slow)
        if fast_ema >= slow_ema:
            continue
        
        # Calculate EMAs using TA-Lib
        ema_fast = pd.Series(tl.EMA(close.values, timeperiod=fast_ema), index=close.index)
        ema_slow = pd.Series(tl.EMA(close.values, timeperiod=slow_ema), index=close.index)
        
        # Generate signals
        buy_raw = (ema_fast > ema_slow) & (ema_fast.shift(1) <= ema_slow.shift(1))
        sell_raw = (ema_fast < ema_slow) & (ema_fast.shift(1) >= ema_slow.shift(1))
        
        # Clean signals with exrem
        entries, exits = exrem(buy_raw.fillna(False), sell_raw.fillna(False))
        
        # Skip if no signals
        if entries.sum() == 0 or exits.sum() == 0:
            continue
        
        # Run backtest
        try:
            pf = vbt.Portfolio.from_signals(
                close, entries, exits,
                init_cash=INIT_CASH,
                size=ALLOCATION,
                size_type="percent",
                fees=FEES,
                fixed_fees=FIXED_FEES,
                direction="longonly",
                min_size=1,
                size_granularity=1,
                freq="1D",
            )
            
            # Collect metrics
            results.append({
                "fast_ema": fast_ema,
                "slow_ema": slow_ema,
                "total_return": pf.total_return(),
                "sharpe_ratio": pf.sharpe_ratio(),
                "sortino_ratio": pf.sortino_ratio(),
                "max_drawdown": pf.max_drawdown(),
                "win_rate": pf.trades.win_rate(),
                "trade_count": pf.trades.count(),
                "profit_factor": pf.trades.profit_factor(),
                "avg_trade_duration": pf.trades.duration.mean(),
            })
        except Exception as e:
            # Skip combinations that fail
            continue

# Convert to DataFrame
results_df = pd.DataFrame(results)

if results_df.empty:
    print("\nNo valid results found. Check parameter ranges and data.")
    exit(1)

# --- Save Results ---
results_file = script_dir / "RELIANCE_ema_crossover_optimization_results.csv"
results_df.to_csv(results_file, index=False)
print(f"\nOptimization results saved to {results_file}")

# --- Top 10 by Total Return ---
print("\n" + "=" * 80)
print("TOP 10 PARAMETER COMBINATIONS BY TOTAL RETURN")
print("=" * 80)
top_return = results_df.nlargest(10, "total_return")
print(top_return.to_string(index=False))

# --- Top 10 by Sharpe Ratio ---
print("\n" + "=" * 80)
print("TOP 10 PARAMETER COMBINATIONS BY SHARPE RATIO")
print("=" * 80)
top_sharpe = results_df.nlargest(10, "sharpe_ratio")
print(top_sharpe.to_string(index=False))

# --- Best Parameters ---
best_return_row = results_df.loc[results_df["total_return"].idxmax()]
best_sharpe_row = results_df.loc[results_df["sharpe_ratio"].idxmax()]

print("\n" + "=" * 80)
print("BEST PARAMETERS")
print("=" * 80)
print(f"\nBy Total Return:")
print(f"  Fast EMA: {int(best_return_row['fast_ema'])}, Slow EMA: {int(best_return_row['slow_ema'])}")
print(f"  Total Return: {best_return_row['total_return'] * 100:.2f}%")
print(f"  Sharpe Ratio: {best_return_row['sharpe_ratio']:.2f}")
print(f"  Max Drawdown: {best_return_row['max_drawdown'] * 100:.2f}%")
print(f"  Win Rate: {best_return_row['win_rate'] * 100:.1f}%")
print(f"  Trades: {int(best_return_row['trade_count'])}")

print(f"\nBy Sharpe Ratio:")
print(f"  Fast EMA: {int(best_sharpe_row['fast_ema'])}, Slow EMA: {int(best_sharpe_row['slow_ema'])}")
print(f"  Total Return: {best_sharpe_row['total_return'] * 100:.2f}%")
print(f"  Sharpe Ratio: {best_sharpe_row['sharpe_ratio']:.2f}")
print(f"  Max Drawdown: {best_sharpe_row['max_drawdown'] * 100:.2f}%")
print(f"  Win Rate: {best_sharpe_row['win_rate'] * 100:.1f}%")
print(f"  Trades: {int(best_sharpe_row['trade_count'])}")

# --- Backtest Best Parameters vs Benchmark ---
print("\n" + "=" * 80)
print("BEST PARAMETERS VS BENCHMARK")
print("=" * 80)

# Use best by total return
best_fast = int(best_return_row["fast_ema"])
best_slow = int(best_return_row["slow_ema"])

ema_fast = pd.Series(tl.EMA(close.values, timeperiod=best_fast), index=close.index)
ema_slow = pd.Series(tl.EMA(close.values, timeperiod=best_slow), index=close.index)

buy_raw = (ema_fast > ema_slow) & (ema_fast.shift(1) <= ema_slow.shift(1))
sell_raw = (ema_fast < ema_slow) & (ema_fast.shift(1) >= ema_slow.shift(1))

entries, exits = exrem(buy_raw.fillna(False), sell_raw.fillna(False))

pf_best = vbt.Portfolio.from_signals(
    close, entries, exits,
    init_cash=INIT_CASH,
    size=ALLOCATION,
    size_type="percent",
    fees=FEES,
    fixed_fees=FIXED_FEES,
    direction="longonly",
    min_size=1,
    size_granularity=1,
    freq="1D",
)

benchmark_symbol, benchmark_config = get_default_benchmark(data_config)
print(f"\nFetching benchmark: {benchmark_symbol}")
df_bench = fetch_market_data(
    symbol=benchmark_symbol,
    interval=INTERVAL,
    start_date=start_date,
    end_date=end_date,
    config=benchmark_config,
)
bench_close = df_bench["close"].reindex(close.index).ffill().bfill()
pf_bench = vbt.Portfolio.from_holding(bench_close, init_cash=INIT_CASH, fees=FEES, freq="1D")

# Comparison table
comparison = pd.DataFrame({
    f"Strategy (EMA {best_fast}/{best_slow})": [
        f"{pf_best.total_return() * 100:.2f}%",
        f"{pf_best.sharpe_ratio():.2f}",
        f"{pf_best.sortino_ratio():.2f}",
        f"{pf_best.max_drawdown() * 100:.2f}%",
        f"{pf_best.trades.win_rate() * 100:.1f}%",
        f"{pf_best.trades.count()}",
        f"{pf_best.trades.profit_factor():.2f}",
    ],
    f"Benchmark (NIFTY 50)": [
        f"{pf_bench.total_return() * 100:.2f}%",
        f"{pf_bench.sharpe_ratio():.2f}",
        f"{pf_bench.sortino_ratio():.2f}",
        f"{pf_bench.max_drawdown() * 100:.2f}%",
        "-",
        "-",
        "-",
    ],
}, index=["Total Return", "Sharpe Ratio", "Sortino Ratio", "Max Drawdown",
          "Win Rate", "Total Trades", "Profit Factor"])
print(comparison.to_string())

# --- Explain Results ---
print("\n" + "=" * 80)
print("OPTIMIZATION RESULTS EXPLANATION")
print("=" * 80)
alpha = pf_best.total_return() - pf_bench.total_return()
print(f"\n* Best Strategy Return: {pf_best.total_return() * 100:.2f}% vs Benchmark {pf_bench.total_return() * 100:.2f}%")
print(f"  -> Alpha (excess return): {alpha * 100:.2f}%")
print(f"  -> {'Strategy outperformed benchmark' if alpha > 0 else 'Strategy underperformed benchmark'}")

print(f"\n* Optimal Parameters: Fast EMA = {best_fast}, Slow EMA = {best_slow}")
print(f"  -> Shorter EMAs (5-15) = more trades, higher risk")
print(f"  -> Longer EMAs (30-50) = fewer trades, smoother signals")
print(f"  -> Your optimal combo balances responsiveness vs noise")

print(f"\n* Sharpe Ratio: {pf_best.sharpe_ratio():.2f}")
print(f"  -> {'Excellent risk-adjusted returns' if pf_best.sharpe_ratio() > 2 else 'Good' if pf_best.sharpe_ratio() > 1 else 'Needs improvement'}")
print(f"  -> Higher Sharpe = better return per unit of risk")

print(f"\n* Max Drawdown: {pf_best.max_drawdown() * 100:.2f}%")
print(f"  -> Worst peak-to-trough loss during backtest period")
print(f"  -> Can you handle this level of loss psychologically?")

print(f"\n* Win Rate: {pf_best.trades.win_rate() * 100:.1f}%")
print(f"  -> EMA crossover typically has 35-45% win rate")
print(f"  -> {'Above average' if pf_best.trades.win_rate() > 0.45 else 'Normal' if pf_best.trades.win_rate() > 0.35 else 'Below average'}")

print(f"\n* Trade Count: {pf_best.trades.count()}")
print(f"  -> {'Sufficient for statistical confidence' if pf_best.trades.count() >= 30 else 'Too few trades - results may not be reliable'}")

print(f"\n* Profit Factor: {pf_best.trades.profit_factor():.2f}")
print(f"  -> Gross profit / gross loss ratio")
print(f"  -> {'Excellent' if pf_best.trades.profit_factor() > 2 else 'Good' if pf_best.trades.profit_factor() > 1.5 else 'Marginal'}")

print("\n* Next Steps:")
print("  1. Review the top 10 combinations - look for parameter stability")
print("  2. If top results cluster around similar values, parameters are robust")
print("  3. If top results are scattered, strategy may be curve-fitted")
print("  4. Consider walk-forward testing to validate out-of-sample performance")
print("  5. Test on other stocks to check if parameters generalize")

# --- Heatmaps ---
print("\n" + "=" * 80)
print("GENERATING HEATMAPS")
print("=" * 80)

# Pivot for heatmaps
heatmap_return = results_df.pivot(index="slow_ema", columns="fast_ema", values="total_return")
heatmap_sharpe = results_df.pivot(index="slow_ema", columns="fast_ema", values="sharpe_ratio")

# Total Return Heatmap
import plotly.graph_objects as go

fig_return = go.Figure(data=go.Heatmap(
    z=heatmap_return.values * 100,  # Convert to percentage
    x=heatmap_return.columns,
    y=heatmap_return.index,
    colorscale="RdYlGn",
    text=np.round(heatmap_return.values * 100, 2),
    texttemplate="%{text}%",
    textfont={"size": 10},
    colorbar=dict(title="Total Return (%)"),
))

fig_return.update_layout(
    title=f"EMA Crossover Optimization - Total Return Heatmap<br>RELIANCE (NSE {INTERVAL})",
    xaxis_title="Fast EMA Period",
    yaxis_title="Slow EMA Period",
    template="plotly_dark",
    width=1000,
    height=800,
)

fig_return.show()

# Sharpe Ratio Heatmap
fig_sharpe = go.Figure(data=go.Heatmap(
    z=heatmap_sharpe.values,
    x=heatmap_sharpe.columns,
    y=heatmap_sharpe.index,
    colorscale="Viridis",
    text=np.round(heatmap_sharpe.values, 2),
    texttemplate="%{text}",
    textfont={"size": 10},
    colorbar=dict(title="Sharpe Ratio"),
))

fig_sharpe.update_layout(
    title=f"EMA Crossover Optimization - Sharpe Ratio Heatmap<br>RELIANCE (NSE {INTERVAL})",
    xaxis_title="Fast EMA Period",
    yaxis_title="Slow EMA Period",
    template="plotly_dark",
    width=1000,
    height=800,
)

fig_sharpe.show()

print(f"\nOptimization complete! Check the heatmaps and CSV file for detailed results.")
