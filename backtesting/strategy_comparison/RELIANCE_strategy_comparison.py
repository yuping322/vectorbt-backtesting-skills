"""
Strategy Comparison Script
Compares EMA Crossover, RSI, and Donchian strategies on RELIANCE
Uses unified market_data fetcher, TA-Lib for indicators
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
from openalgo import ta

# --- Config ---
script_dir = Path(__file__).resolve().parent
load_dotenv(find_dotenv(), override=False)
project_root = Path(find_dotenv()).resolve().parent
rules_dir = project_root / ".agents" / "skills" / "vectorbt-expert" / "rules"
if str(rules_dir) not in sys.path:
    sys.path.insert(0, str(rules_dir))

from market_data import MarketDataConfig, fetch_market_data, get_default_benchmark

SYMBOL = "RELIANCE"
MARKET = os.getenv("DEFAULT_MARKET", "CN")
PROVIDER = None            # None = market default (IN=openalgo, US=yfinance, CN=akshare/tushare)
EXCHANGE = "NSE"
INTERVAL = "1d"
INIT_CASH = 1_000_000
FEES = 0.00111
FIXED_FEES = 20
ALLOCATION = 0.75
BENCHMARK_SYMBOL = None
BENCHMARK_EXCHANGE = None

# Strategy parameters
EMA_FAST = 10
EMA_SLOW = 20
RSI_PERIOD = 14
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70
DONCHIAN_PERIOD = 20

STRATEGIES = ["ema-crossover", "rsi", "donchian"]

# --- Fetch Data ---
end_date = datetime.now()
start_date = end_date - timedelta(days=365 * 3)

print(f"Fetching {SYMBOL} data from {start_date.date()} to {end_date.date()}...")

data_config = MarketDataConfig(
    market=MARKET,
    provider=PROVIDER,
    exchange=EXCHANGE,
    benchmark_symbol=BENCHMARK_SYMBOL,
    benchmark_exchange=BENCHMARK_EXCHANGE,
)

df = fetch_market_data(
    symbol=SYMBOL,
    interval=INTERVAL,
    start_date=start_date,
    end_date=end_date,
    config=data_config,
)

print(f"Loaded {len(df)} candles for {SYMBOL} from {df.index[0].date()} to {df.index[-1].date()}")

close = df["close"]
high = df["high"]
low = df["low"]

# --- Fetch Benchmark ---
benchmark_symbol, benchmark_config = get_default_benchmark(data_config)
print(f"Fetching {benchmark_symbol} benchmark...")
df_bench = fetch_market_data(
    symbol=benchmark_symbol,
    interval=INTERVAL,
    start_date=start_date,
    end_date=end_date,
    config=benchmark_config,
)
bench_close = df_bench["close"].reindex(close.index).ffill().bfill()
pf_bench = vbt.Portfolio.from_holding(bench_close, init_cash=INIT_CASH, fees=FEES, freq="1D")

# Store results
results = {}
equity_curves = {}

# --- Strategy 1: EMA Crossover (TA-Lib) ---
print("\n--- EMA Crossover Strategy ---")
ema_fast = pd.Series(tl.EMA(close.values, timeperiod=EMA_FAST), index=close.index)
ema_slow = pd.Series(tl.EMA(close.values, timeperiod=EMA_SLOW), index=close.index)

buy_raw = (ema_fast > ema_slow) & (ema_fast.shift(1) <= ema_slow.shift(1))
sell_raw = (ema_fast < ema_slow) & (ema_fast.shift(1) >= ema_slow.shift(1))

entries = ta.exrem(buy_raw.fillna(False), sell_raw.fillna(False))
exits = ta.exrem(sell_raw.fillna(False), buy_raw.fillna(False))

pf_ema = vbt.Portfolio.from_signals(
    close, entries, exits,
    init_cash=INIT_CASH, size=ALLOCATION, size_type="percent",
    fees=FEES, fixed_fees=FIXED_FEES, direction="longonly",
    min_size=1, size_granularity=1, freq="1D",
)

results["EMA Crossover"] = {
    "Total Return": f"{pf_ema.total_return() * 100:.2f}%",
    "Sharpe": f"{pf_ema.sharpe_ratio():.2f}",
    "Sortino": f"{pf_ema.sortino_ratio():.2f}",
    "Max DD": f"{pf_ema.max_drawdown() * 100:.2f}%",
    "Win Rate": f"{pf_ema.trades.win_rate() * 100:.1f}%",
    "Trades": pf_ema.trades.count(),
    "Profit Factor": f"{pf_ema.trades.profit_factor():.2f}",
}
equity_curves["EMA Crossover"] = pf_ema.value()

print(f"Trades: {pf_ema.trades.count()}, Return: {pf_ema.total_return() * 100:.2f}%")

# --- Strategy 2: RSI (TA-Lib) ---
print("\n--- RSI Strategy ---")
rsi = pd.Series(tl.RSI(close.values, timeperiod=RSI_PERIOD), index=close.index)

buy_raw = (rsi < RSI_OVERSOLD) & (rsi.shift(1) >= RSI_OVERSOLD)
sell_raw = (rsi > RSI_OVERBOUGHT) & (rsi.shift(1) <= RSI_OVERBOUGHT)

entries = ta.exrem(buy_raw.fillna(False), sell_raw.fillna(False))
exits = ta.exrem(sell_raw.fillna(False), buy_raw.fillna(False))

pf_rsi = vbt.Portfolio.from_signals(
    close, entries, exits,
    init_cash=INIT_CASH, size=ALLOCATION, size_type="percent",
    fees=FEES, fixed_fees=FIXED_FEES, direction="longonly",
    min_size=1, size_granularity=1, freq="1D",
)

results["RSI"] = {
    "Total Return": f"{pf_rsi.total_return() * 100:.2f}%",
    "Sharpe": f"{pf_rsi.sharpe_ratio():.2f}",
    "Sortino": f"{pf_rsi.sortino_ratio():.2f}",
    "Max DD": f"{pf_rsi.max_drawdown() * 100:.2f}%",
    "Win Rate": f"{pf_rsi.trades.win_rate() * 100:.1f}%",
    "Trades": pf_rsi.trades.count(),
    "Profit Factor": f"{pf_rsi.trades.profit_factor():.2f}",
}
equity_curves["RSI"] = pf_rsi.value()

print(f"Trades: {pf_rsi.trades.count()}, Return: {pf_rsi.total_return() * 100:.2f}%")

# --- Strategy 3: Donchian (manual implementation) ---
print("\n--- Donchian Strategy ---")

# Calculate Donchian channels using rolling max/min
donchian_upper = high.rolling(window=DONCHIAN_PERIOD).max()
donchian_lower = low.rolling(window=DONCHIAN_PERIOD).min()

# Shift by 1 to avoid lookahead bias
donchian_upper_shifted = donchian_upper.shift(1)
donchian_lower_shifted = donchian_lower.shift(1)

# Crossover/crossunder logic
buy_raw = (close > donchian_upper_shifted) & (close.shift(1) <= donchian_upper_shifted.shift(1))
sell_raw = (close < donchian_lower_shifted) & (close.shift(1) >= donchian_lower_shifted.shift(1))

entries = ta.exrem(buy_raw.fillna(False), sell_raw.fillna(False))
exits = ta.exrem(sell_raw.fillna(False), buy_raw.fillna(False))

pf_donchian = vbt.Portfolio.from_signals(
    close, entries, exits,
    init_cash=INIT_CASH, size=ALLOCATION, size_type="percent",
    fees=FEES, fixed_fees=FIXED_FEES, direction="longonly",
    min_size=1, size_granularity=1, freq="1D",
)

results["Donchian"] = {
    "Total Return": f"{pf_donchian.total_return() * 100:.2f}%",
    "Sharpe": f"{pf_donchian.sharpe_ratio():.2f}",
    "Sortino": f"{pf_donchian.sortino_ratio():.2f}",
    "Max DD": f"{pf_donchian.max_drawdown() * 100:.2f}%",
    "Win Rate": f"{pf_donchian.trades.win_rate() * 100:.1f}%",
    "Trades": pf_donchian.trades.count(),
    "Profit Factor": f"{pf_donchian.trades.profit_factor():.2f}",
}
equity_curves["Donchian"] = pf_donchian.value()

print(f"Trades: {pf_donchian.trades.count()}, Return: {pf_donchian.total_return() * 100:.2f}%")

# --- Benchmark Results ---
results[f"Benchmark ({benchmark_symbol})"] = {
    "Total Return": f"{pf_bench.total_return() * 100:.2f}%",
    "Sharpe": f"{pf_bench.sharpe_ratio():.2f}",
    "Sortino": f"{pf_bench.sortino_ratio():.2f}",
    "Max DD": f"{pf_bench.max_drawdown() * 100:.2f}%",
    "Win Rate": "-",
    "Trades": "-",
    "Profit Factor": "-",
}
equity_curves["NIFTY Benchmark"] = pf_bench.value()

# --- Comparison Table ---
print("\n" + "=" * 80)
print("STRATEGY VS BENCHMARK COMPARISON")
print("=" * 80)

comparison_df = pd.DataFrame(results).T
comparison_df = comparison_df[["Total Return", "Sharpe", "Sortino", "Max DD", "Win Rate", "Trades", "Profit Factor"]]
print(comparison_df.to_string())

# Save to CSV
csv_path = script_dir / f"{SYMBOL}_strategy_comparison.csv"
comparison_df.to_csv(csv_path)
print(f"\nComparison saved to: {csv_path}")

# --- Analysis ---
print("\n" + "=" * 80)
print("ANALYSIS")
print("=" * 80)

# Collect returns for ranking
returns = {
    "EMA Crossover": (pf_ema.total_return(), pf_ema.sharpe_ratio(), pf_ema.max_drawdown(), pf_ema.trades.count()),
    "RSI": (pf_rsi.total_return(), pf_rsi.sharpe_ratio(), pf_rsi.max_drawdown(), pf_rsi.trades.count()),
    "Donchian": (pf_donchian.total_return(), pf_donchian.sharpe_ratio(), pf_donchian.max_drawdown(), pf_donchian.trades.count()),
    "NIFTY Benchmark": (pf_bench.total_return(), pf_bench.sharpe_ratio(), pf_bench.max_drawdown(), 0),
}

sorted_returns = sorted(returns.items(), key=lambda x: x[1][0], reverse=True)

print("\nRanking by Total Return:")
for i, (strategy, (ret, sharpe, dd, trades)) in enumerate(sorted_returns, 1):
    print(f"  {i}. {strategy}: {ret * 100:.2f}% (Sharpe: {sharpe:.2f}, Max DD: {dd * 100:.2f}%)")

best_name, (best_return, best_sharpe, best_dd, best_trades) = sorted_returns[0]
bench_ret = pf_bench.total_return()

# Plain language explanation
print("\n--- Plain Language Summary ---")

strategies_perf = [
    ("EMA Crossover", pf_ema.total_return(), pf_ema.sharpe_ratio(), pf_ema.max_drawdown(), pf_ema.trades.count()),
    ("RSI", pf_rsi.total_return(), pf_rsi.sharpe_ratio(), pf_rsi.max_drawdown(), pf_rsi.trades.count()),
    ("Donchian", pf_donchian.total_return(), pf_donchian.sharpe_ratio(), pf_donchian.max_drawdown(), pf_donchian.trades.count()),
]
strategies_perf.sort(key=lambda x: x[1], reverse=True)

for name, ret, sharpe, dd, trades in strategies_perf:
    vs_bench = ret - bench_ret
    vs_str = f"+{vs_bench * 100:.2f}%" if vs_bench > 0 else f"{vs_bench * 100:.2f}%"
    print(f"{name}: {ret * 100:.2f}% return (vs NIFTY {vs_str}), Sharpe {sharpe:.2f}, Max DD {dd * 100:.2f}%, {trades} trades")

# Determine overall winner
print(f"\n=== Overall Winner: {best_name} ===")
print(f"  - Total Return: {best_return * 100:.2f}%")
print(f"  - Risk-adjusted return (Sharpe): {best_sharpe:.2f}")
print(f"  - Maximum drawdown: {best_dd * 100:.2f}%")
if best_trades > 0:
    print(f"  - Completed trades: {best_trades}")

if best_return > bench_ret:
    print(f"\n{best_name} OUTPERFORMED NIFTY benchmark by {(best_return - bench_ret) * 100:.2f}%")
else:
    print(f"\nNo strategy outperformed NIFTY benchmark ({bench_ret * 100:.2f}%)")

# Risk warnings
if best_trades < 10:
    print(f"\nWARNING: {best_name} has only {best_trades} trades. Results may not be statistically significant.")

# --- Plot Equity Curves ---
print("\nGenerating equity curve plot...")
import plotly.graph_objects as go

fig = go.Figure()

# Normalize equity curves to percentage returns for comparison
for name, equity in equity_curves.items():
    normalized = (equity / equity.iloc[0] - 1) * 100
    fig.add_trace(go.Scatter(
        x=normalized.index,
        y=normalized.values,
        mode='lines',
        name=name,
        line=dict(width=2),
    ))

fig.update_layout(
    title=f"{SYMBOL} Strategy Comparison - Equity Curves",
    xaxis_title="Date",
    yaxis_title="Return (%)",
    template="plotly_dark",
    legend=dict(
        yanchor="top",
        y=0.99,
        xanchor="left",
        x=0.01,
    ),
    hovermode="x unified",
)

fig.show()

print("\n=== Strategy Comparison Complete ===")
