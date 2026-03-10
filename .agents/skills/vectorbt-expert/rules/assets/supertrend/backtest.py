"""
Supertrend Backtest - VectorBT + OpenAlgo
Strategy: Buy on uptrend crossover, sell on downtrend crossover.
           Intraday: entries 9:30-15:00, forced exit at 15:15.
Indicators: openalgo.ta.supertrend.
Fees: Indian intraday equity model (0.0225% + Rs 20/order).
Benchmark: NIFTY 50 Index via OpenAlgo (NSE_INDEX).
"""

import os
import sys
from datetime import datetime, timedelta, time
from pathlib import Path

import numpy as np
import pandas as pd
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

SYMBOL = "SBIN"
MARKET = "CN"              # IN, US, CN
PROVIDER = None            # None = market default (IN=openalgo, US=yfinance, CN=akshare/tushare)
EXCHANGE = "NSE"
INTERVAL = "5m"
ST_PERIOD = 10
ST_MULTIPLIER = 3.0
INIT_CASH = 1_000_000
FEES = 0.000225             # Indian intraday equity
FIXED_FEES = 20             # Rs 20 per order
ALLOCATION = 0.75
BENCHMARK_SYMBOL = None
BENCHMARK_EXCHANGE = None
DATA_SOURCE = "db"

# --- Fetch Data ---
end_date = datetime.now().date()
start_date = end_date - timedelta(days=90)  # ~3 months for intraday

print(f"Fetching {SYMBOL} ({EXCHANGE}) {INTERVAL} data from {start_date} to {end_date}")

data_config = MarketDataConfig(
    market=MARKET,
    provider=PROVIDER,
    exchange=EXCHANGE,
    benchmark_symbol=BENCHMARK_SYMBOL,
    benchmark_exchange=BENCHMARK_EXCHANGE,
    source=DATA_SOURCE,
)

df = fetch_market_data(
    symbol=SYMBOL,
    interval=INTERVAL,
    start_date=start_date,
    end_date=end_date,
    config=data_config,
)

close = df["close"]
high = df["high"]
low = df["low"]
print(f"Data loaded: {len(df)} bars from {df.index[0]} to {df.index[-1]}")

# --- Strategy: Supertrend ---
st_line, st_direction = ta.supertrend(high, low, close, period=ST_PERIOD, multiplier=ST_MULTIPLIER)

t = df.index.time

cross_up = (close > st_line) & (close.shift(1) <= st_line.shift(1))
cross_down = (close < st_line) & (close.shift(1) >= st_line.shift(1))

# Indian market session windows
entry_window = (t >= time(9, 30)) & (t <= time(15, 0))
at_1515 = (t == time(15, 15))

long_entries = (cross_up & entry_window).fillna(False)
long_exits = (cross_down | at_1515).fillna(False)

entries = ta.exrem(long_entries, long_exits)
exits = ta.exrem(long_exits, entries)

print(f"Signals - Entries: {entries.sum()}, Exits: {exits.sum()}")

# --- Backtest ---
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
    freq="5min",
)

# --- Benchmark: NIFTY 50 Index (daily for comparison) ---
benchmark_symbol, benchmark_config = get_default_benchmark(data_config)
print(f"\nFetching benchmark: {benchmark_symbol} ({benchmark_config.exchange})")
df_bench = fetch_market_data(
    symbol=benchmark_symbol,
    interval="D",
    start_date=start_date,
    end_date=end_date,
    config=benchmark_config,
)
bench_close = df_bench["close"]
pf_bench = vbt.Portfolio.from_holding(bench_close, init_cash=INIT_CASH, fees=FEES, freq="1D")

# --- Results ---
print("\n" + "=" * 60)
print(f"  Supertrend({ST_PERIOD}, {ST_MULTIPLIER}) Backtest - {SYMBOL} ({EXCHANGE} {INTERVAL})")
print("=" * 60)
print(pf.stats())

# --- Strategy vs Benchmark Metrics ---
print("\n--- Strategy vs Benchmark ---")
comparison = pd.DataFrame({
    "Strategy": [
        f"{pf.total_return() * 100:.2f}%",
        f"{pf.sharpe_ratio():.2f}",
        f"{pf.sortino_ratio():.2f}",
        f"{pf.max_drawdown() * 100:.2f}%",
        f"{pf.trades.win_rate() * 100:.1f}%",
        f"{pf.trades.count()}",
        f"{pf.trades.profit_factor():.2f}",
    ],
    f"Benchmark ({benchmark_symbol})": [
        f"{pf_bench.total_return() * 100:.2f}%",
        f"{pf_bench.sharpe_ratio():.2f}",
        f"{pf_bench.sortino_ratio():.2f}",
        f"{pf_bench.max_drawdown() * 100:.2f}%",
        "-", "-", "-",
    ],
}, index=["Total Return", "Sharpe Ratio", "Sortino Ratio", "Max Drawdown",
          "Win Rate", "Total Trades", "Profit Factor"])
print(comparison.to_string())

# --- Explain Backtest Report ---
print("\n--- Backtest Report Explanation ---")
print(f"* Total Return: {pf.total_return() * 100:.2f}% (intraday, squared off at 15:15)")
print(f"* Sharpe Ratio: {pf.sharpe_ratio():.2f} - risk-adjusted return")
print(f"* Max Drawdown: {pf.max_drawdown() * 100:.2f}% - worst intraday drawdown")
print(f"* Win Rate: {pf.trades.win_rate() * 100:.1f}% - Supertrend typically 35-45%")
print(f"* Profit Factor: {pf.trades.profit_factor():.2f} (>1.5 good)")
print(f"* Total Trades: {pf.trades.count()} - "
      f"{'sufficient' if pf.trades.count() >= 30 else 'too few - extend backtest period'}")

# --- Plot ---
fig = pf.plot(
    subplots=["value", "underwater", "cum_returns"],
    template="plotly_dark",
    title=f"Supertrend({ST_PERIOD},{ST_MULTIPLIER}) - {SYMBOL} ({EXCHANGE} {INTERVAL})",
)
fig.show()

# --- Export ---
trades_file = script_dir / f"{SYMBOL}_supertrend_trades.csv"
pf.positions.records_readable.to_csv(trades_file, index=False)
print(f"\nTrades exported to {trades_file}")
