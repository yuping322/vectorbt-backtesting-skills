"""
Full Real Data Backtest Run - Kweichow Moutai (600519)
Strategy: EMA Crossover (10/20)
Market: CN (SSE)
Data Provier: AkShare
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

# --- Config ---
script_dir = Path(__file__).resolve().parent
load_dotenv(find_dotenv(), override=False)
project_root = Path(find_dotenv()).resolve().parent
rules_dir = project_root / ".agents" / "skills" / "vectorbt-expert" / "rules"
if str(rules_dir) not in sys.path:
    sys.path.insert(0, str(rules_dir))

from market_data import MarketDataConfig, fetch_market_data, get_default_benchmark

SYMBOL = "600519"
MARKET = "CN"
PROVIDER = "akshare"
EXCHANGE = "SSE"
INTERVAL = "D"
FAST_EMA = 10
SLOW_EMA = 20
INIT_CASH = 100_000
FEES = 0.001          # Standard A-share commission + taxes
FIXED_FEES = 0
ALLOCATION = 0.9      # 90% allocation
YEARS = 10            # Full full "all data" run, use 10 years as a reasonable "full" window

# --- Fetch Data ---
end_date = datetime.now()
start_date = end_date - timedelta(days=365 * YEARS)

data_config = MarketDataConfig(
    market=MARKET,
    provider=PROVIDER,
    exchange=EXCHANGE,
)

print(
    f"Fetching {SYMBOL} ({MARKET}) from {start_date.date()} to {end_date.date()}"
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

# --- Strategy: EMA Crossover ---
ema_fast = pd.Series(tl.EMA(close.values, timeperiod=FAST_EMA), index=close.index)
ema_slow = pd.Series(tl.EMA(close.values, timeperiod=SLOW_EMA), index=close.index)

buy_raw = (ema_fast > ema_slow) & (ema_fast.shift(1) <= ema_slow.shift(1))
sell_raw = (ema_fast < ema_slow) & (ema_fast.shift(1) >= ema_slow.shift(1))

# Use ta.exrem equivalent implementation
def exrem(buy, sell):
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

entries, exits = exrem(buy_raw.fillna(False), sell_raw.fillna(False))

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
    freq="1D",
)

# --- Benchmark: CSI 300 ---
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

# --- Results ---
print("\n" + "=" * 60)
print(f"  EMA {FAST_EMA}/{SLOW_EMA} Full Run - {SYMBOL} (Moutai)")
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
        "-",
        "-",
        "-",
    ],
}, index=["Total Return", "Sharpe Ratio", "Sortino Ratio", "Max Drawdown",
          "Win Rate", "Total Trades", "Profit Factor"])
print(comparison.to_string())

# --- Export ---
results_dir = script_dir / "results"
results_dir.mkdir(exist_ok=True)
csv_file = results_dir / f"{SYMBOL}_full_run_trades.csv"
pf.positions.records_readable.to_csv(csv_file, index=False)
print(f"\nTrades exported to {csv_file}")

# Try plotting if in interactive environment, otherwise save or notify
# pf.plot(subplots=["value", "underwater", "cum_returns"], template="plotly_dark").show()
