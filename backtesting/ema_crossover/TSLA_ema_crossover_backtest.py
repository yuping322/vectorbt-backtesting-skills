"""
EMA Crossover Backtest - VectorBT + market_data
Strategy: Buy when Fast EMA crosses above Slow EMA, sell on cross below.
Symbol: TSLA (Tesla Inc.)
Indicators: TA-Lib EMA exclusively.
Fees: US commission-free model (regulatory fees only).
Benchmark: S&P 500 Index (^GSPC) via market_data.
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

SYMBOL = "TSLA"
MARKET = os.getenv("DEFAULT_MARKET", "CN")
PROVIDER = None           # None = market default (IN=openalgo, US=yfinance, CN=akshare/tushare)
EXCHANGE = None
INTERVAL = "1d"
FAST_EMA = 10
SLOW_EMA = 20
INIT_CASH = 100_000
FEES = 0.00001              # ~0.001% per side (SEC + FINRA regulatory only)
FIXED_FEES = 0              # Commission-free
ALLOCATION = 0.75
BENCHMARK_SYMBOL = None     # None = market default
BENCHMARK_EXCHANGE = None

# --- Fetch Data ---
end_date = datetime.now()
start_date = end_date - timedelta(days=365 * 3)

data_config = MarketDataConfig(
    market=MARKET,
    provider=PROVIDER,
    exchange=EXCHANGE,
    benchmark_symbol=BENCHMARK_SYMBOL,
    benchmark_exchange=BENCHMARK_EXCHANGE,
)

print(
    f"Fetching {SYMBOL} market={MARKET} exchange={EXCHANGE} interval={INTERVAL} "
    f"from {start_date.date()} to {end_date.date()}"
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

# --- Strategy: EMA Crossover (TA-Lib) ---
ema_fast = pd.Series(tl.EMA(close.values, timeperiod=FAST_EMA), index=close.index)
ema_slow = pd.Series(tl.EMA(close.values, timeperiod=SLOW_EMA), index=close.index)

buy_raw = (ema_fast > ema_slow) & (ema_fast.shift(1) <= ema_slow.shift(1))
sell_raw = (ema_fast < ema_slow) & (ema_fast.shift(1) >= ema_slow.shift(1))

# Simple exrem logic (remove consecutive duplicates)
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

# --- Benchmark: S&P 500 Index ---
benchmark_symbol, benchmark_config = get_default_benchmark(data_config)
print(
    f"\nFetching benchmark: {benchmark_symbol} "
    f"(market={benchmark_config.market}, exchange={benchmark_config.exchange}, provider={benchmark_config.provider})"
)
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
print(f"  EMA {FAST_EMA}/{SLOW_EMA} Crossover Backtest - {SYMBOL}")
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

# --- Explain Backtest Report ---
print("\n--- Backtest Report Explanation ---")
print(f"* Total Return: Strategy returned {pf.total_return() * 100:.2f}% vs "
      f"benchmark {pf_bench.total_return() * 100:.2f}%")
alpha = pf.total_return() - pf_bench.total_return()
print(f"  -> Alpha (excess return): {alpha * 100:.2f}%")
print(f"* Sharpe Ratio: {pf.sharpe_ratio():.2f} "
      f"({'Good' if pf.sharpe_ratio() > 1 else 'Below 1 - needs improvement'})")
print(f"  -> Measures risk-adjusted return. >1 acceptable, >2 excellent.")
print(f"* Sortino Ratio: {pf.sortino_ratio():.2f} "
      f"({'Good' if pf.sortino_ratio() > 1.5 else 'Moderate'})")
print(f"  -> Like Sharpe but only penalizes downside volatility.")
print(f"* Max Drawdown: {pf.max_drawdown() * 100:.2f}%")
print(f"  -> Worst peak-to-trough decline. Can you stomach this loss?")
print(f"* Win Rate: {pf.trades.win_rate() * 100:.1f}%")
print(f"  -> Percentage of winning trades. EMA crossover typically 35-45%.")
print(f"* Profit Factor: {pf.trades.profit_factor():.2f} "
      f"({'Good' if pf.trades.profit_factor() > 1.5 else 'Marginal' if pf.trades.profit_factor() > 1 else 'Unprofitable'})")
print(f"  -> Gross profit / gross loss. >1.5 is good, >2 is excellent.")
print(f"* Total Trades: {pf.trades.count()}")
print(f"  -> {'Sufficient for statistical significance' if pf.trades.count() >= 30 else 'Too few trades - results unreliable'}")

# --- QuantStats Tearsheet ---
try:
    import quantstats as qs
    returns = pf.returns()
    benchmark_returns = pf_bench.returns()
    
    tearsheet_file = script_dir / f"{SYMBOL}_ema_crossover_tearsheet.html"
    qs.reports.html(returns, benchmark=benchmark_returns, output=str(tearsheet_file), title=f"{SYMBOL} EMA Crossover Strategy")
    print(f"\nQuantStats tearsheet saved to {tearsheet_file}")
except ImportError:
    print("\nQuantStats not available - skipping tearsheet generation")
except Exception as e:
    print(f"\nQuantStats tearsheet generation failed: {e}")

# --- Plot ---
fig = pf.plot(
    subplots=["value", "underwater", "cum_returns"],
    template="plotly_dark",
    title=f"EMA {FAST_EMA}/{SLOW_EMA} Crossover - {SYMBOL} ({INTERVAL})",
)
fig.show()

# --- Export Trades ---
trades_file = script_dir / f"{SYMBOL}_ema_crossover_trades.csv"
pf.positions.records_readable.to_csv(trades_file, index=False)
print(f"\nTrades exported to {trades_file}")
