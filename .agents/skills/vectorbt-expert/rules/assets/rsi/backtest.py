"""
RSI Backtest - VectorBT + OpenAlgo
Strategy: Buy when RSI crosses below oversold, sell when RSI crosses above overbought.
Indicators: TA-Lib RSI exclusively.
Fees: Indian delivery equity model (0.111% + Rs 20/order).
Benchmark: NIFTY 50 Index via OpenAlgo (NSE_INDEX).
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

SYMBOL = "SBIN"
MARKET = "CN"              # IN, US, CN
PROVIDER = None            # None = market default (IN=openalgo, US=yfinance, CN=akshare/tushare)
EXCHANGE = "NSE"
INTERVAL = "D"
RSI_PERIOD = 14
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70
INIT_CASH = 1_000_000
FEES = 0.00111              # Indian delivery equity
FIXED_FEES = 20             # Rs 20 per order
ALLOCATION = 0.75
BENCHMARK_SYMBOL = None
BENCHMARK_EXCHANGE = None
DATA_SOURCE = "db"

# --- Fetch Data ---
end_date = datetime.now().date()
start_date = end_date - timedelta(days=365 * 3)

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
print(f"Data loaded: {len(df)} bars from {df.index[0].date()} to {df.index[-1].date()}")

# --- Strategy: RSI (TA-Lib) ---
rsi = pd.Series(tl.RSI(close.values, timeperiod=RSI_PERIOD), index=close.index)

buy_raw = (rsi < RSI_OVERSOLD) & (rsi.shift(1) >= RSI_OVERSOLD)
sell_raw = (rsi > RSI_OVERBOUGHT) & (rsi.shift(1) <= RSI_OVERBOUGHT)

entries = ta.exrem(buy_raw.fillna(False), sell_raw.fillna(False))
exits = ta.exrem(sell_raw.fillna(False), buy_raw.fillna(False))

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

# --- Benchmark: NIFTY 50 Index ---
benchmark_symbol, benchmark_config = get_default_benchmark(data_config)
print(f"\nFetching benchmark: {benchmark_symbol} ({benchmark_config.exchange})")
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
print(f"  RSI({RSI_PERIOD}) Backtest - {SYMBOL} ({EXCHANGE})")
print(f"  Oversold: {RSI_OVERSOLD} | Overbought: {RSI_OVERBOUGHT}")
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
print(f"* Total Return: Strategy returned {pf.total_return() * 100:.2f}% vs "
      f"benchmark {pf_bench.total_return() * 100:.2f}%")
alpha = pf.total_return() - pf_bench.total_return()
print(f"  -> Alpha (excess return): {alpha * 100:.2f}%")
print(f"* Sharpe Ratio: {pf.sharpe_ratio():.2f} "
      f"({'Good' if pf.sharpe_ratio() > 1 else 'Below 1 - needs improvement'})")
print(f"  -> Measures risk-adjusted return. >1 acceptable, >2 excellent.")
print(f"* Max Drawdown: {pf.max_drawdown() * 100:.2f}%")
print(f"  -> Worst peak-to-trough decline. RSI strategies tend to have lower drawdowns.")
print(f"* Win Rate: {pf.trades.win_rate() * 100:.1f}%")
print(f"  -> RSI strategies typically have higher win rates (50-65%) but smaller gains.")
print(f"* Profit Factor: {pf.trades.profit_factor():.2f} "
      f"({'Good' if pf.trades.profit_factor() > 1.5 else 'Marginal' if pf.trades.profit_factor() > 1 else 'Unprofitable'})")
print(f"* Total Trades: {pf.trades.count()}")
print(f"  -> {'Sufficient' if pf.trades.count() >= 30 else 'Too few trades - results unreliable'}")

# --- Plot ---
fig = pf.plot(
    subplots=["value", "underwater", "cum_returns"],
    template="plotly_dark",
    title=f"RSI({RSI_PERIOD}) Strategy - {SYMBOL} ({EXCHANGE} {INTERVAL})",
)
fig.show()

# --- Export ---
trades_file = script_dir / f"{SYMBOL}_rsi_trades.csv"
pf.positions.records_readable.to_csv(trades_file, index=False)
print(f"\nTrades exported to {trades_file}")
