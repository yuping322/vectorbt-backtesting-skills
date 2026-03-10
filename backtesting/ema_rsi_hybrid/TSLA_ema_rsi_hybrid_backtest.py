"""
EMA + RSI Hybrid Strategy Backtest - VectorBT + market_data
Symbol: TSLA (Tesla Inc.)
Strategy: Buy when price is above EMA AND RSI crosses below oversold
          Sell when price is below EMA OR RSI crosses above overbought
Indicators: TA-Lib EMA and RSI
Fees: US commission-free model (regulatory fees only)
Benchmark: S&P 500 Index (^GSPC)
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
INIT_CASH = 100_000
FEES = 0.00001              # ~0.001% per side (SEC + FINRA regulatory only)
FIXED_FEES = 0              # Commission-free
ALLOCATION = 0.75

# Strategy Parameters
EMA_PERIOD = 20             # Trend filter
RSI_PERIOD = 14
RSI_OVERSOLD = 50           # Buy when RSI drops below 50 (neutral level)
RSI_OVERBOUGHT = 70         # Sell when RSI goes above 70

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

# --- Strategy: EMA + RSI Hybrid ---
print(f"\n--- Calculating Indicators ---")
print(f"  EMA Period: {EMA_PERIOD}")
print(f"  RSI Period: {RSI_PERIOD}")
print(f"  RSI Oversold: {RSI_OVERSOLD}")
print(f"  RSI Overbought: {RSI_OVERBOUGHT}")

# Calculate EMA using TA-Lib
ema = pd.Series(tl.EMA(close.values, timeperiod=EMA_PERIOD), index=close.index)

# Calculate RSI using TA-Lib
rsi = pd.Series(tl.RSI(close.values, timeperiod=RSI_PERIOD), index=close.index)

# --- Hybrid Strategy Logic ---
# Simplified: BUY when price > EMA AND RSI < oversold, SELL when price < EMA OR RSI > overbought
trend_up = close > ema
rsi_low = rsi < RSI_OVERSOLD

# Buy when both conditions are true and we weren't in this state yesterday
buy_condition = trend_up & rsi_low
buy_raw = buy_condition & ~buy_condition.shift(1).fillna(False)

# Sell when either condition is true
trend_down = close < ema
rsi_high = rsi > RSI_OVERBOUGHT
sell_condition = trend_down | rsi_high
sell_raw = sell_condition & ~sell_condition.shift(1).fillna(False)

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

print(f"\nSignals Generated:")
print(f"  Buy Signals (Entries): {entries.sum()}")
print(f"  Sell Signals (Exits): {exits.sum()}")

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

# --- Buy & Hold TSLA for comparison ---
pf_buy_hold = vbt.Portfolio.from_holding(close, init_cash=INIT_CASH, fees=FEES, freq="1D")

# --- Results ---
print("\n" + "=" * 80)
print(f"  EMA({EMA_PERIOD}) + RSI({RSI_PERIOD}) Hybrid Strategy - {SYMBOL}")
print("=" * 80)
print(pf.stats())

# --- Strategy vs Benchmark vs Buy & Hold ---
print("\n" + "=" * 80)
print("STRATEGY COMPARISON")
print("=" * 80)

comparison = pd.DataFrame({
    "EMA+RSI Hybrid": [
        f"{pf.total_return() * 100:.2f}%",
        f"{pf.sharpe_ratio():.2f}",
        f"{pf.sortino_ratio():.2f}",
        f"{pf.max_drawdown() * 100:.2f}%",
        f"{pf.trades.win_rate() * 100:.1f}%",
        f"{pf.trades.count()}",
        f"{pf.trades.profit_factor():.2f}",
        f"{pf.trades.duration.mean():.1f} days",
    ],
    f"Buy & Hold {SYMBOL}": [
        f"{pf_buy_hold.total_return() * 100:.2f}%",
        f"{pf_buy_hold.sharpe_ratio():.2f}",
        f"{pf_buy_hold.sortino_ratio():.2f}",
        f"{pf_buy_hold.max_drawdown() * 100:.2f}%",
        "-",
        "-",
        "-",
        "-",
    ],
    f"Benchmark ({benchmark_symbol})": [
        f"{pf_bench.total_return() * 100:.2f}%",
        f"{pf_bench.sharpe_ratio():.2f}",
        f"{pf_bench.sortino_ratio():.2f}",
        f"{pf_bench.max_drawdown() * 100:.2f}%",
        "-",
        "-",
        "-",
        "-",
    ],
}, index=["Total Return", "Sharpe Ratio", "Sortino Ratio", "Max Drawdown",
          "Win Rate", "Total Trades", "Profit Factor", "Avg Trade Duration"])

print(comparison.to_string())

# --- Explain Strategy Logic ---
print("\n" + "=" * 80)
print("STRATEGY EXPLANATION")
print("=" * 80)

print(f"\nHybrid Strategy Logic:")
print(f"  BUY Signal:")
print(f"    - Price must be ABOVE EMA({EMA_PERIOD}) (confirms uptrend)")
print(f"    - AND RSI crosses BELOW {RSI_OVERSOLD} (oversold dip)")
print(f"    -> This buys dips in an uptrend")
print(f"\n  SELL Signal:")
print(f"    - Price falls BELOW EMA({EMA_PERIOD}) (trend reversal)")
print(f"    - OR RSI crosses ABOVE {RSI_OVERBOUGHT} (overbought)")
print(f"    -> This exits on trend change or profit-taking")

print(f"\nWhy This Combination Works:")
print(f"  1. EMA filter prevents buying in downtrends")
print(f"  2. RSI oversold signals catch pullbacks in uptrends")
print(f"  3. Dual exit conditions: trend reversal OR overbought")
print(f"  4. Reduces whipsaws compared to pure RSI or EMA strategies")

# --- Detailed Analysis ---
print("\n" + "=" * 80)
print("PERFORMANCE ANALYSIS")
print("=" * 80)

alpha_vs_buy_hold = pf.total_return() - pf_buy_hold.total_return()
alpha_vs_bench = pf.total_return() - pf_bench.total_return()

print(f"\n* Total Return: {pf.total_return() * 100:.2f}%")
print(f"  vs Buy & Hold TSLA: {pf_buy_hold.total_return() * 100:.2f}%")
print(f"  vs S&P 500: {pf_bench.total_return() * 100:.2f}%")
print(f"  -> Alpha vs Buy & Hold: {alpha_vs_buy_hold * 100:.2f}%")
print(f"  -> Alpha vs S&P 500: {alpha_vs_bench * 100:.2f}%")

if alpha_vs_buy_hold > 0:
    print(f"  -> Strategy OUTPERFORMED buy & hold by {alpha_vs_buy_hold * 100:.2f}%")
else:
    print(f"  -> Strategy UNDERPERFORMED buy & hold by {abs(alpha_vs_buy_hold) * 100:.2f}%")

print(f"\n* Sharpe Ratio: {pf.sharpe_ratio():.2f}")
print(f"  -> {'Excellent (>2)' if pf.sharpe_ratio() > 2 else 'Good (>1)' if pf.sharpe_ratio() > 1 else 'Needs improvement (<1)'}")
print(f"  -> Measures risk-adjusted return")

print(f"\n* Sortino Ratio: {pf.sortino_ratio():.2f}")
print(f"  -> Like Sharpe but only penalizes downside volatility")
print(f"  -> {'Excellent' if pf.sortino_ratio() > 2 else 'Good' if pf.sortino_ratio() > 1.5 else 'Moderate'}")

print(f"\n* Max Drawdown: {pf.max_drawdown() * 100:.2f}%")
print(f"  vs Buy & Hold: {pf_buy_hold.max_drawdown() * 100:.2f}%")
if pf.max_drawdown() < pf_buy_hold.max_drawdown():
    print(f"  -> Strategy has LOWER drawdown (better risk management)")
else:
    print(f"  -> Strategy has HIGHER drawdown than buy & hold")

print(f"\n* Win Rate: {pf.trades.win_rate() * 100:.1f}%")
print(f"  -> {'Excellent (>60%)' if pf.trades.win_rate() > 0.6 else 'Good (>50%)' if pf.trades.win_rate() > 0.5 else 'Average (40-50%)' if pf.trades.win_rate() > 0.4 else 'Low (<40%)'}")
print(f"  -> Hybrid strategies typically have 45-60% win rate")

print(f"\n* Profit Factor: {pf.trades.profit_factor():.2f}")
print(f"  -> Gross profit / gross loss ratio")
print(f"  -> {'Excellent (>2)' if pf.trades.profit_factor() > 2 else 'Good (>1.5)' if pf.trades.profit_factor() > 1.5 else 'Marginal (>1)' if pf.trades.profit_factor() > 1 else 'Unprofitable (<1)'}")

print(f"\n* Total Trades: {pf.trades.count()}")
print(f"  -> {pf.trades.count() / 3:.1f} trades per year")
print(f"  -> {'Sufficient for statistical confidence' if pf.trades.count() >= 30 else 'Moderate sample size' if pf.trades.count() >= 15 else 'Too few trades - results may not be reliable'}")

print(f"\n* Average Trade Duration: {pf.trades.duration.mean():.1f} days")
print(f"  -> {'Swing trading (weeks)' if pf.trades.duration.mean() > 14 else 'Short-term (days)' if pf.trades.duration.mean() > 3 else 'Very short-term'}")

# --- Trade Analysis ---
if pf.trades.count() > 0:
    print(f"\n* Trade Statistics:")
    print(f"  Winning Trades: {(pf.trades.records_readable['PnL'] > 0).sum()}")
    print(f"  Losing Trades: {(pf.trades.records_readable['PnL'] < 0).sum()}")
    print(f"  Average Win: ${pf.trades.records_readable[pf.trades.records_readable['PnL'] > 0]['PnL'].mean():.2f}")
    print(f"  Average Loss: ${pf.trades.records_readable[pf.trades.records_readable['PnL'] < 0]['PnL'].mean():.2f}")
    print(f"  Largest Win: ${pf.trades.records_readable['PnL'].max():.2f}")
    print(f"  Largest Loss: ${pf.trades.records_readable['PnL'].min():.2f}")

# --- Recommendations ---
print("\n" + "=" * 80)
print("RECOMMENDATIONS")
print("=" * 80)

if alpha_vs_buy_hold > 0 and pf.max_drawdown() < pf_buy_hold.max_drawdown():
    print("\n  This hybrid strategy shows promise:")
    print(f"    - Outperformed buy & hold by {alpha_vs_buy_hold * 100:.2f}%")
    print(f"    - Lower maximum drawdown ({pf.max_drawdown() * 100:.2f}% vs {pf_buy_hold.max_drawdown() * 100:.2f}%)")
    print(f"    - Consider using this strategy for TSLA")
elif alpha_vs_buy_hold > 0:
    print("\n  Strategy outperformed buy & hold but with higher risk:")
    print(f"    - Higher return: +{alpha_vs_buy_hold * 100:.2f}%")
    print(f"    - But higher drawdown: {pf.max_drawdown() * 100:.2f}% vs {pf_buy_hold.max_drawdown() * 100:.2f}%")
    print(f"    - Evaluate if the extra return justifies the risk")
else:
    print("\n  Strategy underperformed buy & hold:")
    print(f"    - Consider optimizing parameters (EMA period, RSI thresholds)")
    print(f"    - Or stick with buy & hold for TSLA")

print(f"\n  Next Steps:")
print(f"    1. Optimize parameters (EMA: 20-100, RSI oversold: 20-40, overbought: 60-80)")
print(f"    2. Test on different time periods (walk-forward validation)")
print(f"    3. Consider adding stop-loss or trailing stop")
print(f"    4. Test on other volatile tech stocks (NVDA, AMD, etc.)")

# --- QuantStats Tearsheet ---
try:
    import quantstats as qs
    returns = pf.returns()
    benchmark_returns = pf_bench.returns()
    
    tearsheet_file = script_dir / f"{SYMBOL}_ema_rsi_hybrid_tearsheet.html"
    qs.reports.html(returns, benchmark=benchmark_returns, output=str(tearsheet_file), 
                    title=f"{SYMBOL} EMA+RSI Hybrid Strategy")
    print(f"\nQuantStats tearsheet saved to {tearsheet_file}")
except ImportError:
    print("\nQuantStats not available - skipping tearsheet generation")
except Exception as e:
    print(f"\nQuantStats tearsheet generation failed: {e}")

# --- Plot ---
import plotly.graph_objects as go
from plotly.subplots import make_subplots

fig = make_subplots(
    rows=4, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=(
        f'{SYMBOL} Price with EMA({EMA_PERIOD}) and Signals',
        f'RSI({RSI_PERIOD}) with Oversold/Overbought Levels',
        'Portfolio Value',
        'Drawdown'
    ),
    row_heights=[0.4, 0.2, 0.2, 0.2]
)

# Subplot 1: Price, EMA, and signals
fig.add_trace(go.Scatter(x=close.index, y=close, name='Price', line=dict(color='white', width=1)), row=1, col=1)
fig.add_trace(go.Scatter(x=ema.index, y=ema, name=f'EMA({EMA_PERIOD})', line=dict(color='orange', width=1)), row=1, col=1)

# Buy signals
buy_points = close[entries]
fig.add_trace(go.Scatter(
    x=buy_points.index, y=buy_points, mode='markers',
    name='Buy Signal', marker=dict(color='lime', size=10, symbol='triangle-up')
), row=1, col=1)

# Sell signals
sell_points = close[exits]
fig.add_trace(go.Scatter(
    x=sell_points.index, y=sell_points, mode='markers',
    name='Sell Signal', marker=dict(color='red', size=10, symbol='triangle-down')
), row=1, col=1)

# Subplot 2: RSI
fig.add_trace(go.Scatter(x=rsi.index, y=rsi, name='RSI', line=dict(color='cyan', width=1)), row=2, col=1)
fig.add_hline(y=RSI_OVERBOUGHT, line_dash="dash", line_color="red", row=2, col=1)
fig.add_hline(y=RSI_OVERSOLD, line_dash="dash", line_color="lime", row=2, col=1)
fig.add_hline(y=50, line_dash="dot", line_color="gray", row=2, col=1)

# Subplot 3: Portfolio value
fig.add_trace(go.Scatter(x=pf.value().index, y=pf.value(), name='Strategy', line=dict(color='lime', width=2)), row=3, col=1)
fig.add_trace(go.Scatter(x=pf_buy_hold.value().index, y=pf_buy_hold.value(), name='Buy & Hold', 
                         line=dict(color='orange', width=1, dash='dash')), row=3, col=1)

# Subplot 4: Drawdown
fig.add_trace(go.Scatter(x=pf.drawdown().index, y=pf.drawdown() * 100, name='Drawdown', 
                         fill='tozeroy', line=dict(color='red', width=1)), row=4, col=1)

fig.update_layout(
    title=f"EMA({EMA_PERIOD}) + RSI({RSI_PERIOD}) Hybrid Strategy - {SYMBOL}",
    template="plotly_dark",
    height=1200,
    showlegend=True,
    hovermode='x unified'
)

fig.update_yaxes(title_text="Price ($)", row=1, col=1)
fig.update_yaxes(title_text="RSI", row=2, col=1)
fig.update_yaxes(title_text="Portfolio Value ($)", row=3, col=1)
fig.update_yaxes(title_text="Drawdown (%)", row=4, col=1)
fig.update_xaxes(title_text="Date", row=4, col=1)

fig.show()

# --- Export Trades ---
trades_file = script_dir / f"{SYMBOL}_ema_rsi_hybrid_trades.csv"
pf.positions.records_readable.to_csv(trades_file, index=False)
print(f"\nTrades exported to {trades_file}")

print("\n" + "=" * 80)
print("Backtest Complete!")
print("=" * 80)
