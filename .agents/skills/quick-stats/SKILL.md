---
name: quick-stats
description: Quickly fetch data and print key backtest stats for a symbol with a default EMA crossover strategy. No file creation needed - runs inline in a notebook cell or prints to console.
argument-hint: "[symbol] [exchange] [interval]"
allowed-tools: Read, Bash, Glob, Grep
---

Generate a quick inline backtest and print stats. Do NOT create a file - output code directly for the user to run or execute in a notebook.

## Arguments

- `$0` = symbol (e.g., SBIN, RELIANCE). Default: SBIN
- `$1` = exchange. Default: NSE
- `$2` = interval. Default: D

## Instructions

Generate a single code block the user can paste into a Jupyter cell or run as a script. The code must:

1. Fetch data via `market_data.fetch_market_data()` (OpenAlgo/yfinance/AkShare/Tushare via unified adapter)
2. **Use TA-Lib** for EMA 10/20 crossover (never VectorBT built-in)
3. Clean signals with `ta.exrem()` (always `.fillna(False)` before exrem)
4. Use **Indian delivery fees**: `fees=0.00111, fixed_fees=20`
5. Fetch benchmark via `market_data.get_default_benchmark()` (defaults to NIFTY for IN, ^GSPC for US, 000300 for CN)
6. Print a compact results summary:

```
Symbol: SBIN | Exchange: NSE | Interval: D
Strategy: EMA 10/20 Crossover
Period: 2023-01-01 to 2026-02-27
Fees: Delivery Equity (0.111% + Rs 20/order)
-------------------------------------------
Total Return:    45.23%
Sharpe Ratio:    1.45
Sortino Ratio:   2.01
Max Drawdown:   -12.34%
Win Rate:        42.5%
Profit Factor:   1.67
Total Trades:    28
-------------------------------------------
Benchmark (NIFTY): 32.10%
Alpha:           +13.13%
```

7. **Explain** key metrics in plain language for normal traders
8. Show equity curve plot using Plotly (`template="plotly_dark"`)

## Market Data Snippet

```python
from market_data import MarketDataConfig, fetch_market_data, get_default_benchmark

data_config = MarketDataConfig(
    market="IN",          # IN, US, CN
    provider=None,        # None = market default
    exchange="NSE",
    source="db",          # OpenAlgo only
)

df = fetch_market_data(
    symbol="SBIN",
    interval="D",
    start_date="2022-01-01",
    end_date="2025-01-01",
    config=data_config,
)

bench_symbol, bench_config = get_default_benchmark(data_config)
df_bench = fetch_market_data(
    symbol=bench_symbol,
    interval="D",
    start_date="2022-01-01",
    end_date="2025-01-01",
    config=bench_config,
)
```

## Example Usage

`/quick-stats RELIANCE`
`/quick-stats HDFCBANK NSE 1h`
