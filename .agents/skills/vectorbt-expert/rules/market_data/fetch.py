import os
from dataclasses import dataclass
from datetime import date, datetime
from typing import Optional

import pandas as pd


@dataclass(frozen=True)
class MarketDataConfig:
    market: str
    provider: Optional[str] = None
    exchange: Optional[str] = None
    benchmark_symbol: Optional[str] = None
    benchmark_exchange: Optional[str] = None
    benchmark_provider: Optional[str] = None
    source: Optional[str] = None


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        raise ValueError("No data returned from data provider")

    frame = df.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)

    lower_map = {str(col).lower(): col for col in frame.columns}
    rename_map = {}
    for canonical in ["open", "high", "low", "close", "volume"]:
        source_name = lower_map.get(canonical)
        if source_name is not None:
            rename_map[source_name] = canonical
    frame = frame.rename(columns=rename_map)

    if "timestamp" in frame.columns:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
        frame = frame.set_index("timestamp")
    else:
        frame.index = pd.to_datetime(frame.index)

    frame = frame.sort_index()
    if frame.index.tz is not None:
        frame.index = frame.index.tz_convert(None)

    required = ["open", "high", "low", "close"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Data provider response is missing required columns: {missing}")

    if "volume" not in frame.columns:
        frame["volume"] = 0.0

    return frame[["open", "high", "low", "close", "volume"]]


def fetch_market_data(
    symbol: str,
    interval: str,
    start_date: date | datetime | str,
    end_date: date | datetime | str,
    config: MarketDataConfig,
) -> pd.DataFrame:
    market = config.market.upper()
    default_market = os.getenv("DEFAULT_MARKET")
    if default_market:
        market = default_market.upper()
    provider = (config.provider or _default_provider_for_market(market)).lower()
    exchange = config.exchange

    if market == "CN":
        exchange_raw = (exchange or "").upper()
        if "INDEX" in exchange_raw:
            exchange = "INDEX"
            symbol = os.getenv("DEFAULT_CN_INDEX", "000300")
        else:
            if exchange_raw in {"", "NONE", "NSE", "BSE", "NFO", "NSE_INDEX", "BSE_INDEX"}:
                exchange = os.getenv("DEFAULT_CN_EXCHANGE", "SSE")
            if not str(symbol).isdigit():
                symbol = os.getenv("DEFAULT_CN_SYMBOL", "600519")
        if interval.lower() not in {"d", "1d", "daily"}:
            interval = "D"

    if provider == "openalgo":
        return _fetch_openalgo(
            symbol=symbol,
            exchange=exchange,
            interval=interval,
            start_date=start_date,
            end_date=end_date,
            source=config.source,
        )
    if provider == "yfinance":
        return _fetch_yfinance(
            symbol=symbol,
            interval=interval,
            start_date=start_date,
            end_date=end_date,
        )
    if provider == "akshare":
        return _fetch_akshare(
            symbol=symbol,
            exchange=exchange,
            interval=interval,
            start_date=start_date,
            end_date=end_date,
        )
    if provider == "tushare":
        return _fetch_tushare(
            symbol=symbol,
            exchange=exchange,
            interval=interval,
            start_date=start_date,
            end_date=end_date,
        )
    raise ValueError(f"Unsupported data provider: {provider}")


def get_default_benchmark(config: MarketDataConfig) -> tuple[str, MarketDataConfig]:
    market = config.market.upper()
    if market == "IN":
        return (
            config.benchmark_symbol or "NIFTY",
            MarketDataConfig(
                market="IN",
                provider=config.benchmark_provider or config.provider or "openalgo",
                exchange=config.benchmark_exchange or "NSE_INDEX",
                source=config.source,
            ),
        )
    if market == "US":
        return (
            config.benchmark_symbol or "^GSPC",
            MarketDataConfig(
                market="US",
                provider=config.benchmark_provider or config.provider or "yfinance",
            ),
        )
    if market == "CN":
        return (
            config.benchmark_symbol or "000300",
            MarketDataConfig(
                market="CN",
                provider=config.benchmark_provider or config.provider or "tushare",
                exchange=config.benchmark_exchange or "INDEX",
            ),
        )
    raise ValueError(f"Unsupported market for benchmark defaults: {market}")


def _default_provider_for_market(market: str) -> str:
    defaults = {
        "IN": "openalgo",
        "US": "yfinance",
        "CN": "tushare",
    }
    if market not in defaults:
        raise ValueError(f"Unsupported market: {market}")
    return defaults[market]


def _fetch_openalgo(symbol, exchange, interval, start_date, end_date, source):
    from openalgo import api

    if not exchange:
        raise ValueError("exchange is required for OpenAlgo requests")

    client = api(
        api_key=os.getenv("OPENALGO_API_KEY"),
        host=os.getenv("OPENALGO_HOST", "http://127.0.0.1:5000"),
    )
    request = {
        "symbol": symbol,
        "exchange": exchange,
        "interval": interval,
        "start_date": _format_date(start_date),
        "end_date": _format_date(end_date),
    }
    if source:
        request["source"] = source
    response = client.history(**request)
    if isinstance(response, dict):
        if response.get("status") == "error":
            raise ValueError(f"OpenAlgo API error: {response.get('message', 'Unknown error')}")
        response = pd.DataFrame(response)
    return normalize_ohlcv(response)


def _fetch_yfinance(symbol, interval, start_date, end_date):
    import yfinance as yf

    yf_interval = _map_interval_to_yfinance(interval)
    df = yf.download(
        symbol,
        start=_format_datetime(start_date),
        end=_format_datetime(end_date),
        interval=yf_interval,
        auto_adjust=True,
        progress=False,
        multi_level_index=False,
    )
    return normalize_ohlcv(df)


def _fetch_akshare(symbol, exchange, interval, start_date, end_date):
    import akshare as ak

    normalized_exchange = (exchange or "SSE").upper()
    interval = interval.lower()
    start_str = _format_akshare_date(start_date)
    end_str = _format_akshare_date(end_date)

    if normalized_exchange == "INDEX":
        if interval not in {"d", "1d", "daily"}:
            raise ValueError("AkShare index support in this adapter currently handles daily data only")
        df = ak.index_zh_a_hist(
            symbol=symbol,
            period="daily",
            start_date=start_str,
            end_date=end_str,
        )
    else:
        if interval not in {"d", "1d", "daily"}:
            raise ValueError("AkShare stock support in this adapter currently handles daily data only")
        stock_code = _normalize_cn_stock_symbol(symbol, normalized_exchange)
        adjust = os.getenv("CN_ADJUST", "qfq")
        df = ak.stock_zh_a_hist(
            symbol=stock_code,
            period="daily",
            start_date=start_str,
            end_date=end_str,
            adjust=adjust,
        )
    return _normalize_akshare_frame(df)


def _fetch_tushare(symbol, exchange, interval, start_date, end_date):
    import tushare as ts

    interval = interval.lower()
    if interval not in {"d", "1d", "daily"}:
        raise ValueError("Tushare adapter currently handles daily data only")

    token = os.getenv("TUSHARE_TOKEN")
    if not token:
        raise ValueError("TUSHARE_TOKEN is required for Tushare data provider")

    ts.set_token(token)
    pro = ts.pro_api()
    normalized_exchange = (exchange or "SSE").upper()

    if normalized_exchange == "INDEX":
        ts_code = _normalize_tushare_index_symbol(symbol, normalized_exchange)
        df = pro.index_daily(
            ts_code=ts_code,
            start_date=_format_tushare_date(start_date),
            end_date=_format_tushare_date(end_date),
        )
    else:
        ts_code = _normalize_tushare_stock_symbol(symbol, normalized_exchange)
        df = pro.daily(
            ts_code=ts_code,
            start_date=_format_tushare_date(start_date),
            end_date=_format_tushare_date(end_date),
        )

    frame = df.rename(
        columns={
            "trade_date": "timestamp",
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "vol": "volume",
        }
    )
    return normalize_ohlcv(frame)


def _normalize_akshare_frame(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.rename(
        columns={
            "日期": "timestamp",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
        }
    )
    return normalize_ohlcv(frame)


def _normalize_cn_stock_symbol(symbol: str, exchange: str) -> str:
    cleaned = symbol.split(".")[0]
    if cleaned.isdigit():
        return cleaned.zfill(6)
    raise ValueError(
        f"Unsupported CN stock symbol format: {symbol}. Use a 6-digit A-share code such as 600519 or 000001."
    )


def _map_interval_to_yfinance(interval: str) -> str:
    mapping = {
        "d": "1d",
        "1d": "1d",
        "w": "1wk",
        "1w": "1wk",
        "m": "1mo",
        "1m": "1m",
        "2m": "2m",
        "5m": "5m",
        "15m": "15m",
        "30m": "30m",
        "1h": "1h",
        "1mo": "1mo",
    }
    key = interval.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported yfinance interval: {interval}")
    return mapping[key]


def _normalize_tushare_stock_symbol(symbol: str, exchange: str) -> str:
    cleaned = symbol.split(".")[0]
    if not cleaned.isdigit():
        raise ValueError(
            f"Unsupported CN stock symbol format: {symbol}. Use a 6-digit A-share code such as 600519 or 000001."
        )
    suffix = "SH" if exchange in {"SSE", "SH"} else "SZ"
    return f"{cleaned.zfill(6)}.{suffix}"


def _normalize_tushare_index_symbol(symbol: str, exchange: str) -> str:
    cleaned = symbol.split(".")[0]
    if not cleaned.isdigit():
        raise ValueError(
            f"Unsupported CN index symbol format: {symbol}. Use a 6-digit index code such as 000300."
        )
    suffix = "SH" if exchange in {"INDEX", "SSE", "SH"} else "SZ"
    return f"{cleaned.zfill(6)}.{suffix}"


def _format_date(value: date | datetime | str) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d")
    return value.strftime("%Y-%m-%d")


def _format_datetime(value: date | datetime | str) -> datetime | str:
    if isinstance(value, str):
        return value
    if isinstance(value, datetime):
        return value
    return datetime.combine(value, datetime.min.time())


def _format_akshare_date(value: date | datetime | str) -> str:
    if isinstance(value, str):
        return value.replace("-", "")
    return value.strftime("%Y%m%d")


def _format_tushare_date(value: date | datetime | str) -> str:
    if isinstance(value, str):
        return value.replace("-", "")
    return value.strftime("%Y%m%d")
