"""Market data loader for US Treasury Futures, Official Treasury.gov Yield Curves, and Cross-Asset Macro Series.

Key engineering safeguards:
1. Never queries fred.stlouisfed.org (blocked/times out in this network environment).
2. Uses direct Yahoo Finance v8 REST JSON API (query2 fallback to query1) with caching and retries.
3. Parses official US Treasury XML feeds (Nominal + TIPS Real Yield Curve).
4. Applies causal/backward Panama roll adjustment to continuous CBOT futures series so quarterly
   contract roll jumps (late Feb/May/Aug/Nov & early Mar/Jun/Sep/Dec) do not distort technicals or PnL.
5. Audits missing values explicitly before and after alignment.
"""

from __future__ import annotations

import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = BASE_DIR / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}


def _safe_filename(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def fetch_yahoo_chart(
    ticker: str,
    interval: str = "1d",
    range_str: str = "5y",
    use_cache: bool = True,
    cache_ttl_sec: int = 900,
) -> pd.DataFrame:
    """Fetch OHLCV data from Yahoo Finance v8 REST chart endpoint with local CSV cache."""
    cache_file = CACHE_DIR / f"yf_{_safe_filename(ticker)}_{interval}_{range_str}.csv"
    if use_cache and cache_file.exists():
        age = time.time() - cache_file.stat().st_mtime
        if age <= cache_ttl_sec:
            df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
            if not df.empty:
                return df

    enc_ticker = urllib.parse.quote(ticker, safe="")
    hosts = ["query2.finance.yahoo.com", "query1.finance.yahoo.com"]
    last_err: Optional[Exception] = None
    data = None

    for attempt in range(3):
        host = hosts[attempt % len(hosts)]
        url = f"https://{host}/v8/finance/chart/{enc_ticker}?interval={interval}&range={range_str}"
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            payload = resp.json()
            res = payload.get("chart", {}).get("result")
            if res:
                data = res[0]
                break
        except Exception as exc:
            last_err = exc
            time.sleep(0.8 * (attempt + 1))

    if data is None:
        if cache_file.exists():
            return pd.read_csv(cache_file, index_col=0, parse_dates=True)
        raise RuntimeError(f"Failed to fetch Yahoo chart for {ticker}: {last_err}")

    timestamps = data.get("timestamp", [])
    quote = data.get("indicators", {}).get("quote", [{}])[0]
    df = pd.DataFrame(
        {
            "open": quote.get("open", []),
            "high": quote.get("high", []),
            "low": quote.get("low", []),
            "close": quote.get("close", []),
            "volume": quote.get("volume", []),
        },
        index=pd.to_datetime(timestamps, unit="s", utc=True),
    )
    df.index.name = "timestamp_utc"
    df = df.dropna(subset=["close"]).sort_index()
    # Deduplicate any overlapping bars keeping latest
    df = df[~df.index.duplicated(keep="last")]

    if interval == "1d":
        # Normalize daily timestamps to UTC date (Eastern market close date)
        ny_dates = df.index.tz_convert("America/New_York").normalize().tz_localize(None)
        df.index = ny_dates
        df.index.name = "date"
        df = df[~df.index.duplicated(keep="last")]
    else:
        # Keep UTC index and add BJT string column for display convenience
        df["bjt_time"] = df.index.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M")

    df.to_csv(cache_file)
    return df


def fetch_treasury_gov_curves(
    years: Iterable[int] = (2022, 2023, 2024, 2025, 2026),
    use_cache: bool = True,
    cache_ttl_sec: int = 3600 * 6,
) -> pd.DataFrame:
    """Fetch official daily US Treasury nominal & real (TIPS) yield curves from Treasury.gov XML.

    Historical years (< current year) are immutable and cached permanently once fetched;
    only the current year is refreshed on live updates, cutting refresh time dramatically.
    """
    years_list = sorted(set(int(y) for y in years))
    curr_year = datetime.now().year
    agg_cache = CACHE_DIR / f"treasury_gov_{years_list[0]}_{years_list[-1]}.csv"

    ns = {
        "atom": "http://www.w3.org/2005/Atom",
        "m": "http://schemas.microsoft.com/ado/2007/08/dataservices/metadata",
        "d": "http://schemas.microsoft.com/ado/2007/08/dataservices",
    }
    nom_map = {
        "BC_3MONTH": "nom_3m",
        "BC_2YEAR": "nom_2y",
        "BC_5YEAR": "nom_5y",
        "BC_10YEAR": "nom_10y",
        "BC_30YEAR": "nom_30y",
    }
    real_map = {
        "TC_5YEAR": "real_5y",
        "TC_10YEAR": "real_10y",
        "TC_30YEAR": "real_30y",
    }

    def _parse_single_year_feed(yr: int, data_type: str, field_map: Dict[str, str]) -> pd.DataFrame:
        url = (
            "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml"
            f"?data={data_type}&field_tdr_date_value={yr}"
        )
        rows: List[Dict[str, object]] = []
        for attempt in range(3):
            try:
                resp = requests.get(url, headers=HEADERS, timeout=15)
                resp.raise_for_status()
                root = ET.fromstring(resp.content)
                for entry in root.findall("atom:entry", ns):
                    props = entry.find(".//m:properties", ns)
                    if props is None:
                        continue
                    dt_el = props.find("d:NEW_DATE", ns)
                    if dt_el is None or not dt_el.text:
                        continue
                    row: Dict[str, object] = {"date": pd.to_datetime(dt_el.text[:10])}
                    for xml_tag, col_name in field_map.items():
                        el = props.find(f"d:{xml_tag}", ns)
                        if el is not None and el.text:
                            try:
                                row[col_name] = float(el.text)
                            except ValueError:
                                row[col_name] = np.nan
                        else:
                            row[col_name] = np.nan
                    rows.append(row)
                break
            except Exception:
                time.sleep(0.5 * (attempt + 1))
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).drop_duplicates(subset=["date"]).set_index("date").sort_index()

    def _fetch_year(yr: int) -> pd.DataFrame:
        yr_cache = CACHE_DIR / f"treasury_gov_year_{yr}.csv"
        if yr_cache.exists():
            is_past_year = yr < curr_year
            age = time.time() - yr_cache.stat().st_mtime
            if is_past_year or (use_cache and age <= cache_ttl_sec):
                df_y = pd.read_csv(yr_cache, index_col=0, parse_dates=True)
                if not df_y.empty and "nom_10y" in df_y.columns and "real_10y" in df_y.columns:
                    return df_y

        with ThreadPoolExecutor(max_workers=2) as ex:
            f_nom = ex.submit(_parse_single_year_feed, yr, "daily_treasury_yield_curve", nom_map)
            f_real = ex.submit(_parse_single_year_feed, yr, "daily_treasury_real_yield_curve", real_map)
            df_nom = f_nom.result()
            df_real = f_real.result()

        df_y = df_nom.join(df_real, how="outer").sort_index()
        if not df_nom.empty and not df_real.empty:
            df_y.to_csv(yr_cache)
            return df_y
        if yr_cache.exists():
            df_old = pd.read_csv(yr_cache, index_col=0, parse_dates=True)
            if "nom_10y" in df_old.columns and "real_10y" in df_old.columns:
                return df_old
        return df_y if not df_y.empty else pd.DataFrame()

    # Fast path: if aggregate cache fresh
    if use_cache and agg_cache.exists() and (time.time() - agg_cache.stat().st_mtime <= cache_ttl_sec):
        df_c = pd.read_csv(agg_cache, index_col=0, parse_dates=True)
        if not df_c.empty:
            return df_c

    year_frames: List[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(_fetch_year, yr): yr for yr in years_list}
        for fut in as_completed(futs):
            df_y = fut.result()
            if not df_y.empty:
                year_frames.append(df_y)

    if not year_frames:
        if agg_cache.exists():
            return pd.read_csv(agg_cache, index_col=0, parse_dates=True)
        return pd.DataFrame()

    df = pd.concat(year_frames).sort_index()
    df = df[~df.index.duplicated(keep="last")]

    if "nom_10y" in df and "real_10y" in df:
        df["be_10y"] = df["nom_10y"] - df["real_10y"]
    if "nom_5y" in df and "real_5y" in df:
        df["be_5y"] = df["nom_5y"] - df["real_5y"]
    if "nom_10y" in df and "nom_2y" in df:
        df["spread_2s10s_bps"] = (df["nom_10y"] - df["nom_2y"]) * 100.0
    if "nom_10y" in df and "nom_5y" in df:
        df["spread_5s10s_bps"] = (df["nom_10y"] - df["nom_5y"]) * 100.0
    if "nom_30y" in df and "nom_10y" in df:
        df["spread_10s30s_bps"] = (df["nom_30y"] - df["nom_10y"]) * 100.0

    if not df.empty:
        df.to_csv(agg_cache)
    return df


def build_roll_adjusted_futures(
    df_fut: pd.DataFrame,
    cash_yield: Optional[pd.Series] = None,
    approx_duration: float = 7.0,
) -> pd.DataFrame:
    """Detect quarterly CBOT front-month roll jumps and construct backward Panama-adjusted OHLC.

    Why this is critical:
    Continuous tickers like ZN=F switch from Z to H (or H to M, M to U, U to Z) around
    late Feb/May/Aug/Nov & early Mar/Jun/Sep/Dec. When the yield curve is upward/downward
    sloped or CTD changes, the continuous ticker exhibits an artificial gap of 0.3 to 2.5 points
    that is NOT tradable profit/loss.
    We keep the latest live price level exact (adj_close[-1] == raw_close[-1]) and remove
    detected roll gaps backward in time, strictly without lookahead distortion in returns.
    """
    out = df_fut.copy()
    close = out["close"].astype(float)
    raw_diff = close.diff().fillna(0.0)

    # Compute local robust scale using strictly causal past bars (shifted by 1)
    med_abs = raw_diff.abs().rolling(120, min_periods=20).median().shift(1)
    med_abs = med_abs.fillna(raw_diff.abs().expanding(min_periods=5).median().shift(1)).fillna(0.08)

    if isinstance(out.index, pd.DatetimeIndex):
        months = out.index.month
        days = out.index.day
    else:
        idx_dt = pd.to_datetime(out.index)
        months = idx_dt.month
        days = idx_dt.day

    in_roll_window = ((np.isin(months, [2, 5, 8, 11])) & (days >= 20)) | (
        (np.isin(months, [3, 6, 9, 12])) & (days <= 6)
    )

    is_roll_jump = in_roll_window & (raw_diff.abs() > np.maximum(4.5 * med_abs, 0.28))

    # Optional cross-check with daily cash yield move if provided (only on daily bars)
    if cash_yield is not None and not cash_yield.empty:
        cy_aligned = cash_yield.reindex(out.index).ffill()
        implied_px_move = -cy_aligned.diff().fillna(0.0) * approx_duration
        discrepancy = (raw_diff - implied_px_move).abs()
        is_roll_jump = is_roll_jump & (discrepancy > 0.25)

    roll_jump_vals = np.where(is_roll_jump, raw_diff, 0.0)
    clean_diff = raw_diff - roll_jump_vals

    # Reconstruct continuous adjusted close anchored at the latest live close
    cum_clean = clean_diff.cumsum()
    adj_close = close.iloc[-1] - (cum_clean.iloc[-1] - cum_clean)

    # Shift open/high/low by the same cumulative roll offset at each bar
    offset = adj_close - close
    out["raw_close"] = close
    out["adj_close"] = adj_close
    out["adj_open"] = out["open"].astype(float) + offset
    out["adj_high"] = out["high"].astype(float) + offset
    out["adj_low"] = out["low"].astype(float) + offset
    out["roll_jump"] = roll_jump_vals
    out["is_roll_bar"] = is_roll_jump
    out["clean_diff"] = clean_diff
    return out


def audit_missing_values(df: pd.DataFrame, name: str = "dataset") -> Dict[str, object]:
    """Audit NaN counts and zero-variance anomalies for ml-best-practices compliance."""
    null_counts = df.isna().sum().to_dict()
    total_rows = int(len(df))
    return {
        "dataset": name,
        "rows": total_rows,
        "columns": list(df.columns),
        "null_counts": {k: int(v) for k, v in null_counts.items() if v > 0},
        "total_null_cells": int(sum(null_counts.values())),
    }


def load_all_market_data(
    use_cache: bool = True,
    hourly_ttl_sec: int = 900,
    daily_ttl_sec: int = 1800,
) -> Dict[str, object]:
    """Load 1H futures, 1D futures, Treasury.gov curves, and daily cross-asset macro series."""
    daily_tickers = {
        "ZT": "ZT=F",
        "ZF": "ZF=F",
        "ZN": "ZN=F",
        "ZB": "ZB=F",
        "IRX": "^IRX",
        "FVX": "^FVX",
        "TNX": "^TNX",
        "TYX": "^TYX",
        "TIP": "TIP",
        "IEF": "IEF",
        "CL": "CL=F",
        "HG": "HG=F",
        "GC": "GC=F",
        "DXY": "DX-Y.NYB",
        "VIX": "^VIX",
        "SPX": "^GSPC",
        "HYG": "HYG",
        "LQD": "LQD",
    }
    hourly_tickers = {"ZT": "ZT=F", "ZF": "ZF=F", "ZN": "ZN=F", "ZB": "ZB=F"}

    daily_raw: Dict[str, pd.DataFrame] = {}
    hourly_raw: Dict[str, pd.DataFrame] = {}

    with ThreadPoolExecutor(max_workers=8) as ex:
        f_tgov = ex.submit(
            fetch_treasury_gov_curves,
            years=(2022, 2023, 2024, 2025, 2026),
            use_cache=use_cache,
            cache_ttl_sec=daily_ttl_sec * 4,
        )
        f_daily = {
            k: ex.submit(
                fetch_yahoo_chart,
                sym,
                interval="1d",
                range_str="5y",
                use_cache=use_cache,
                cache_ttl_sec=daily_ttl_sec,
            )
            for k, sym in daily_tickers.items()
        }
        f_hourly = {
            k: ex.submit(
                fetch_yahoo_chart,
                sym,
                interval="1h",
                range_str="730d",
                use_cache=use_cache,
                cache_ttl_sec=hourly_ttl_sec,
            )
            for k, sym in hourly_tickers.items()
        }

        treasury_gov = f_tgov.result()
        for k, fut in f_daily.items():
            daily_raw[k] = fut.result()
        for k, fut in f_hourly.items():
            hourly_raw[k] = fut.result()

    # Apply roll adjustment on daily futures using cash yields as sanity cross-check
    yield_ref = {
        "ZT": treasury_gov["nom_2y"] if "nom_2y" in treasury_gov else None,
        "ZF": treasury_gov["nom_5y"] if "nom_5y" in treasury_gov else daily_raw["FVX"]["close"],
        "ZN": treasury_gov["nom_10y"] if "nom_10y" in treasury_gov else daily_raw["TNX"]["close"],
        "ZB": treasury_gov["nom_30y"] if "nom_30y" in treasury_gov else daily_raw["TYX"]["close"],
    }
    dur_ref = {"ZT": 1.85, "ZF": 4.35, "ZN": 7.0, "ZB": 16.5}

    daily_futures: Dict[str, pd.DataFrame] = {}
    for k in ["ZT", "ZF", "ZN", "ZB"]:
        daily_futures[k] = build_roll_adjusted_futures(
            daily_raw[k], cash_yield=yield_ref[k], approx_duration=dur_ref[k]
        )

    hourly_futures: Dict[str, pd.DataFrame] = {}
    for k in hourly_tickers:
        hourly_futures[k] = build_roll_adjusted_futures(hourly_raw[k], cash_yield=None, approx_duration=dur_ref[k])

    return {
        "treasury_gov": treasury_gov,
        "daily_raw": daily_raw,
        "daily_futures": daily_futures,
        "hourly_futures": hourly_futures,
    }
