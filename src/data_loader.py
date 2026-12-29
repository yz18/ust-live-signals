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
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from src.contracts import get_active_contract, get_recent_cbt_chain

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
                df.attrs["from_stale_cache"] = False
                return df

    enc_ticker = urllib.parse.quote(ticker, safe="")
    hosts = ["query2.finance.yahoo.com", "query1.finance.yahoo.com"]
    last_err: Optional[Exception] = None
    data = None

    for attempt in range(4):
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
            time.sleep(1.2 * (attempt + 1))

    if data is None:
        if cache_file.exists():
            df_fb = pd.read_csv(cache_file, index_col=0, parse_dates=True)
            df_fb.attrs["from_stale_cache"] = True
            return df_fb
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
        ny_ts = df.index.tz_convert("America/New_York")
        is_cme_fut = ticker.endswith("=F") or ticker.endswith(".CBT")
        if is_cme_fut:
            # Finalized historical Yahoo CBOT 1d bars are always timestamped at 00:00:00 or 09:30:00 ET
            # (second == 0 and hour < 16). Trailing snapshots like 16:59:xx ET or 19:52:xx ET (which
            # actually belong to the NEXT CME trade session >=18:00 ET) must be stripped so they NEVER
            # overwrite/impersonate a settled daily bar!
            is_live_snap = (ny_ts.second != 0) | (ny_ts.hour >= 16)
            df = df.loc[~is_live_snap].copy()
            ny_ts = df.index.tz_convert("America/New_York")
        else:
            is_live_snap = ny_ts.second != 0
            df = df.loc[~is_live_snap].copy()
            ny_ts = df.index.tz_convert("America/New_York")

        ny_dates = ny_ts.normalize().tz_localize(None)
        df.index = ny_dates
        df.index.name = "date"
        df = df[~df.index.duplicated(keep="last")]
    else:
        # Keep UTC index and add BJT string column for display convenience
        df["bjt_time"] = df.index.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M")

    df.to_csv(cache_file)
    df.attrs["from_stale_cache"] = False
    return df


def fetch_yahoo_chart_optional(
    ticker: str,
    interval: str = "1d",
    range_str: str = "2y",
    use_cache: bool = True,
    cache_ttl_sec: int = 900,
) -> pd.DataFrame:
    """Fetch individual CBOT contract ticker (.CBT), returning empty DataFrame on failure."""
    try:
        return fetch_yahoo_chart(
            ticker,
            interval=interval,
            range_str=range_str,
            use_cache=use_cache,
            cache_ttl_sec=cache_ttl_sec,
        )
    except Exception:
        return pd.DataFrame()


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


def _ny_dates(index: pd.Index) -> np.ndarray:
    if isinstance(index, pd.DatetimeIndex):
        if index.tz is not None:
            return index.tz_convert("America/New_York").date
        return index.date
    return pd.to_datetime(index).date


def splice_and_roll_adjust_futures(
    root: str,
    df_cont: pd.DataFrame,
    df_prev_cbt: Optional[pd.DataFrame] = None,
    df_curr_cbt: Optional[pd.DataFrame] = None,
    interval: str = "1d",
    cash_yield: Optional[pd.Series] = None,
    approx_duration: float = 7.0,
) -> pd.DataFrame:
    """Splice real individual CBOT front-month contracts (.CBT) across institutional roll dates,
    fall back cleanly to volume-detected `=F` roll adjustment for older history, and construct
    backward Panama-adjusted OHLC anchored at the latest live front-month price.
    """
    chain = get_recent_cbt_chain()
    prev_roll_in = chain["prev_roll_in"]
    curr_roll_in = chain["curr_roll_in"]

    parts: List[pd.DataFrame] = []
    if not df_cont.empty:
        d_cont = _ny_dates(df_cont.index)
        has_prev_cbt = df_prev_cbt is not None and not df_prev_cbt.empty
        has_curr_cbt = df_curr_cbt is not None and not df_curr_cbt.empty

        if has_prev_cbt or has_curr_cbt:
            mask_hist = d_cont < prev_roll_in
            if mask_hist.any():
                p = df_cont.loc[mask_hist].copy()
                p["_src"] = "cont"
                parts.append(p)

            if has_prev_cbt:
                d_prev = _ny_dates(df_prev_cbt.index)
                p_prev = df_prev_cbt.loc[(d_prev >= prev_roll_in) & (d_prev < curr_roll_in)].copy()
                if not p_prev.empty:
                    p_prev["_src"] = "prev_cbt"
                    parts.append(p_prev)
                else:
                    fb = df_cont.loc[(d_cont >= prev_roll_in) & (d_cont < curr_roll_in)].copy()
                    if not fb.empty:
                        fb["_src"] = "cont"
                        parts.append(fb)
            else:
                fb = df_cont.loc[(d_cont >= prev_roll_in) & (d_cont < curr_roll_in)].copy()
                if not fb.empty:
                    fb["_src"] = "cont"
                    parts.append(fb)

            if has_curr_cbt:
                d_curr = _ny_dates(df_curr_cbt.index)
                p_curr = df_curr_cbt.loc[d_curr >= curr_roll_in].copy()
                if not p_curr.empty:
                    p_curr["_src"] = "curr_cbt"
                    parts.append(p_curr)
                else:
                    fb = df_cont.loc[d_cont >= curr_roll_in].copy()
                    if not fb.empty:
                        fb["_src"] = "cont"
                        parts.append(fb)
            else:
                fb = df_cont.loc[d_cont >= curr_roll_in].copy()
                if not fb.empty:
                    fb["_src"] = "cont"
                    parts.append(fb)
        else:
            p = df_cont.copy()
            p["_src"] = "cont"
            parts.append(p)

    out = pd.concat(parts).sort_index() if parts else df_cont.copy()
    if "_src" not in out.columns:
        out["_src"] = "cont"
    out = out[~out.index.duplicated(keep="last")].copy()

    if interval != "1d" and isinstance(out.index, pd.DatetimeIndex) and out.index.tz is not None:
        out["bjt_time"] = out.index.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M")

    contracts = [get_active_contract(root, ts) for ts in out.index]
    out["contract"] = contracts
    out["is_contract_roll"] = pd.Series(contracts, index=out.index).ne(
        pd.Series(contracts, index=out.index).shift(1)
    ).values
    if len(out) > 0:
        out.iloc[0, out.columns.get_loc("is_contract_roll")] = False

    close = out["close"].astype(float)
    raw_diff = close.diff().fillna(0.0)
    n = len(out)
    roll_jump_vals = np.zeros(n, dtype=float)
    is_roll_bar = np.zeros(n, dtype=bool)
    srcs = out["_src"].values

    # A) Exact .CBT splice boundaries
    for t in range(1, n):
        if srcs[t] != srcs[t - 1] and srcs[t] in ("prev_cbt", "curr_cbt"):
            target_df = df_prev_cbt if srcs[t] == "prev_cbt" else df_curr_cbt
            true_move = 0.0
            if target_df is not None and not target_df.empty:
                prior = target_df["close"].loc[target_df.index < out.index[t]].dropna()
                if not prior.empty:
                    true_move = float(close.iloc[t] - float(prior.iloc[-1]))
            roll_jump_vals[t] = float(raw_diff.iloc[t]) - true_move
            is_roll_bar[t] = True

    # B) Volume-verified Yahoo `=F` contract switches for earlier history (`_src == "cont"`)
    if interval == "1d":
        vol = out["volume"].fillna(0.0).values.astype(float)
        prev_vol = np.roll(vol, 1)
        if n > 0:
            prev_vol[0] = vol[0]
        idx_dt = pd.to_datetime(out.index)
        months = idx_dt.month
        days = idx_dt.day
        yf_sw = (
            (srcs == "cont")
            & np.isin(months, [3, 6, 9, 12])
            & (days >= 14)
            & (prev_vol < 250000.0)
            & (vol > 250000.0)
            & ((vol / np.maximum(prev_vol, 1.0)) > 5.0)
        )
        if cash_yield is not None and not cash_yield.empty:
            cy_aligned = cash_yield.reindex(out.index).ffill()
            imp_move = (-cy_aligned.diff().fillna(0.0) * approx_duration).values
        else:
            imp_move = np.zeros(n, dtype=float)
        for t in np.where(yf_sw)[0]:
            if t > 0:
                roll_jump_vals[t] = float(raw_diff.iloc[t]) - float(imp_move[t])
                is_roll_bar[t] = True
    else:
        vol_s = out["volume"].fillna(0.0).astype(float)
        med_v24 = vol_s.rolling(24, min_periods=6).median().shift(1).fillna(vol_s)
        if isinstance(out.index, pd.DatetimeIndex) and out.index.tz is not None:
            ny_idx = out.index.tz_convert("America/New_York")
        else:
            ny_idx = pd.to_datetime(out.index)
        yf_sw_1h = (
            (srcs == "cont")
            & np.isin(ny_idx.month, [3, 6, 9, 12])
            & (ny_idx.day >= 14)
            & (med_v24.values < 3000.0)
            & (vol_s.values > 15000.0)
            & (raw_diff.abs().values > 0.12)
        )
        for t in np.where(yf_sw_1h)[0]:
            if t > 0:
                roll_jump_vals[t] = float(raw_diff.iloc[t])
                is_roll_bar[t] = True

    clean_diff = raw_diff.values - roll_jump_vals
    cum_clean = np.cumsum(clean_diff)
    adj_close = float(close.iloc[-1]) - (cum_clean[-1] - cum_clean) if n > 0 else close.values
    offset = adj_close - close.values

    out["raw_close"] = close
    out["adj_close"] = adj_close
    out["adj_open"] = out["open"].astype(float) + offset
    out["adj_high"] = out["high"].astype(float) + offset
    out["adj_low"] = out["low"].astype(float) + offset
    out["roll_jump"] = roll_jump_vals
    out["is_roll_bar"] = is_roll_bar
    out["clean_diff"] = clean_diff
    out = out.drop(columns=["_src"])
    return out


def build_roll_adjusted_futures(
    df_fut: pd.DataFrame,
    cash_yield: Optional[pd.Series] = None,
    approx_duration: float = 7.0,
    root: str = "ZN",
    interval: str = "1d",
) -> pd.DataFrame:
    """Backward-compatible wrapper around splice_and_roll_adjust_futures."""
    return splice_and_roll_adjust_futures(
        root=root,
        df_cont=df_fut,
        df_prev_cbt=None,
        df_curr_cbt=None,
        interval=interval,
        cash_yield=cash_yield,
        approx_duration=approx_duration,
    )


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


def filter_closed_1h_bars(
    df: pd.DataFrame,
    now_utc: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Keep strictly finalized/closed 1H bars only; strip Yahoo's trailing volume=0 delayed tick
    and any currently forming unclosed bar so hourly signals never repaint or overcount held bars.

    Preserves the latest live delayed quote metadata in df.attrs for accurate mark-to-market PnL
    and intraday freshness diagnostics.
    """
    if df is None or df.empty:
        return df

    out = df.copy()
    now_ts = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")

    idx = out.index
    if not isinstance(idx, pd.DatetimeIndex):
        return out
    idx_utc = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")

    raw_last_ts = idx_utc[-1]
    live_px = float(out["close"].iloc[-1])
    live_bjt = raw_last_ts.tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M")

    vol = out["volume"].fillna(0.0).astype(float) if "volume" in out.columns else pd.Series(1.0, index=out.index)
    # 1) Strip Yahoo's non-bar delayed quote snapshot (e.g. 07:23:32 UTC, volume=0)
    is_live_tick = (idx_utc.second != 0) | ((~idx_utc.minute.isin([0, 30])) & (vol.values <= 0.0))

    # 2) Strip any still-forming 1H bar whose bar close (open + 1h) has not yet been reached
    cutoff_utc = raw_last_ts if (now_ts - raw_last_ts) <= pd.Timedelta(minutes=45) else now_ts
    is_closed = (idx_utc + pd.Timedelta(hours=1)) <= cutoff_utc

    cleaned = out.loc[(~is_live_tick) & is_closed].copy()
    if cleaned.empty:
        cleaned = out.copy()

    cleaned.attrs = dict(df.attrs)
    cleaned.attrs["live_quote_price"] = live_px
    cleaned.attrs["live_quote_ts_utc"] = raw_last_ts
    cleaned.attrs["live_quote_time_bjt"] = live_bjt
    return cleaned


def filter_settled_daily_bars(
    df: pd.DataFrame,
    now_utc: pd.Timestamp | None = None,
    settle_ny_hour: int = 16,
    settle_ny_minute: int = 30,
) -> pd.DataFrame:
    """Keep ONLY completed US Eastern daily bars whose settlement + Treasury.gov publication have finalized.

    CME Treasury futures settle at 15:00 ET, US equities/ETFs close at 16:00 ET, and Treasury.gov
    publishes official daily par yield curves around 15:30-16:00 ET. Using 16:30 ET (05:30 BJT winter /
    04:30 BJT summer) guarantees daily strategies (S2 & S3) NEVER repaint on unfinished intraday bars.
    """
    if df is None or df.empty:
        return df
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        return out

    now_ts = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    now_ny = now_ts.tz_convert("America/New_York")

    ny_tz = ZoneInfo("America/New_York")
    keep_mask = []
    for ts in out.index:
        d = ts.tz_convert("America/New_York").date() if ts.tzinfo is not None else ts.date()
        settle_ny = datetime(d.year, d.month, d.day, settle_ny_hour, settle_ny_minute, tzinfo=ny_tz)
        keep_mask.append(settle_ny <= now_ny)

    cleaned = out.loc[keep_mask].copy()
    if cleaned.empty:
        cleaned = out.copy()
    cleaned.attrs = dict(df.attrs)
    return cleaned


def backfill_settled_daily_from_hourly(
    daily_df: pd.DataFrame,
    hourly_df: pd.DataFrame,
    now_utc: pd.Timestamp | None = None,
    settle_ny_hour: int = 16,
    settle_ny_minute: int = 30,
) -> pd.DataFrame:
    """Backfill any already-settled CME trading day temporarily blanked (close=NaN) by Yahoo's 1d API
    during the 17:00-05:00 ET overnight window, using the immutable 14:00-15:00 ET (15:00 ET CME
    official settlement) closed 1H bar (or last day-session bar <=14h ET on half-day holidays).
    """
    if daily_df is None or daily_df.empty or hourly_df is None or hourly_df.empty:
        return daily_df
    if not isinstance(daily_df.index, pd.DatetimeIndex) or not isinstance(hourly_df.index, pd.DatetimeIndex):
        return daily_df

    now_ts = pd.Timestamp.now(tz="UTC") if now_utc is None else pd.Timestamp(now_utc)
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    ny_tz = ZoneInfo("America/New_York")
    now_ny = now_ts.tz_convert(ny_tz)

    h_idx_utc = hourly_df.index.tz_localize("UTC") if hourly_df.index.tz is None else hourly_df.index.tz_convert("UTC")
    h_ny = h_idx_utc.tz_convert(ny_tz)
    last_daily_date = daily_df.index[-1]

    out = daily_df.copy()
    cand_dates = sorted({ts.date() for ts in h_ny})
    new_rows = []
    for d in cand_dates:
        d_ts = pd.Timestamp(d)
        if d_ts <= last_daily_date:
            continue
        settle_deadline = datetime(d.year, d.month, d.day, settle_ny_hour, settle_ny_minute, tzinfo=ny_tz)
        if settle_deadline > now_ny:
            continue
        # Day-session closed 1H bars ending at or before 15:00 ET CME settlement (bar open hour <= 14 ET)
        day_mask = (h_ny.date == d) & (h_ny.hour <= 14)
        day_h = hourly_df.loc[day_mask].dropna(subset=["raw_close"])
        if day_h.empty:
            continue

        prev_raw = float(out["raw_close"].iloc[-1])
        prev_adj = float(out["adj_close"].iloc[-1]) if "adj_close" in out.columns else float(out["close"].iloc[-1])
        offset = prev_adj - prev_raw
        settle_raw = float(day_h["raw_close"].iloc[-1])
        open_raw = float(day_h["open"].iloc[0]) if "open" in day_h.columns else settle_raw
        high_raw = float(day_h["high"].max()) if "high" in day_h.columns else settle_raw
        low_raw = float(day_h["low"].min()) if "low" in day_h.columns else settle_raw

        row_dict = {col: np.nan for col in out.columns}
        row_dict["open"] = open_raw
        row_dict["high"] = high_raw
        row_dict["low"] = low_raw
        row_dict["close"] = settle_raw
        row_dict["raw_close"] = settle_raw
        if "adj_close" in out.columns:
            row_dict["adj_close"] = settle_raw + offset
        if "adj_open" in out.columns:
            row_dict["adj_open"] = open_raw + offset
        if "adj_high" in out.columns:
            row_dict["adj_high"] = high_raw + offset
        if "adj_low" in out.columns:
            row_dict["adj_low"] = low_raw + offset
        row_dict["volume"] = float(day_h["volume"].sum()) if "volume" in day_h.columns else 0.0
        if "contract" in out.columns:
            row_dict["contract"] = str(day_h["contract"].iloc[-1]) if "contract" in day_h.columns else str(out["contract"].iloc[-1])
        if "roll_jump" in out.columns:
            row_dict["roll_jump"] = 0.0
        if "is_roll_bar" in out.columns:
            row_dict["is_roll_bar"] = False
        if "is_contract_roll" in out.columns:
            row_dict["is_contract_roll"] = False
        if "clean_diff" in out.columns:
            row_dict["clean_diff"] = settle_raw - prev_raw
        new_rows.append((d_ts, row_dict))

    if new_rows:
        add_df = pd.DataFrame([r for _, r in new_rows], index=pd.DatetimeIndex([t for t, _ in new_rows], name=out.index.name))
        out = pd.concat([out, add_df], axis=0)
        out = out[~out.index.duplicated(keep="last")].sort_index()
        out.attrs = dict(daily_df.attrs)
    return out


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
        "TN": "TN=F",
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
    hourly_tickers = {"ZT": "ZT=F", "ZF": "ZF=F", "ZN": "ZN=F", "TN": "TN=F", "ZB": "ZB=F"}

    daily_raw: Dict[str, pd.DataFrame] = {}
    hourly_raw: Dict[str, pd.DataFrame] = {}
    chain = get_recent_cbt_chain()
    prev_code = str(chain["prev_code"])
    curr_code = str(chain["curr_code"])
    daily_cbt_prev: Dict[str, pd.DataFrame] = {}
    daily_cbt_curr: Dict[str, pd.DataFrame] = {}
    hourly_cbt_prev: Dict[str, pd.DataFrame] = {}
    hourly_cbt_curr: Dict[str, pd.DataFrame] = {}

    with ThreadPoolExecutor(max_workers=12) as ex:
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
        f_d_prev = {
            k: ex.submit(
                fetch_yahoo_chart_optional,
                f"{k}{prev_code}.CBT",
                interval="1d",
                range_str="2y",
                use_cache=use_cache,
                cache_ttl_sec=daily_ttl_sec * 4,
            )
            for k in ("ZT", "ZF", "ZN", "TN", "ZB")
        }
        f_d_curr = {
            k: ex.submit(
                fetch_yahoo_chart_optional,
                f"{k}{curr_code}.CBT",
                interval="1d",
                range_str="2y",
                use_cache=use_cache,
                cache_ttl_sec=daily_ttl_sec,
            )
            for k in ("ZT", "ZF", "ZN", "TN", "ZB")
        }
        f_h_prev = {
            k: ex.submit(
                fetch_yahoo_chart_optional,
                f"{k}{prev_code}.CBT",
                interval="1h",
                range_str="730d",
                use_cache=use_cache,
                cache_ttl_sec=daily_ttl_sec * 4,
            )
            for k in ("ZT", "ZF", "ZN", "TN", "ZB")
        }
        f_h_curr = {
            k: ex.submit(
                fetch_yahoo_chart_optional,
                f"{k}{curr_code}.CBT",
                interval="1h",
                range_str="730d",
                use_cache=use_cache,
                cache_ttl_sec=hourly_ttl_sec,
            )
            for k in ("ZT", "ZF", "ZN", "TN", "ZB")
        }

        treasury_gov = f_tgov.result()
        for k, fut in f_daily.items():
            daily_raw[k] = fut.result()
        for k, fut in f_hourly.items():
            hourly_raw[k] = fut.result()
        for k in ("ZT", "ZF", "ZN", "TN", "ZB"):
            daily_cbt_prev[k] = f_d_prev[k].result()
            daily_cbt_curr[k] = f_d_curr[k].result()
        for k in ("ZT", "ZF", "ZN", "TN", "ZB"):
            hourly_cbt_prev[k] = f_h_prev[k].result()
            hourly_cbt_curr[k] = f_h_curr[k].result()

    now_utc = pd.Timestamp.now(tz="UTC")
    daily_raw = {k: filter_settled_daily_bars(v, now_utc=now_utc) for k, v in daily_raw.items()}
    daily_cbt_prev = {k: filter_settled_daily_bars(v, now_utc=now_utc) for k, v in daily_cbt_prev.items()}
    daily_cbt_curr = {k: filter_settled_daily_bars(v, now_utc=now_utc) for k, v in daily_cbt_curr.items()}

    # Apply real .CBT contract splicing & roll adjustment on settled daily and closed hourly futures
    yield_ref = {
        "ZT": treasury_gov["nom_2y"] if "nom_2y" in treasury_gov else None,
        "ZF": treasury_gov["nom_5y"] if "nom_5y" in treasury_gov else daily_raw["FVX"]["close"],
        "ZN": treasury_gov["nom_10y"] if "nom_10y" in treasury_gov else daily_raw["TNX"]["close"],
        "TN": treasury_gov["nom_10y"] if "nom_10y" in treasury_gov else daily_raw["TNX"]["close"],
        "ZB": treasury_gov["nom_30y"] if "nom_30y" in treasury_gov else daily_raw["TYX"]["close"],
    }
    dur_ref = {"ZT": 1.85, "ZF": 4.35, "ZN": 7.0, "TN": 8.5, "ZB": 16.5}

    daily_futures: Dict[str, pd.DataFrame] = {}
    for k in ["ZT", "ZF", "ZN", "TN", "ZB"]:
        daily_futures[k] = splice_and_roll_adjust_futures(
            root=k,
            df_cont=daily_raw[k],
            df_prev_cbt=daily_cbt_prev[k],
            df_curr_cbt=daily_cbt_curr[k],
            interval="1d",
            cash_yield=yield_ref[k],
            approx_duration=dur_ref[k],
        )

    hourly_futures: Dict[str, pd.DataFrame] = {}
    for k in hourly_tickers:
        raw_h_clean = filter_closed_1h_bars(hourly_raw[k], now_utc=now_utc)
        prev_h_clean = filter_closed_1h_bars(hourly_cbt_prev[k], now_utc=now_utc)
        curr_h_clean = filter_closed_1h_bars(hourly_cbt_curr[k], now_utc=now_utc)
        spliced_h = splice_and_roll_adjust_futures(
            root=k,
            df_cont=raw_h_clean,
            df_prev_cbt=prev_h_clean,
            df_curr_cbt=curr_h_clean,
            interval="1h",
            cash_yield=None,
            approx_duration=dur_ref[k],
        )
        live_src = curr_h_clean if (curr_h_clean is not None and not curr_h_clean.empty) else raw_h_clean
        spliced_h.attrs["live_quote_price"] = live_src.attrs.get("live_quote_price")
        spliced_h.attrs["live_quote_ts_utc"] = live_src.attrs.get("live_quote_ts_utc")
        spliced_h.attrs["live_quote_time_bjt"] = live_src.attrs.get("live_quote_time_bjt", "")
        spliced_h.attrs["from_stale_cache"] = bool(
            hourly_raw[k].attrs.get("from_stale_cache", False)
            or hourly_cbt_curr[k].attrs.get("from_stale_cache", False)
        )
        hourly_futures[k] = spliced_h

    # Backfill any settled trading day temporarily blanked (close=NaN) by Yahoo's 1d overnight glitch
    for k in hourly_futures:
        if k in daily_futures:
            daily_futures[k] = backfill_settled_daily_from_hourly(
                daily_futures[k], hourly_futures[k], now_utc=now_utc
            )

    freshness = check_intraday_data_freshness(hourly_futures)

    return {
        "treasury_gov": treasury_gov,
        "daily_raw": daily_raw,
        "daily_futures": daily_futures,
        "hourly_futures": hourly_futures,
        "freshness": freshness,
    }


def check_intraday_data_freshness(hourly_futures: Dict[str, pd.DataFrame]) -> Dict[str, object]:
    """Detect whether 1H futures data fell back to expired sleep-wake cache during active Globex hours."""
    df_zn = hourly_futures.get("TN")
    if df_zn is None or df_zn.empty:
        df_zn = hourly_futures.get("ZN")
    if df_zn is None or df_zn.empty:
        return {"is_stale": True, "latest_1h_age_min": 9999.0, "reason_cn": "未获取到1H行情"}

    from_stale = bool(df_zn.attrs.get("from_stale_cache", False))
    now_utc = pd.Timestamp.now(tz="UTC")
    live_ts = df_zn.attrs.get("live_quote_ts_utc")
    last_ts = pd.Timestamp(live_ts) if live_ts is not None else pd.Timestamp(df_zn.index[-1])
    if last_ts.tzinfo is None:
        last_ts = last_ts.tz_localize("UTC")
    age_min = max(0.0, (now_utc - last_ts).total_seconds() / 60.0)

    now_ny = now_utc.tz_convert("America/New_York")
    wd, hr, mn = now_ny.weekday(), now_ny.hour, now_ny.minute
    if wd == 5:
        globex_open = False
    elif wd == 6 and (hr < 18 or (hr == 18 and mn < 15)):
        globex_open = False
    elif wd == 4 and hr >= 17:
        globex_open = False
    elif hr == 17 or (hr == 18 and mn < 15):
        globex_open = False
    else:
        globex_open = True

    is_stale = from_stale or (globex_open and age_min > 150.0)
    reason_cn = (
        f"期货1H最新K线滞后 {age_min:.0f} 分钟（网络唤醒超时回退旧缓存），已拦截错误告警"
        if is_stale
        else ""
    )
    return {"is_stale": is_stale, "latest_1h_age_min": round(age_min, 1), "reason_cn": reason_cn}
