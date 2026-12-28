"""Strategy 3: Fixed-Income Fundamental Valuation, Institutional Flow & Macro News Strategy.

Combines stationary, economically grounded fixed-income fundamental signals (all strictly causal,
zero lookahead) targeting 3-6 day holding periods (~1.5-2.5 trades/month for a 1-month mandate):
1. Term-Premium Overshoot vs Fed Policy 2Y Anchor (tp_z):
   - 10Y - 0.75*2Y (or 5Y - 0.85*2Y) 30d causal Z-score. Captures long-end yield overshoot
     relative to market-priced Fed policy path.
2. Official TIPS Real-Yield Value (real_z):
   - Treasury.gov Real 10Y / 5Y yield 30d causal Z-score. High real yields tighten financial
     conditions and attract institutional real-money buying.
3. Institutional Month-End Index Rebalance & Mid-Month Coupon Auction Supply (inst_calendar_flow):
   - Deterministic calendar effect: Bloomberg Barclays bond index duration extension in last 4
     business days / first 2 business days (+0.55), vs mid-month 10Y/30Y supply concession (-0.40).
4. Stationary 5-Day Cross-Asset Macro Ridge Residual (cross_asset_resid_z):
   - Rolling 120-day causal Ridge regression predicting 5d yield change from 5d changes in
     WTI Crude, Copper/Gold, HYG/LQD credit, DXY, S&P500, VIX, and 10Y Breakeven.
5. Live Fed & US Treasury RSS News Sentiment Overlay + Macro Event Risk Calendar.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.contracts import format_price_dual, get_active_contract, get_spec, ny_date_to_bjt_settle


@dataclass
class MacroConfig:
    name: str
    symbol: str
    mode: str  # 'real_tp_flow' | 'macro_ensemble'
    entry_thresh: float
    exit_thresh: float
    max_hold_days: int
    stop_atr_mult: float = 3.5


MACRO_CANDIDATES: List[MacroConfig] = [
    # Primary Production: Ultra 10Y TN (pure 9.5-10Y CTD aligns directly with Treasury 10Y nominal & TIPS real yields)
    MacroConfig(
        name="TN_RealYield_TermPrem_Flow",
        symbol="TN",
        mode="real_tp_flow",
        entry_thresh=1.30,
        exit_thresh=0.10,
        max_hold_days=6,
        stop_atr_mult=3.5,
    ),
    # Reference Benchmark: Classic 10Y ZN (~6.5Y CTD)
    MacroConfig(
        name="ZN_RealYield_TermPrem_Flow",
        symbol="ZN",
        mode="real_tp_flow",
        entry_thresh=1.30,
        exit_thresh=0.10,
        max_hold_days=6,
        stop_atr_mult=3.5,
    ),
    MacroConfig(
        name="TN_RealYield_TermPrem_Active",
        symbol="TN",
        mode="real_tp_flow",
        entry_thresh=1.10,
        exit_thresh=0.10,
        max_hold_days=6,
        stop_atr_mult=3.5,
    ),
    MacroConfig(
        name="ZF_RealYield_TermPrem_Flow",
        symbol="ZF",
        mode="real_tp_flow",
        entry_thresh=1.30,
        exit_thresh=0.10,
        max_hold_days=6,
        stop_atr_mult=3.5,
    ),
    MacroConfig(
        name="TN_Macro_Full_Ensemble",
        symbol="TN",
        mode="macro_ensemble",
        entry_thresh=1.15,
        exit_thresh=0.05,
        max_hold_days=5,
        stop_atr_mult=3.5,
    ),
]


def build_macro_feature_matrix(
    daily_raw: Dict[str, pd.DataFrame],
    daily_futures: Dict[str, pd.DataFrame],
    treasury_gov: pd.DataFrame,
    target_symbol: str = "ZN",
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Construct aligned, forward-filled-only daily fundamental dataset and audit missing values."""
    fut_src = daily_futures[target_symbol].copy()
    if "contract" not in fut_src.columns:
        fut_src["contract"] = [get_active_contract(target_symbol, ts) for ts in fut_src.index]
    if "is_contract_roll" not in fut_src.columns:
        fut_src["is_contract_roll"] = False
    fut = fut_src[["adj_close", "raw_close", "adj_high", "adj_low", "clean_diff", "contract", "is_contract_roll"]].copy()
    idx = fut.index

    raw_series = {
        "y2": treasury_gov["nom_2y"] if "nom_2y" in treasury_gov else pd.Series(np.nan, index=idx),
        "y5": treasury_gov["nom_5y"] if "nom_5y" in treasury_gov else daily_raw["FVX"]["close"],
        "y10": treasury_gov["nom_10y"] if "nom_10y" in treasury_gov else daily_raw["TNX"]["close"],
        "real5": treasury_gov["real_5y"] if "real_5y" in treasury_gov else pd.Series(np.nan, index=idx),
        "real10": treasury_gov["real_10y"] if "real_10y" in treasury_gov else pd.Series(np.nan, index=idx),
        "be10": treasury_gov["be_10y"] if "be_10y" in treasury_gov else pd.Series(np.nan, index=idx),
        "oil": daily_raw["CL"]["close"],
        "copper": daily_raw["HG"]["close"],
        "gold": daily_raw["GC"]["close"],
        "dxy": daily_raw["DXY"]["close"],
        "vix": daily_raw["VIX"]["close"],
        "spx": daily_raw["SPX"]["close"],
        "hyg": daily_raw["HYG"]["close"],
        "lqd": daily_raw["LQD"]["close"],
    }

    df = fut.copy()
    for col, s in raw_series.items():
        df[col] = s.reindex(idx).ffill()

    audit_pre = {k: int(v) for k, v in df.isna().sum().to_dict().items() if v > 0}
    df = df.dropna(subset=["y2", "y5", "y10", "real5", "real10", "be10", "oil", "copper", "gold", "dxy", "vix", "spx", "hyg", "lqd"])

    # 20-day ATR on adjusted futures for catastrophe stop sizing
    tr = pd.concat(
        [
            df["adj_high"] - df["adj_low"],
            (df["adj_high"] - df["adj_close"].shift(1)).abs(),
            (df["adj_low"] - df["adj_close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr_1d"] = tr.ewm(span=20, adjust=False).mean()

    # 1. Term-Premium Overshoot vs Fed 2Y Policy Anchor (causal 30d Z-score)
    is_10y = target_symbol.upper() in ("ZN", "TN")
    tp_spread = (df["y10"] - 0.75 * df["y2"]) if is_10y else (df["y5"] - 0.85 * df["y2"])
    df["tp_z"] = (
        (tp_spread - tp_spread.rolling(30, min_periods=15).mean().shift(1))
        / tp_spread.rolling(30, min_periods=15).std(ddof=1).shift(1).replace(0, np.nan)
    ).clip(-3.5, 3.5)

    # 2. Official TIPS Real Yield Value (causal 30d Z-score)
    real_col = "real10" if is_10y else "real5"
    df["real_z"] = (
        (df[real_col] - df[real_col].rolling(30, min_periods=15).mean().shift(1))
        / df[real_col].rolling(30, min_periods=15).std(ddof=1).shift(1).replace(0, np.nan)
    ).clip(-3.5, 3.5)

    # 3. Deterministic Institutional Month-End Rebalance & Mid-Month Coupon Supply Flow
    dates_d = df.index.values.astype("datetime64[D]")
    me_d = (df.index + pd.offsets.MonthEnd(0)).values.astype("datetime64[D]")
    ms_d = (df.index - pd.offsets.MonthBegin(1)).values.astype("datetime64[D]")
    bdays_left = np.busday_count(dates_d, me_d)
    bdays_into = np.busday_count(ms_d, dates_d)
    df["inst_calendar_flow"] = np.where(
        (bdays_left <= 3) | (bdays_into <= 1),
        0.55,
        np.where((df.index.day >= 8) & (df.index.day <= 11), -0.40, 0.0),
    )

    # 4. Stationary 5-Day Cross-Asset Macro Ridge Residual (causal 120d rolling window)
    df["cu_au"] = np.log(df["copper"] / df["gold"])
    df["hyg_lqd"] = np.log(df["hyg"] / df["lqd"])
    df["log_oil"] = np.log(df["oil"].clip(lower=1.0))
    df["log_dxy"] = np.log(df["dxy"])
    df["log_spx"] = np.log(df["spx"])
    df["log_vix"] = np.log(df["vix"])

    y_col = "y10" if is_10y else "y5"
    y_d5 = df[y_col].diff(5)
    X_df = pd.DataFrame(
        {
            "doil": df["log_oil"].diff(5),
            "dcuau": df["cu_au"].diff(5),
            "dhyg": df["hyg_lqd"].diff(5),
            "ddxy": df["log_dxy"].diff(5),
            "dspx": df["log_spx"].diff(5),
            "dvix": df["log_vix"].diff(5),
            "dbe": df["be10"].diff(5),
        }
    ).dropna()

    common_idx = X_df.index.intersection(y_d5.dropna().index)
    X_arr = X_df.loc[common_idx].values
    y_arr = y_d5.loc[common_idx].values
    resid_z = pd.Series(np.nan, index=df.index)
    pred_d5 = pd.Series(np.nan, index=df.index)

    win = 120
    for t in range(win, len(common_idx)):
        sc = StandardScaler()
        Xt = sc.fit_transform(X_arr[t - win : t])
        rg = Ridge(alpha=10.0).fit(Xt, y_arr[t - win : t])
        rt = y_arr[t - win : t] - rg.predict(Xt)
        sd = max(float(np.std(rt, ddof=1)), 0.02)
        p_t = float(rg.predict(sc.transform(X_arr[t : t + 1]))[0])
        pred_d5.loc[common_idx[t]] = p_t
        resid_z.loc[common_idx[t]] = (y_arr[t] - p_t) / sd

    df["cross_asset_resid_z"] = resid_z.clip(-3.5, 3.5)
    df["fv_yield_pred"] = df[y_col].shift(5) + pred_d5
    df["actual_yield"] = df[y_col]

    # Composite Scores
    df["score_real_tp_flow"] = 0.45 * df["tp_z"] + 0.35 * df["real_z"] + df["inst_calendar_flow"]
    df["score_macro_ensemble"] = (
        0.40 * df["tp_z"]
        + 0.30 * df["real_z"]
        + 0.20 * df["cross_asset_resid_z"]
        + df["inst_calendar_flow"]
    )

    clean_df = df.dropna(subset=["score_real_tp_flow", "score_macro_ensemble", "fv_yield_pred"]).copy()
    audit_info = {"pre_drop_nulls": audit_pre, "final_rows": len(clean_df)}
    return clean_df, audit_info


def backtest_macro_strategy(
    daily_raw: Dict[str, pd.DataFrame],
    daily_futures: Dict[str, pd.DataFrame],
    treasury_gov: pd.DataFrame,
    cfg: MacroConfig,
    lots: int = 1,
    is_split_date: str = "2025-01-01",
    last_6m_date: str = "2026-06-01",
) -> Dict[str, object]:
    df, audit = build_macro_feature_matrix(daily_raw, daily_futures, treasury_gov, target_symbol=cfg.symbol)
    spec = get_spec(cfg.symbol)
    n = len(df)
    signal_col = "score_real_tp_flow" if cfg.mode == "real_tp_flow" else "score_macro_ensemble"
    sig_vals = df[signal_col].values
    closes = df["adj_close"].values
    atrs = df["atr_1d"].values
    diffs = df["clean_diff"].values

    pos_arr = np.zeros(n, dtype=float)
    stop_arr = np.full(n, np.nan)
    pnl_gross = np.zeros(n, dtype=float)
    costs = np.zeros(n, dtype=float)
    trade_log: List[Dict[str, object]] = []
    entry_events: List[Dict[str, object]] = []
    exit_events: List[Dict[str, object]] = []

    raw_closes = df["raw_close"].values
    contracts = df["contract"].values
    is_rolls = df["is_contract_roll"].values
    tp_z_vals = df["tp_z"].values
    real_z_vals = df["real_z"].values
    flow_vals = df["inst_calendar_flow"].values

    now_bjt = datetime.now(ZoneInfo("Asia/Shanghai"))
    pos = 0
    entry_idx = -1
    entry_score_val = 0.0
    entry_date_str = ""
    entry_bjt_short = ""
    entry_contract = ""
    roll_cost_accum = 0.0
    roll_notes: List[str] = []
    stop_px = np.nan
    half_rt = 0.5 * spec.round_trip_cost_usd * lots
    roll_fee_unit = round(0.55 * spec.round_trip_cost_usd * lots, 2)

    for t in range(1, n):
        if pos != 0:
            pnl_gross[t] = pos * diffs[t] * spec.multiplier_usd * lots

        s = sig_vals[t]
        c = closes[t]
        a = max(atrs[t], spec.tick_size * 4)
        held = t - entry_idx if pos != 0 else 0
        new_pos = pos
        exit_type_cn = ""
        exit_reason_cn = ""

        if pos == 1:
            if c <= stop_px:
                new_pos = 0
                exit_type_cn = "日线ATR止损"
                exit_reason_cn = f"价格跌破 {cfg.stop_atr_mult:.1f}xATR 保护止损线"
            elif s <= cfg.exit_thresh:
                new_pos = 0
                exit_type_cn = "因子回归平仓"
                exit_reason_cn = f"基本面得分从 {entry_score_val:+.2f} 回落至 {s:+.2f} (目标 <= {cfg.exit_thresh:+.2f})"
            elif held >= cfg.max_hold_days:
                new_pos = 0
                exit_type_cn = "时间到期平仓"
                exit_reason_cn = f"持仓满 {cfg.max_hold_days} 个交易日时间止损离场 (得分={s:+.2f})"
        elif pos == -1:
            if c >= stop_px:
                new_pos = 0
                exit_type_cn = "日线ATR止损"
                exit_reason_cn = f"价格升破 {cfg.stop_atr_mult:.1f}xATR 保护止损线"
            elif s >= -cfg.exit_thresh:
                new_pos = 0
                exit_type_cn = "因子回归平仓"
                exit_reason_cn = f"基本面得分从 {entry_score_val:+.2f} 回升至 {s:+.2f} (目标 >= {-cfg.exit_thresh:+.2f})"
            elif held >= cfg.max_hold_days:
                new_pos = 0
                exit_type_cn = "时间到期平仓"
                exit_reason_cn = f"持仓满 {cfg.max_hold_days} 个交易日时间止损离场 (得分={s:+.2f})"

        if new_pos == 0 and pos == 0:
            if s >= cfg.entry_thresh:
                new_pos = 1
            elif s <= -cfg.entry_thresh:
                new_pos = -1

        if pos != 0 and new_pos == pos and bool(is_rolls[t]):
            prev_c = str(contracts[t - 1])
            curr_c = str(contracts[t])
            r_info = ny_date_to_bjt_settle(df.index[t])
            costs[t] += roll_fee_unit
            roll_cost_accum += roll_fee_unit
            roll_notes.append(f"{r_info['short_bjt']} [美东{str(df.index[t])[5:10]}] 移仓换月 {prev_c}→{curr_c} (扣展期费${roll_fee_unit:.1f})")
            if entry_events:
                entry_events[-1]["target"] = f"{entry_contract}→{curr_c} (已换月)"

        if new_pos != pos:
            costs[t] += abs(new_pos - pos) * half_rt
            date_str = str(df.index[t])[:10]
            t_info = ny_date_to_bjt_settle(df.index[t], now_bjt=now_bjt)
            c_t = str(contracts[t])
            px_desc = f"{c_t} {format_price_dual(float(raw_closes[t]), cfg.symbol)}"
            if pos != 0:
                net_trade_usd = round(
                    float(pnl_gross[entry_idx + 1 : t + 1].sum() - spec.round_trip_cost_usd * lots - roll_cost_accum), 2
                )
                target_str = (
                    c_t
                    if (c_t == entry_contract or not entry_contract)
                    else f"{entry_contract}→{c_t} (含换月)"
                )
                full_exit_reason = (exit_reason_cn or "触发基本面离场条件") + (
                    f" | {'; '.join(roll_notes)}" if roll_notes else ""
                )
                trade_log.append(
                    {
                        "entry_date": entry_date_str,
                        "exit_date": date_str,
                        "entry_contract": entry_contract,
                        "exit_contract": c_t,
                        "rolls": len(roll_notes),
                        "side": "LONG" if pos == 1 else "SHORT",
                        "hold_days": held,
                        "net_usd": net_trade_usd,
                    }
                )
                exit_events.append(
                    {
                        "strategy_key": "s3",
                        "strategy_label": f"策略三(基本面 {c_t})",
                        "target": target_str,
                        "time_bjt": t_info["label_bjt"],
                        "sort_ts": t_info["sort_ts"],
                        "entry_time_bjt": entry_bjt_short,
                        "direction_cn": "平多离场" if pos == 1 else "平空离场",
                        "price_desc": px_desc,
                        "hold_desc": f"{held} 交易日",
                        "net_usd": net_trade_usd,
                        "exit_type_cn": exit_type_cn or "信号平仓",
                        "reason_cn": full_exit_reason,
                    }
                )
                if entry_events:
                    entry_events[-1]["status_cn"] = "已平仓完结"
            if new_pos != 0:
                entry_idx = t
                entry_score_val = float(s)
                entry_date_str = date_str
                entry_bjt_short = str(t_info["short_bjt"])
                entry_raw_px = float(raw_closes[t])
                entry_contract = c_t
                roll_cost_accum = 0.0
                roll_notes = []
                stop_px = c - cfg.stop_atr_mult * a if new_pos == 1 else c + cfg.stop_atr_mult * a
                entry_reason = (
                    f"基本面综合得分 {s:+.2f} (阈值 ±{cfg.entry_thresh:.2f}): "
                    f"期限溢价Z={tp_z_vals[t]:+.2f}, 实际利率Z={real_z_vals[t]:+.2f}, 日历流={flow_vals[t]:+.2f}"
                )
                entry_events.append(
                    {
                        "strategy_key": "s3",
                        "strategy_label": f"策略三(基本面 {c_t})",
                        "target": c_t,
                        "time_bjt": t_info["label_bjt"],
                        "sort_ts": t_info["sort_ts"],
                        "direction_cn": "建仓做多" if new_pos == 1 else "建仓做空",
                        "price_desc": px_desc,
                        "entry_price": round(entry_raw_px, 4),
                        "entry_price_dual": format_price_dual(entry_raw_px, cfg.symbol),
                        "reason_cn": entry_reason,
                        "status_cn": "当前持仓中",
                        "held_days": 0,
                        "entry_score": round(entry_score_val, 2),
                    }
                )
            else:
                entry_contract = ""
                roll_cost_accum = 0.0
                roll_notes = []
                stop_px = np.nan

        pos = new_pos
        pos_arr[t] = pos
        stop_arr[t] = stop_px

    open_position: Dict[str, object] | None = None
    if pos != 0 and entry_events:
        held_days_now = (n - 1) - entry_idx
        entry_events[-1]["held_days"] = held_days_now
        gross_open_usd = float(pnl_gross[entry_idx + 1 :].sum())
        net_open_usd = gross_open_usd - spec.round_trip_cost_usd * lots - roll_cost_accum
        short_ts = entry_bjt_short[5:16] if len(entry_bjt_short) >= 16 else entry_bjt_short
        open_position = {
            "entry_time_bjt": str(entry_events[-1]["time_bjt"]),
            "entry_time_short": short_ts,
            "entry_price": float(entry_events[-1]["entry_price"]),
            "entry_price_dual": str(entry_events[-1]["entry_price_dual"]),
            "held_days": held_days_now,
            "unrealized_gross_usd": round(gross_open_usd, 2),
            "unrealized_net_usd": round(net_open_usd, 2),
        }

    df = df.copy()
    df["signal_score"] = sig_vals
    df["position"] = pos_arr
    df["stop_level"] = stop_arr
    df["pnl_gross"] = pnl_gross
    df["cost"] = costs
    df["net_pnl"] = pnl_gross - costs
    df["cum_net_usd"] = df["net_pnl"].cumsum()

    def _metrics(sub: pd.DataFrame, sub_tr: List[Dict[str, object]]) -> Dict[str, object]:
        tot = float(sub["net_pnl"].sum())
        m = float(sub["net_pnl"].mean()) if len(sub) > 5 else 0.0
        s = float(sub["net_pnl"].std(ddof=1)) if len(sub) > 5 else 1.0
        sharpe = (m / s) * np.sqrt(252.0) if s > 1e-9 else 0.0
        eq = sub["net_pnl"].cumsum()
        mdd = float((eq - eq.cummax()).min())
        wins = [x for x in sub_tr if x["net_usd"] > 0]
        months = max(1.0, (sub.index[-1] - sub.index[0]).days / 30.44)
        return {
            "net_usd": round(tot, 2),
            "return_on_margin_pct": round(100.0 * tot / (spec.initial_margin_est_usd * lots), 2),
            "sharpe": round(float(sharpe), 2),
            "max_dd_usd": round(mdd, 2),
            "trades": len(sub_tr),
            "trades_per_month": round(len(sub_tr) / months, 1),
            "win_rate_pct": round(100.0 * len(wins) / len(sub_tr), 1) if sub_tr else 0.0,
            "avg_hold_days": round(float(np.mean([x["hold_days"] for x in sub_tr])), 1) if sub_tr else 0.0,
        }

    split_ts = pd.Timestamp(is_split_date)
    last6_ts = pd.Timestamp(last_6m_date)
    df_is = df[df.index < split_ts]
    df_oos = df[df.index >= split_ts]
    df_6m = df[df.index >= last6_ts]

    tr_is = [x for x in trade_log if pd.Timestamp(x["exit_date"]) < split_ts]
    tr_oos = [x for x in trade_log if pd.Timestamp(x["exit_date"]) >= split_ts]
    tr_6m = [x for x in trade_log if pd.Timestamp(x["exit_date"]) >= last6_ts]

    return {
        "config": cfg,
        "spec": spec,
        "df": df,
        "audit": audit,
        "trades": trade_log,
        "entry_events": entry_events,
        "exit_events": exit_events,
        "open_position": open_position,
        "metrics_all": _metrics(df, trade_log),
        "metrics_is": _metrics(df_is, tr_is) if len(df_is) > 30 else {},
        "metrics_oos": _metrics(df_oos, tr_oos) if len(df_oos) > 30 else {},
        "metrics_6m": _metrics(df_6m, tr_6m) if len(df_6m) > 20 else {},
    }


def select_best_macro_strategy(
    daily_raw: Dict[str, pd.DataFrame],
    daily_futures: Dict[str, pd.DataFrame],
    treasury_gov: pd.DataFrame,
    lots: int = 1,
    prefer_symbol: str = "TN",
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    runs = [backtest_macro_strategy(daily_raw, daily_futures, treasury_gov, cfg, lots=lots) for cfg in MACRO_CANDIDATES]

    def _score(r: Dict[str, object]) -> float:
        m_is = r["metrics_is"].get("sharpe", -5.0)
        m_oos = r["metrics_oos"].get("sharpe", -5.0)
        m_6m = r["metrics_6m"].get("sharpe", -5.0)
        freq = r["metrics_all"].get("trades_per_month", 0.0)
        freq_bonus = 0.15 if 1.2 <= freq <= 8.0 else -0.3
        return 0.35 * m_is + 0.45 * m_oos + 0.20 * m_6m + freq_bonus

    ranked = sorted(runs, key=_score, reverse=True)
    pref = prefer_symbol.upper()
    pinned = [r for r in ranked if r["config"].symbol == pref and r["config"].entry_thresh == 1.30 and r["config"].mode == "real_tp_flow"]
    return (pinned[0] if pinned else ranked[0]), ranked


def extract_live_macro_signal(
    bt_result: Dict[str, object],
    news_info: Dict[str, object],
    hourly_futures: Dict[str, pd.DataFrame] | None = None,
) -> Dict[str, object]:
    """Combine backtested settled-daily fundamental signal with live RSS news sentiment overlay
    and a read-only intraday quote preview (never repaints official daily position state).
    """
    cfg: MacroConfig = bt_result["config"]
    spec = bt_result["spec"]
    df: pd.DataFrame = bt_result["df"]
    last = df.iloc[-1]
    prev = df.iloc[-2]
    pos = int(last["position"])
    prev_pos = int(prev["position"])
    raw_px = float(last["raw_close"])
    atr = float(last["atr_1d"])
    offset = raw_px - float(last["adj_close"])
    sl_live = (
        float(last["stop_level"]) + offset
        if np.isfinite(last["stop_level"])
        else (raw_px - cfg.stop_atr_mult * atr if pos >= 0 else raw_px + cfg.stop_atr_mult * atr)
    )

    news_score = float(news_info.get("aggregate_score", 0.0))
    quant_score = float(last["signal_score"])

    just_exited = (prev_pos != 0 and pos == 0)
    last_exit = bt_result.get("exit_events", [])[-1] if bt_result.get("exit_events") else None
    last_entry = bt_result.get("entry_events", [])[-1] if bt_result.get("entry_events") else None

    conflict_note = ""
    if pos == 1 and news_score <= -0.25:
        conflict_note = " (注意: 实时新闻偏鹰派，建议半仓或等数据落地)"
    elif pos == -1 and news_score >= 0.25:
        conflict_note = " (注意: 实时新闻偏鸽派，建议半仓或严设止损)"

    if pos == 1:
        sig = "LONG"
        badge_class = "LONG"
        action_cn = f"做多 {spec.active_contract} (基本面偏多){conflict_note}"
    elif pos == -1:
        sig = "SHORT"
        badge_class = "SHORT"
        action_cn = f"做空 {spec.active_contract} (基本面偏空){conflict_note}"
    else:
        sig = "FLAT"
        if just_exited and last_exit:
            badge_class = "EXIT_ALERT"
            action_cn = f"🚨 平仓离场 ({last_exit['exit_type_cn']}): 请平掉 {spec.active_contract} 原{'多' if prev_pos == 1 else '空'}单"
        else:
            badge_class = "FLAT"
            action_cn = f"空仓观望 (基本面得分 {quant_score:+.2f}，未达阈值 ±{cfg.entry_thresh:.2f})"

    open_pos = bt_result.get("open_position")
    entry_time_short = ""
    entry_price = None
    entry_price_dual = ""
    held_days = 0
    unrealized_gross_usd = None
    unrealized_net_usd = None

    if pos != 0 and open_pos:
        entry_time_short = str(open_pos["entry_time_short"])
        entry_price = float(open_pos["entry_price"])
        entry_price_dual = str(open_pos["entry_price_dual"])
        held_days = int(open_pos["held_days"])
        unrealized_gross_usd = float(open_pos["unrealized_gross_usd"])
        unrealized_net_usd = float(open_pos["unrealized_net_usd"])
        pnl_word = "浮盈" if unrealized_gross_usd >= 0 else "浮亏"
        pnl_disp = f"{pnl_word} {unrealized_gross_usd:+.1f} USD (扣费净 {unrealized_net_usd:+.1f} USD)"
        lifecycle_cn = (
            f"首次触发: {open_pos['entry_time_bjt']} @ {entry_price_dual} "
            f"(入场得分 {last_entry.get('entry_score', quant_score) if last_entry else quant_score:+.2f}, "
            f"已持仓 {held_days}/{cfg.max_hold_days} 天 | 最新{pnl_disp})"
        )
        if abs(quant_score) >= 1.1:
            catchup_advice_cn = "✅ 基本面偏离仍显著，日内未建仓者可正常入场"
        elif abs(quant_score) >= 0.5:
            catchup_advice_cn = "⚠️ 因子得分已部分回归，新仓不追（原仓继续持有）"
        else:
            catchup_advice_cn = "⛔ 因子已接近回归终点，严禁追单（原仓等待平仓）"
    else:
        lifecycle_cn = (
            f"最近平仓: {last_exit['time_bjt']} | {last_exit['exit_type_cn']} ({last_exit['net_usd']:+.1f} USD)"
            if last_exit
            else "近期暂无已完结交易"
        )
        catchup_advice_cn = (
            f"🚨 刚刚触发平仓: {last_exit['reason_cn']}"
            if (just_exited and last_exit)
            else f"当前空仓待命，等待综合得分突破 ±{cfg.entry_thresh:.2f}"
        )

    bar_info = ny_date_to_bjt_settle(df.index[-1], now_bjt=datetime.now(ZoneInfo("Asia/Shanghai")))

    intraday_preview_cn = ""
    intraday_time_bjt = ""
    if hourly_futures and cfg.symbol in hourly_futures:
        h_df = hourly_futures[cfg.symbol]
        px_live = h_df.attrs.get("live_quote_price") or (float(h_df["raw_close"].iloc[-1]) if not h_df.empty else None)
        intraday_time_bjt = str(h_df.attrs.get("live_quote_time_bjt") or "")
        if px_live is not None:
            tm_tag = f" ({intraday_time_bjt[-5:]} BJT)" if intraday_time_bjt else ""
            px_live_dual = format_price_dual(float(px_live), cfg.symbol)
            if pos != 0:
                delta_usd = pos * (float(px_live) - raw_px) * spec.multiplier_usd
                mtm_gross = (float(unrealized_gross_usd) if unrealized_gross_usd is not None else 0.0) + delta_usd
                intraday_preview_cn = (
                    f"盘中参考价 {spec.active_contract} {px_live_dual}{tm_tag} | 盘中实时浮盈亏约 {mtm_gross:+.1f} USD "
                    f"(正式信号按已结算日线定型，盘中不闪烁)"
                )
            else:
                intraday_preview_cn = (
                    f"盘中参考价 {spec.active_contract} {px_live_dual}{tm_tag} "
                    f"(正式信号按已结算日线定型，每日美东收盘+官方收益率公布后更新)"
                )

    return {
        "strategy_name": cfg.name,
        "contract": spec.active_contract,
        "symbol": cfg.symbol,
        "date": str(df.index[-1])[:10],
        "bar_time_bjt": bar_info["label_bjt"],
        "signal": sig,
        "badge_class": badge_class,
        "just_exited": just_exited,
        "position": pos,
        "action_cn": action_cn,
        "price": round(raw_px, 4),
        "price_dual": format_price_dual(raw_px, cfg.symbol),
        "intraday_time_bjt": intraday_time_bjt,
        "intraday_preview_cn": intraday_preview_cn,
        "stop_loss_dual": format_price_dual(sl_live, cfg.symbol),
        "entry_time_short": entry_time_short,
        "entry_price": entry_price,
        "entry_price_dual": entry_price_dual,
        "held_days": held_days,
        "unrealized_gross_usd": unrealized_gross_usd,
        "unrealized_net_usd": unrealized_net_usd,
        "macro_score": round(quant_score, 3),
        "fv_yield_10y_pred": round(float(last["fv_yield_pred"]), 3),
        "actual_yield_10y": round(float(last["actual_yield"]), 3),
        "lifecycle_cn": lifecycle_cn,
        "catchup_advice_cn": catchup_advice_cn,
        "last_exit_reason": last_exit["reason_cn"] if last_exit else "",
        "recent_entries": list(bt_result.get("entry_events", [])[-5:][::-1]),
        "recent_exits": list(bt_result.get("exit_events", [])[-5:][::-1]),
        "factor_breakdown": {
            "term_premium_z": round(float(last["tp_z"]), 2),
            "real_yield_z": round(float(last["real_z"]), 2),
            "cross_asset_resid_z": round(float(last["cross_asset_resid_z"]), 2),
            "inst_calendar_flow": round(float(last["inst_calendar_flow"]), 2),
            "composite_score": round(quant_score, 3),
            "news_sentiment_score": round(news_score, 3),
        },
    }
