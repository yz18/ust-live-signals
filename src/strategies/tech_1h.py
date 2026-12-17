"""Strategy 1: 1-Hour Quantitative Technical Strategy for US Treasury Futures (ZN / ZF / ZB).

Empirical microstructure finding on CBOT Treasury 1H bars (2024-07 to 2026-12):
- In-sample 1H, 4H, 48H, and 120H return autocorrelations are negative (-0.02 to -0.11).
- Tight EMA/breakout trend chasing suffers range whipsaws and ~330 round-trip commissions.
- Causal 72-Hour (~3-day) Bollinger Z-Score Mean Reversion (|Z| >= 2.2) captures liquidity
  overshoots and consistently delivers positive net-of-cost Sharpe in both IS and OOS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.contracts import decimal_to_cbots_32nds, format_price_dual, get_active_contract, get_spec


@dataclass
class Tech1HConfig:
    name: str
    symbol: str
    mode: str  # 'bollinger_meanrev' | 'ema_regime' | 'trend_pullback'
    fast_span: int
    slow_span: int
    atr_span: int
    param_a: float
    param_b: float
    min_hold_bars: int = 4
    active_bjt_only: bool = True
    hard_stop_pts: float = 0.0  # Entry-anchored fixed broker hard stop in price points (0 = disabled)


def _format_pts_32nds(pts: float) -> str:
    """Format a positive CBOT price offset in exact 32nds notation (e.g. 0.875 -> 0'28, 1.125 -> 1'04)."""
    if pts <= 0:
        return ""
    total_32 = int(round(pts * 32))
    whole, rem = divmod(total_32, 32)
    return f"{whole}'{rem:02d}"


DEFAULT_CANDIDATES: List[Tech1HConfig] = [
    # Primary Production: 72-Hour (~3-Day) Bollinger Z-Score Mean Reversion on Ultra 10Y TN
    # Dual-layer risk protection (duration-scaled to TN's ~1.25x ZN 1H volatility):
    #   1) Fixed entry-anchored broker hard stop: 1.125 pts = 1'04 (-$1,125/lot), immune to rolling-std drift
    #   2) Dynamic 1H-close catastrophe stop: |BB_Z| >= 3.8 (guards rapid 1-3h macro spikes)
    #   3) 48-hour max holding time stop
    Tech1HConfig(
        name="TN_1H_Bollinger72_MeanRev",
        symbol="TN",
        mode="bollinger_meanrev",
        fast_span=24,
        slow_span=72,
        atr_span=24,
        param_a=2.2,   # Entry |Z| >= 2.2 (with < 3.5 outlier guard)
        param_b=3.8,   # Dynamic 1H-close catastrophe stop |Z| >= 3.8
        min_hold_bars=1,
        active_bjt_only=False,
        hard_stop_pts=1.125,  # Exact 1'04 (36/32) = -$1,125/lot fixed exchange stop order
    ),
    # Reference Benchmark: 72-Hour Bollinger Z-Score Mean Reversion on Classic 10Y ZN
    Tech1HConfig(
        name="ZN_1H_Bollinger72_MeanRev",
        symbol="ZN",
        mode="bollinger_meanrev",
        fast_span=24,
        slow_span=72,
        atr_span=24,
        param_a=2.2,   # Entry |Z| >= 2.2 (with < 3.5 outlier guard)
        param_b=3.8,   # Dynamic 1H-close catastrophe stop |Z| >= 3.8
        min_hold_bars=1,
        active_bjt_only=False,
        hard_stop_pts=0.875,  # Exact 0'28 (28/32) = -$875/lot fixed exchange stop order
    ),
    # Candidate 2: 72-Hour Bollinger Mean Reversion on 5Y ZF
    Tech1HConfig(
        name="ZF_1H_Bollinger72_MeanRev",
        symbol="ZF",
        mode="bollinger_meanrev",
        fast_span=24,
        slow_span=72,
        atr_span=24,
        param_a=2.2,
        param_b=3.8,
        min_hold_bars=1,
        active_bjt_only=False,
        hard_stop_pts=0.50,   # Exact 16/32 = -$500/lot fixed exchange stop order
    ),
    # Candidate 3: 120-Hour Bollinger Mean Reversion on 30Y ZB
    Tech1HConfig(
        name="ZB_1H_Bollinger120_MeanRev",
        symbol="ZB",
        mode="bollinger_meanrev",
        fast_span=24,
        slow_span=120,
        atr_span=24,
        param_a=2.0,
        param_b=3.8,
        min_hold_bars=1,
        active_bjt_only=False,
        hard_stop_pts=1.75,   # Exact 56/32 = -$1,750/lot fixed exchange stop order
    ),
    # Benchmark 4: Trend-Filtered Pullback
    Tech1HConfig(
        name="ZN_1H_TrendPullback",
        symbol="ZN",
        mode="trend_pullback",
        fast_span=24,
        slow_span=168,
        atr_span=24,
        param_a=1.35,
        param_b=2.5,
        min_hold_bars=4,
        active_bjt_only=True,
    ),
    # Benchmark 5: Pure Trend-Following Dual-EMA (included to contrast whipsaw cost)
    Tech1HConfig(
        name="ZN_1H_DualEMA_Regime",
        symbol="ZN",
        mode="ema_regime",
        fast_span=24,
        slow_span=120,
        atr_span=24,
        param_a=0.18,
        param_b=2.5,
        min_hold_bars=6,
        active_bjt_only=True,
    ),
]


def _compute_indicators(df: pd.DataFrame, cfg: Tech1HConfig) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    close = df["adj_close"].astype(float)
    high = df["adj_high"].astype(float)
    low = df["adj_low"].astype(float)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(span=cfg.atr_span, adjust=False).mean()

    ema_fast = close.ewm(span=cfg.fast_span, adjust=False).mean()
    ema_slow = close.ewm(span=cfg.slow_span, adjust=False).mean()

    # Causal rolling Bollinger statistics shifted by 1 bar
    bb_win = cfg.slow_span
    bb_mean = close.rolling(bb_win, min_periods=max(24, bb_win // 2)).mean().shift(1)
    bb_std = close.rolling(bb_win, min_periods=max(24, bb_win // 2)).std(ddof=1).shift(1).replace(0, np.nan)
    bb_z = ((close - bb_mean) / bb_std).fillna(0.0)

    # Kaufman Efficiency Ratio over 24h window (purely causal)
    net_move = (close - close.shift(24)).abs()
    sum_abs = close.diff().abs().rolling(24, min_periods=12).sum()
    er = (net_move / sum_abs.replace(0, np.nan)).fillna(0.0)

    # Pullback z-score around fast EMA
    spread_fast = close - ema_fast
    spread_std = spread_fast.rolling(48, min_periods=20).std().replace(0, np.nan)
    pullback_z = (spread_fast / spread_std).fillna(0.0)

    out["open"] = df["adj_open"].astype(float) if "adj_open" in df.columns else close
    out["high"] = high
    out["low"] = low
    out["close"] = close
    out["raw_close"] = df["raw_close"].astype(float)
    out["atr"] = atr.bfill()
    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["bb_mean"] = bb_mean.bfill()
    out["bb_std"] = bb_std.bfill()
    out["bb_z"] = bb_z
    out["bb_upper"] = out["bb_mean"] + cfg.param_a * out["bb_std"]
    out["bb_lower"] = out["bb_mean"] - cfg.param_a * out["bb_std"]
    out["er"] = er
    out["pullback_z"] = pullback_z
    out["clean_diff"] = df["clean_diff"].astype(float)
    out["contract"] = (
        df["contract"].values
        if "contract" in df.columns
        else [get_active_contract(cfg.symbol, ts) for ts in df.index]
    )
    out["is_contract_roll"] = (
        df["is_contract_roll"].astype(bool).values
        if "is_contract_roll" in df.columns
        else np.zeros(len(df), dtype=bool)
    )

    if df.index.tz is not None:
        bjt_hours = df.index.tz_convert("Asia/Shanghai").hour
    else:
        bjt_hours = pd.to_datetime(df["bjt_time"]).dt.hour if "bjt_time" in df else pd.Series(16, index=df.index)
    out["active_session"] = (bjt_hours >= 14) | (bjt_hours <= 4)
    return out


def backtest_tech_1h(
    df_1h: pd.DataFrame,
    cfg: Tech1HConfig,
    lots: int = 1,
    is_split_date: str = "2025-09-01",
    last_6m_date: str = "2026-06-01",
) -> Dict[str, object]:
    """Run causal bar-by-bar simulation strictly net of CBOT slippage + commissions."""
    spec = get_spec(cfg.symbol)
    ind = _compute_indicators(df_1h, cfg)
    n = len(ind)
    warmup = max(cfg.slow_span + 2, 60)

    opens = ind["open"].values
    highs = ind["high"].values
    lows = ind["low"].values
    closes = ind["close"].values
    atrs = ind["atr"].values
    ema_f = ind["ema_fast"].values
    ema_s = ind["ema_slow"].values
    bb_m = ind["bb_mean"].values
    bb_sd = ind["bb_std"].values
    bb_z = ind["bb_z"].values
    ers = ind["er"].values
    pzs = ind["pullback_z"].values
    active_sess = ind["active_session"].values
    clean_diffs = ind["clean_diff"].values

    positions = np.zeros(n, dtype=float)
    stop_levels = np.full(n, np.nan)
    hard_stop_levels = np.full(n, np.nan)
    dyn_stop_levels = np.full(n, np.nan)
    target_levels = np.full(n, np.nan)
    pnl_gross = np.zeros(n, dtype=float)
    costs = np.zeros(n, dtype=float)
    trade_log: List[Dict[str, object]] = []
    entry_events: List[Dict[str, object]] = []
    exit_events: List[Dict[str, object]] = []

    raw_closes = ind["raw_close"].values
    contracts = ind["contract"].values
    is_rolls = ind["is_contract_roll"].values
    has_tz = ind.index.tz is not None

    def _bar_close_info(ts_val) -> Dict[str, str]:
        """Convert Yahoo 1H bar OPEN timestamp to domestic futures software CLOSE timestamp."""
        open_bjt = ts_val.tz_convert("Asia/Shanghai") if has_tz else pd.Timestamp(ts_val)
        close_bjt = open_bjt + pd.Timedelta(hours=1)
        close_raw = close_bjt.strftime("%Y-%m-%d %H:%M")
        close_short = close_bjt.strftime("%m-%d %H:%M")
        bar_span = f"{open_bjt.strftime('%H:%M')}-{close_bjt.strftime('%H:%M')} K线"
        return {
            "close_raw": close_raw,
            "close_short": close_short,
            "close_label": f"{close_raw} BJT ({bar_span})",
            "bar_span": bar_span,
        }

    pos = 0
    entry_idx = -1
    entry_z_val = 0.0
    entry_bjt_raw = ""
    entry_bjt_short = ""
    entry_bjt_label = ""
    entry_raw_px = np.nan
    entry_contract = ""
    roll_cost_accum = 0.0
    roll_notes: List[str] = []
    extreme_px = 0.0
    stop_px = np.nan
    hard_stop_adj = np.nan
    half_rt_cost = 0.5 * spec.round_trip_cost_usd * lots
    roll_fee_unit = round(0.55 * spec.round_trip_cost_usd * lots, 2)
    hard_stop_usd_val = round(cfg.hard_stop_pts * spec.multiplier_usd * lots, 0) if cfg.hard_stop_pts > 0 else 0.0
    hard_stop_32nds_str = _format_pts_32nds(cfg.hard_stop_pts)

    for t in range(warmup, n):
        c = closes[t]
        a = max(atrs[t], spec.tick_size * 4)
        can_enter = bool(active_sess[t]) if cfg.active_bjt_only else True
        held_bars = t - entry_idx if pos != 0 else 0
        new_pos = pos
        exit_type_cn = ""
        exit_reason_cn = ""
        exit_fill_raw_px = float(raw_closes[t])
        hard_stopped_this_bar = False

        # Layer 1 Risk Protection: Intrabar Fixed Exchange Resting Stop-Loss Order
        # Checked BEFORE bar-close PnL so fills strictly match broker resting stop orders
        if (
            pos != 0
            and cfg.mode == "bollinger_meanrev"
            and cfg.hard_stop_pts > 0
            and np.isfinite(hard_stop_adj)
        ):
            breached = (pos == 1 and lows[t] <= hard_stop_adj) or (pos == -1 and highs[t] >= hard_stop_adj)
            if breached:
                prev_c = closes[t - 1]
                is_clean = (not bool(is_rolls[t])) and abs(clean_diffs[t] - (c - prev_c)) < 0.05
                if is_clean:
                    fill_adj = min(opens[t], hard_stop_adj) if pos == 1 else max(opens[t], hard_stop_adj)
                    pnl_gross[t] = pos * (fill_adj - prev_c) * spec.multiplier_usd * lots
                    exit_fill_raw_px = float(raw_closes[t]) + float(fill_adj - c)
                else:
                    pnl_gross[t] = pos * clean_diffs[t] * spec.multiplier_usd * lots
                    exit_fill_raw_px = float(raw_closes[t])
                new_pos = 0
                hard_stopped_this_bar = True
                exit_type_cn = "固定硬止损"
                exit_reason_cn = (
                    f"触发入场固定硬止损单: 盘中触及 {format_price_dual(exit_fill_raw_px, cfg.symbol)} "
                    f"(锁死逆向 {hard_stop_32nds_str} / -${hard_stop_usd_val:.0f} 尾部兜底)"
                )

        if pos != 0 and not hard_stopped_this_bar:
            pnl_gross[t] = pos * clean_diffs[t] * spec.multiplier_usd * lots

        if cfg.mode == "bollinger_meanrev" and not hard_stopped_this_bar:
            z = bb_z[t]
            entry_z = cfg.param_a
            stop_z = cfg.param_b
            exit_z = 0.10
            max_hold = 48

            if pos == 1:
                if z >= -exit_z:
                    new_pos = 0
                    exit_type_cn = "均值回归止盈"
                    exit_reason_cn = f"均值回归达标: BB_Z从 {entry_z_val:+.2f} 回归至 {z:+.2f} (目标 >= {-exit_z:+.2f})"
                elif z <= -stop_z:
                    new_pos = 0
                    exit_type_cn = "极端破位止损"
                    exit_reason_cn = f"动态急杀止损: BB_Z跌至 {z:+.2f} 触及 -{stop_z:.1f}σ 止损线"
                elif held_bars >= max_hold:
                    new_pos = 0
                    exit_type_cn = "时间到期平仓"
                    exit_reason_cn = f"持仓满 {max_hold} 小时时间止损离场 (离场BB_Z={z:+.2f})"
            elif pos == -1:
                if z <= exit_z:
                    new_pos = 0
                    exit_type_cn = "均值回归止盈"
                    exit_reason_cn = f"均值回归达标: BB_Z从 {entry_z_val:+.2f} 回归至 {z:+.2f} (目标 <= {exit_z:+.2f})"
                elif z >= stop_z:
                    new_pos = 0
                    exit_type_cn = "极端破位止损"
                    exit_reason_cn = f"动态急杀止损: BB_Z升至 {z:+.2f} 触及 +{stop_z:.1f}σ 止损线"
                elif held_bars >= max_hold:
                    new_pos = 0
                    exit_type_cn = "时间到期平仓"
                    exit_reason_cn = f"持仓满 {max_hold} 小时时间止损离场 (离场BB_Z={z:+.2f})"

            if new_pos == 0 and pos == 0 and can_enter:
                if -(stop_z - 0.3) < z <= -entry_z:
                    new_pos = 1
                elif entry_z <= z < (stop_z - 0.3):
                    new_pos = -1

        elif cfg.mode != "bollinger_meanrev":
            if pos != 0:
                if pos == 1:
                    extreme_px = max(extreme_px, c)
                    trail = extreme_px - cfg.param_b * a
                    stop_px = max(stop_px, trail) if np.isfinite(stop_px) else trail
                    if c <= stop_px:
                        new_pos = 0
                        exit_type_cn = "ATR跟踪止损"
                        exit_reason_cn = "触发ATR吊灯追踪止损"
                else:
                    extreme_px = min(extreme_px, c)
                    trail = extreme_px + cfg.param_b * a
                    stop_px = min(stop_px, trail) if np.isfinite(stop_px) else trail
                    if c >= stop_px:
                        new_pos = 0
                        exit_type_cn = "ATR跟踪止损"
                        exit_reason_cn = "触发ATR吊灯追踪止损"

            if cfg.mode == "ema_regime":
                if pos == 1 and held_bars >= cfg.min_hold_bars and ema_f[t] < ema_s[t]:
                    new_pos = 0
                    exit_type_cn = "均线死叉平仓"
                    exit_reason_cn = "快线EMA下穿慢线EMA离场"
                elif pos == -1 and held_bars >= cfg.min_hold_bars and ema_f[t] > ema_s[t]:
                    new_pos = 0
                    exit_type_cn = "均线金叉平仓"
                    exit_reason_cn = "快线EMA上穿慢线EMA离场"
                if new_pos == 0 and can_enter and ers[t] >= cfg.param_a:
                    if ema_f[t] > ema_s[t] and c > ema_f[t]:
                        new_pos = 1
                    elif ema_f[t] < ema_s[t] and c < ema_f[t]:
                        new_pos = -1

            elif cfg.mode == "trend_pullback":
                if pos == 1 and held_bars >= cfg.min_hold_bars and (pzs[t] >= 0.4 or ema_f[t] < ema_s[t]):
                    new_pos = 0
                    exit_type_cn = "目标回归/趋势反转"
                    exit_reason_cn = f"Pullback_Z={pzs[t]:+.2f} 或趋势反转平多"
                elif pos == -1 and held_bars >= cfg.min_hold_bars and (pzs[t] <= -0.4 or ema_f[t] > ema_s[t]):
                    new_pos = 0
                    exit_type_cn = "目标回归/趋势反转"
                    exit_reason_cn = f"Pullback_Z={pzs[t]:+.2f} 或趋势反转平空"
                if new_pos == 0 and can_enter:
                    if ema_f[t] > ema_s[t] and pzs[t] <= -cfg.param_a:
                        new_pos = 1
                    elif ema_f[t] < ema_s[t] and pzs[t] >= cfg.param_a:
                        new_pos = -1

        if pos != 0 and new_pos == pos and bool(is_rolls[t]):
            prev_c = str(contracts[t - 1])
            curr_c = str(contracts[t])
            roll_dt = _bar_close_info(ind.index[t])["close_label"]
            costs[t] += roll_fee_unit
            roll_cost_accum += roll_fee_unit
            roll_notes.append(f"{roll_dt} 移仓换月 {prev_c}→{curr_c} (扣展期费${roll_fee_unit:.1f})")
            if entry_events:
                entry_events[-1]["target"] = f"{entry_contract}→{curr_c} (已换月)"

        if new_pos != pos:
            costs[t] += abs(new_pos - pos) * half_rt_cost
            t_bjt = _bar_close_info(ind.index[t])
            if pos != 0:
                c_exit = str(contracts[t])
                net_trade_usd = round(
                    float(pnl_gross[entry_idx + 1 : t + 1].sum() - spec.round_trip_cost_usd * lots - roll_cost_accum), 2
                )
                exit_bjt_raw = t_bjt["close_raw"]
                exit_bjt_label = t_bjt["close_label"]
                target_str = (
                    c_exit
                    if (c_exit == entry_contract or not entry_contract)
                    else f"{entry_contract}→{c_exit} (含换月)"
                )
                full_exit_reason = (exit_reason_cn or "触发系统离场条件") + (
                    f" | {'; '.join(roll_notes)}" if roll_notes else ""
                )
                trade_log.append(
                    {
                        "entry_time": str(ind.index[entry_idx]),
                        "exit_time": str(ind.index[t]),
                        "entry_contract": entry_contract,
                        "exit_contract": c_exit,
                        "rolls": len(roll_notes),
                        "side": "LONG" if pos == 1 else "SHORT",
                        "hold_hours": t - entry_idx,
                        "net_usd": net_trade_usd,
                    }
                )
                exit_events.append(
                    {
                        "strategy_key": "s1",
                        "strategy_label": f"策略一(1H {c_exit})",
                        "target": target_str,
                        "time_bjt": exit_bjt_label,
                        "sort_ts": exit_bjt_raw,
                        "entry_time_bjt": entry_bjt_label,
                        "direction_cn": "平多离场" if pos == 1 else "平空离场",
                        "price_desc": f"{c_exit} {format_price_dual(exit_fill_raw_px, cfg.symbol)}",
                        "hold_desc": f"{t - entry_idx} 小时",
                        "net_usd": net_trade_usd,
                        "exit_type_cn": exit_type_cn or "信号平仓",
                        "reason_cn": full_exit_reason,
                    }
                )
                if entry_events:
                    entry_events[-1]["status_cn"] = "已平仓完结"
            if new_pos != 0:
                c_entry = str(contracts[t])
                entry_idx = t
                entry_z_val = float(bb_z[t])
                entry_bjt_raw = t_bjt["close_raw"]
                entry_bjt_short = t_bjt["close_short"]
                entry_bjt_label = t_bjt["close_label"]
                entry_raw_px = float(raw_closes[t])
                entry_contract = c_entry
                roll_cost_accum = 0.0
                roll_notes = []
                extreme_px = c
                if cfg.mode == "bollinger_meanrev":
                    stop_px = bb_m[t] - cfg.param_b * bb_sd[t] if new_pos == 1 else bb_m[t] + cfg.param_b * bb_sd[t]
                    hard_stop_adj = (c - new_pos * cfg.hard_stop_pts) if cfg.hard_stop_pts > 0 else np.nan
                    hard_stop_entry_raw = (entry_raw_px - new_pos * cfg.hard_stop_pts) if cfg.hard_stop_pts > 0 else np.nan
                    hard_note = (
                        f" | 锁死固定止损挂单 {format_price_dual(hard_stop_entry_raw, cfg.symbol)} (-${hard_stop_usd_val:.0f})"
                        if cfg.hard_stop_pts > 0
                        else ""
                    )
                    entry_reason = (
                        f"72H布林Z={'跌至 ' if new_pos == 1 else '升至 '}{entry_z_val:+.2f} "
                        f"(阈值 ±{cfg.param_a:.1f})，触发{'超跌做多' if new_pos == 1 else '超涨做空'}{hard_note}"
                    )
                else:
                    stop_px = c - cfg.param_b * a if new_pos == 1 else c + cfg.param_b * a
                    hard_stop_adj = np.nan
                    entry_reason = f"{cfg.mode} 信号触发{'做多' if new_pos == 1 else '做空'}"
                entry_events.append(
                    {
                        "strategy_key": "s1",
                        "strategy_label": f"策略一(1H {c_entry})",
                        "target": c_entry,
                        "time_bjt": entry_bjt_label,
                        "time_short_bjt": entry_bjt_short,
                        "sort_ts": entry_bjt_raw,
                        "direction_cn": "建仓做多" if new_pos == 1 else "建仓做空",
                        "price_desc": f"{c_entry} {format_price_dual(entry_raw_px, cfg.symbol)}",
                        "entry_price": round(entry_raw_px, 4),
                        "entry_price_dual": format_price_dual(entry_raw_px, cfg.symbol),
                        "reason_cn": entry_reason,
                        "status_cn": "当前持仓中",
                        "held_days": 0,
                        "held_bars": 0,
                    }
                )
            else:
                entry_contract = ""
                entry_raw_px = np.nan
                roll_cost_accum = 0.0
                roll_notes = []
                stop_px = np.nan
                hard_stop_adj = np.nan

        pos = new_pos
        positions[t] = pos
        if pos != 0:
            if cfg.mode == "bollinger_meanrev":
                dyn_sl = bb_m[t] - cfg.param_b * bb_sd[t] if pos == 1 else bb_m[t] + cfg.param_b * bb_sd[t]
                dyn_stop_levels[t] = dyn_sl
                hard_stop_levels[t] = hard_stop_adj
                stop_levels[t] = hard_stop_adj if np.isfinite(hard_stop_adj) else dyn_sl
                target_levels[t] = bb_m[t]
            else:
                stop_levels[t] = stop_px
                target_levels[t] = c + 2.0 * cfg.param_b * a if pos == 1 else c - 2.0 * cfg.param_b * a

    open_position: Dict[str, object] | None = None
    if pos != 0 and entry_events:
        held_bars_now = (n - 1) - entry_idx
        entry_events[-1]["held_bars"] = held_bars_now
        closed_gross_usd = float(pnl_gross[entry_idx + 1 :].sum())
        hard_stop_live_raw = (
            float(raw_closes[-1]) + float(hard_stop_adj - closes[-1])
            if np.isfinite(hard_stop_adj)
            else None
        )
        open_position = {
            "entry_idx": entry_idx,
            "entry_contract": entry_contract,
            "entry_time_bjt": entry_bjt_label,
            "entry_time_short": entry_bjt_short,
            "entry_price": round(float(entry_raw_px), 4),
            "entry_price_dual": format_price_dual(float(entry_raw_px), cfg.symbol),
            "held_bars": held_bars_now,
            "lots": lots,
            "closed_gross_usd": round(closed_gross_usd, 2),
            "roll_cost_accum": round(roll_cost_accum, 2),
            "rt_cost_usd": round(spec.round_trip_cost_usd * lots, 2),
            "hard_stop_price": round(hard_stop_live_raw, 4) if hard_stop_live_raw is not None else None,
            "hard_stop_price_dual": format_price_dual(hard_stop_live_raw, cfg.symbol) if hard_stop_live_raw is not None else "",
            "hard_stop_pts": cfg.hard_stop_pts,
            "hard_stop_usd": int(hard_stop_usd_val) if hard_stop_usd_val > 0 else 0,
            "hard_stop_32nds": hard_stop_32nds_str,
        }

    net_pnl = pnl_gross - costs
    res_df = pd.DataFrame(
        {
            "close": closes,
            "raw_close": ind["raw_close"].values,
            "atr": atrs,
            "ema_fast": ema_f,
            "ema_slow": ema_s,
            "bb_mean": bb_m,
            "bb_upper": ind["bb_upper"].values,
            "bb_lower": ind["bb_lower"].values,
            "bb_z": bb_z,
            "er": ers,
            "pullback_z": pzs,
            "position": positions,
            "stop_level": stop_levels,
            "hard_stop_level": hard_stop_levels,
            "dyn_stop_level": dyn_stop_levels,
            "target_level": target_levels,
            "pnl_gross": pnl_gross,
            "cost": costs,
            "net_pnl": net_pnl,
        },
        index=ind.index,
    )
    res_df["cum_net_usd"] = res_df["net_pnl"].cumsum()

    def _metrics(sub_df: pd.DataFrame, sub_trades: List[Dict[str, object]]) -> Dict[str, object]:
        d_pnl = sub_df["net_pnl"].resample("1D").sum()
        active_days = sub_df["net_pnl"].resample("1D").count()
        d_pnl = d_pnl[active_days > 0]
        tot_usd = float(sub_df["net_pnl"].sum())
        mean_d = float(d_pnl.mean()) if len(d_pnl) > 5 else 0.0
        std_d = float(d_pnl.std(ddof=1)) if len(d_pnl) > 5 else 1.0
        sharpe = (mean_d / std_d) * np.sqrt(252.0) if std_d > 1e-9 else 0.0
        eq = sub_df["net_pnl"].cumsum()
        max_dd = float((eq - eq.cummax()).min())
        wins = [tr for tr in sub_trades if tr["net_usd"] > 0]
        win_rate = len(wins) / len(sub_trades) if sub_trades else 0.0
        months = max(1.0, (sub_df.index[-1] - sub_df.index[0]).days / 30.44)
        avg_hold = float(np.mean([tr["hold_hours"] for tr in sub_trades])) if sub_trades else 0.0
        return {
            "net_usd": round(tot_usd, 2),
            "return_on_margin_pct": round(100.0 * tot_usd / (spec.initial_margin_est_usd * lots), 2),
            "sharpe": round(float(sharpe), 2),
            "max_dd_usd": round(max_dd, 2),
            "trades": len(sub_trades),
            "trades_per_month": round(len(sub_trades) / months, 1),
            "win_rate_pct": round(100.0 * win_rate, 1),
            "avg_hold_hours": round(avg_hold, 1),
        }

    split_ts = pd.Timestamp(is_split_date, tz="UTC") if res_df.index.tz is not None else pd.Timestamp(is_split_date)
    last6_ts = pd.Timestamp(last_6m_date, tz="UTC") if res_df.index.tz is not None else pd.Timestamp(last_6m_date)

    df_active = res_df.iloc[warmup:]
    df_is = df_active[df_active.index < split_ts]
    df_oos = df_active[df_active.index >= split_ts]
    df_6m = df_active[df_active.index >= last6_ts]

    trades_is = [tr for tr in trade_log if pd.Timestamp(tr["exit_time"]) < split_ts]
    trades_oos = [tr for tr in trade_log if pd.Timestamp(tr["exit_time"]) >= split_ts]
    trades_6m = [tr for tr in trade_log if pd.Timestamp(tr["exit_time"]) >= last6_ts]

    return {
        "config": cfg,
        "spec": spec,
        "df": res_df,
        "trades": trade_log,
        "entry_events": entry_events,
        "exit_events": exit_events,
        "open_position": open_position,
        "live_quote_price": df_1h.attrs.get("live_quote_price"),
        "live_quote_time_bjt": df_1h.attrs.get("live_quote_time_bjt", ""),
        "metrics_all": _metrics(df_active, trade_log),
        "metrics_is": _metrics(df_is, trades_is) if len(df_is) > 50 else {},
        "metrics_oos": _metrics(df_oos, trades_oos) if len(df_oos) > 50 else {},
        "metrics_6m": _metrics(df_6m, trades_6m) if len(df_6m) > 50 else {},
    }


def select_best_tech_1h(
    hourly_futures: Dict[str, pd.DataFrame], lots: int = 1, prefer_symbol: str = "TN"
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """Compare all candidate 1H technical strategies and pin the configured production symbol."""
    all_runs = [
        backtest_tech_1h(hourly_futures[cfg.symbol], cfg, lots=lots)
        for cfg in DEFAULT_CANDIDATES
        if cfg.symbol in hourly_futures
    ]

    def _score(run: Dict[str, object]) -> float:
        m_is = run["metrics_is"].get("sharpe", -5.0)
        m_oos = run["metrics_oos"].get("sharpe", -5.0)
        m_6m = run["metrics_6m"].get("sharpe", -5.0)
        return 0.35 * m_is + 0.45 * m_oos + 0.20 * m_6m

    ranked = sorted(all_runs, key=_score, reverse=True)
    pref = prefer_symbol.upper()
    pinned = [r for r in ranked if r["config"].symbol == pref and r["config"].mode == "bollinger_meanrev"]
    return (pinned[0] if pinned else ranked[0]), ranked


def extract_live_tech_1h_signal(bt_result: Dict[str, object]) -> Dict[str, object]:
    """Extract actionable latest 1H signal on the active March 2027 (H27) contract."""
    cfg: Tech1HConfig = bt_result["config"]
    spec = bt_result["spec"]
    df: pd.DataFrame = bt_result["df"]
    last = df.iloc[-1]
    prev = df.iloc[-2]
    pos = int(last["position"])
    prev_pos = int(prev["position"])
    raw_px = float(last["raw_close"])
    atr = float(last["atr"])
    offset = raw_px - float(last["close"])

    hard_stop_live = None
    hard_stop_live_dual = ""
    hard_stop_usd = int(round(cfg.hard_stop_pts * spec.multiplier_usd)) if cfg.hard_stop_pts > 0 else 0
    hard_stop_32nds = _format_pts_32nds(cfg.hard_stop_pts)
    dyn_sl_live = np.nan

    if cfg.mode == "bollinger_meanrev":
        bb_mean_live = float(last["bb_mean"]) + offset
        bb_std = max((float(last["bb_upper"]) - float(last["bb_mean"])) / cfg.param_a, spec.tick_size)
        dyn_sl_live = (
            float(last["dyn_stop_level"]) + offset
            if "dyn_stop_level" in df.columns and np.isfinite(last["dyn_stop_level"])
            else (bb_mean_live - cfg.param_b * bb_std if pos >= 0 else bb_mean_live + cfg.param_b * bb_std)
        )
        if pos != 0 and cfg.hard_stop_pts > 0 and "hard_stop_level" in df.columns and np.isfinite(last["hard_stop_level"]):
            hard_stop_live = float(last["hard_stop_level"]) + offset
            hard_stop_live_dual = format_price_dual(hard_stop_live, cfg.symbol)
            sl_live = hard_stop_live
        else:
            sl_live = (
                float(last["stop_level"]) + offset
                if np.isfinite(last["stop_level"])
                else dyn_sl_live
            )
        tp_live = float(last["target_level"]) + offset if np.isfinite(last["target_level"]) else bb_mean_live
        hard_rule_txt = f", 入场固定硬止损±{hard_stop_32nds}/-${hard_stop_usd}" if cfg.hard_stop_pts > 0 else ""
        reason_cn = (
            f"模型={cfg.name} | {cfg.slow_span}H均线={bb_mean_live:.4f} | "
            f"当前BB_Z={last['bb_z']:+.2f} (入场±{cfg.param_a:.1f}, 动态急杀止损±{cfg.param_b:.1f}σ{hard_rule_txt}, 上限48h) | 1H ATR={atr:.4f}"
        )
    else:
        sl_live = (
            float(last["stop_level"]) + offset
            if np.isfinite(last["stop_level"])
            else (raw_px - cfg.param_b * atr if pos >= 0 else raw_px + cfg.param_b * atr)
        )
        dyn_sl_live = sl_live
        tp_live = (
            float(last["target_level"]) + offset
            if np.isfinite(last["target_level"])
            else (raw_px + 2.0 * cfg.param_b * atr if pos >= 0 else raw_px - 2.0 * cfg.param_b * atr)
        )
        reason_cn = (
            f"模型={cfg.name} | EMA24={last['ema_fast']:.4f} vs EMA{cfg.slow_span}={last['ema_slow']:.4f} | "
            f"趋势效率ER={last['er']:.2f} | 1H ATR={atr:.4f}"
        )

    just_exited = (prev_pos != 0 and pos == 0)
    last_exit = bt_result.get("exit_events", [])[-1] if bt_result.get("exit_events") else None
    last_entry = bt_result.get("entry_events", [])[-1] if bt_result.get("entry_events") else None

    if pos == 1:
        action_cn = "做多 (超跌均值回归多单)" if prev_pos != 1 else "持有做多 (回归目标均线)"
        sig = "LONG"
        badge_class = "LONG"
    elif pos == -1:
        action_cn = "做空 (超涨均值回归空单)" if prev_pos != -1 else "持有做空 (回归目标均线)"
        sig = "SHORT"
        badge_class = "SHORT"
    else:
        sig = "FLAT"
        if just_exited and last_exit:
            badge_class = "EXIT_ALERT"
            action_cn = f"🚨 平仓离场 ({last_exit['exit_type_cn']}): 请平掉 {spec.active_contract} 原{'多' if prev_pos == 1 else '空'}单"
        else:
            badge_class = "FLAT"
            action_cn = f"空仓观望 (等待 |BB_Z| >= {cfg.param_a:.1f} 触发)"

    open_pos = bt_result.get("open_position")
    live_mark_raw = bt_result.get("live_quote_price")
    mark_px = float(live_mark_raw) if (live_mark_raw is not None and np.isfinite(float(live_mark_raw))) else raw_px
    mark_time_bjt = str(bt_result.get("live_quote_time_bjt") or "")
    mark_px_dual = format_price_dual(mark_px, cfg.symbol)

    entry_time_bjt = ""
    entry_time_short = ""
    entry_price = None
    entry_price_dual = ""
    held_hours = 0
    unrealized_gross_usd = None
    unrealized_net_usd = None

    if pos != 0 and open_pos:
        entry_time_bjt = str(open_pos["entry_time_bjt"])
        entry_time_short = str(open_pos["entry_time_short"])
        entry_price = float(open_pos["entry_price"])
        entry_price_dual = str(open_pos["entry_price_dual"])
        held_hours = int(open_pos["held_bars"])
        lots_open = int(open_pos.get("lots", 1))
        intraday_delta = pos * (mark_px - raw_px) * spec.multiplier_usd * lots_open
        unrealized_gross_usd = round(float(open_pos["closed_gross_usd"]) + intraday_delta, 2)
        unrealized_net_usd = round(
            unrealized_gross_usd - float(open_pos["rt_cost_usd"]) - float(open_pos["roll_cost_accum"]), 2
        )
        pnl_word = "浮盈" if unrealized_gross_usd >= 0 else "浮亏"
        pnl_disp = f"{pnl_word} {unrealized_gross_usd:+.1f} USD (扣费净 {unrealized_net_usd:+.1f} USD)"
        hard_stop_tag = (
            f" | 中信固定硬止损挂单: {hard_stop_live_dual} (锁死-{hard_stop_32nds}/-${hard_stop_usd})"
            if hard_stop_live_dual
            else ""
        )
        lifecycle_cn = (
            f"首次触发: {entry_time_bjt} @ {open_pos['entry_contract']} {entry_price_dual} "
            f"(已持仓 {held_hours}h / 上限48h | 最新{pnl_disp}{hard_stop_tag})"
        )
        abs_z = abs(float(last["bb_z"]))
        if abs_z >= 1.5:
            catchup_advice_cn = "✅ 仍处有效偏离区(|BB_Z|>=1.5)，早起未建仓者可轻仓补入"
        elif abs_z >= 0.8:
            catchup_advice_cn = "⚠️ 已回归过半(0.8<=|BB_Z|<1.5)，新仓盈亏比不足不追（原仓继续持有）"
        else:
            catchup_advice_cn = "⛔ 已接近均线止盈区(|BB_Z|<0.8)，严禁追单（原仓等待平仓信号）"
    else:
        lifecycle_cn = (
            f"最近平仓: {last_exit['time_bjt']} | {last_exit['exit_type_cn']} ({last_exit['net_usd']:+.1f} USD)"
            if last_exit
            else "近期暂无已完结交易"
        )
        catchup_advice_cn = (
            f"🚨 刚刚触发平仓: {last_exit['reason_cn']}"
            if (just_exited and last_exit)
            else f"当前空仓待命，等待 |BB_Z| >= {cfg.param_a:.1f} 触发新信号"
        )

    last_open_bjt = (
        df.index[-1].tz_convert("Asia/Shanghai")
        if df.index.tz is not None
        else pd.Timestamp(df.index[-1])
    )
    last_close_bjt = last_open_bjt + pd.Timedelta(hours=1)
    bar_span = f"{last_open_bjt.strftime('%H:%M')}-{last_close_bjt.strftime('%H:%M')} K线"
    bar_bjt = f"{last_close_bjt.strftime('%Y-%m-%d %H:%M')} BJT ({bar_span})"
    if mark_time_bjt:
        bar_bjt += f" · 最新价 {mark_time_bjt[-5:]} BJT"

    return {
        "strategy_name": cfg.name,
        "contract": spec.active_contract,
        "symbol": cfg.symbol,
        "bar_time_bjt": bar_bjt,
        "signal": sig,
        "badge_class": badge_class,
        "just_exited": just_exited,
        "position": pos,
        "action_cn": action_cn,
        "price": round(mark_px, 4),
        "price_32nds": decimal_to_cbots_32nds(mark_px, cfg.symbol),
        "price_dual": mark_px_dual,
        "closed_bar_price": round(raw_px, 4),
        "closed_bar_price_dual": format_price_dual(raw_px, cfg.symbol),
        "mark_time_bjt": mark_time_bjt,
        "entry_time_bjt": entry_time_bjt,
        "entry_time_short": entry_time_short,
        "entry_price": entry_price,
        "entry_price_dual": entry_price_dual,
        "held_hours": held_hours,
        "unrealized_gross_usd": unrealized_gross_usd,
        "unrealized_net_usd": unrealized_net_usd,
        "stop_loss": round(sl_live, 4),
        "stop_loss_dual": format_price_dual(sl_live, cfg.symbol),
        "hard_stop_loss": round(hard_stop_live, 4) if hard_stop_live is not None else None,
        "hard_stop_loss_dual": hard_stop_live_dual,
        "hard_stop_usd": hard_stop_usd,
        "hard_stop_32nds": hard_stop_32nds,
        "dynamic_stop_loss": round(float(dyn_sl_live), 4) if np.isfinite(dyn_sl_live) else round(sl_live, 4),
        "dynamic_stop_loss_dual": format_price_dual(float(dyn_sl_live), cfg.symbol) if np.isfinite(dyn_sl_live) else format_price_dual(sl_live, cfg.symbol),
        "take_profit": round(tp_live, 4),
        "take_profit_dual": format_price_dual(tp_live, cfg.symbol),
        "bb_z": round(float(last["bb_z"]), 2),
        "atr_pts": round(atr, 4),
        "reason_cn": reason_cn,
        "lifecycle_cn": lifecycle_cn,
        "catchup_advice_cn": catchup_advice_cn,
        "last_exit_reason": last_exit["reason_cn"] if last_exit else "",
        "recent_entries": list(bt_result.get("entry_events", [])[-5:][::-1]),
        "recent_exits": list(bt_result.get("exit_events", [])[-5:][::-1]),
    }
