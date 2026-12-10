"""Strategy 2: DV01-Neutral Cross-Tenor Yield Curve Spread + Event Study Engine.

Evaluates small-lot integer CBOT curve spreads on March 2027 (H27) contracts:
- NOB (10s30s): 2 ZNH27 vs 1 ZBH27  (only 3 contracts total!)
- FITE (5s10s): 3 ZFH27 vs 2 ZNH27 (5 contracts total) & 2 ZFH27 vs 1 ZNH27 (3 contracts)
- TUT (2s10s):  2 ZTH27 vs 1 ZNH27 (3 contracts total)

Provides:
1. Empirical DV01 verification from official Treasury.gov yields & futures daily price moves.
2. Ornstein-Uhlenbeck AR(1) half-life estimation.
3. Non-overlapping Event Study across extreme Z-score thresholds (|Z| >= 1.5, 2.0, 2.5):
   post-event trajectory with 95% CI, t-stats, win rates at T+3/T+5/T+10, empirical
   time-to-reversion distribution (median, mean, 75th percentile days), and MAE.
4. Full 2-leg net-of-cost backtest (IS vs OOS 2025-2026 vs Last 6M).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy import stats

from src.contracts import decimal_to_cbots_32nds, format_price_dual, get_active_contract, get_spec, ny_date_to_bjt_settle


@dataclass(frozen=True)
class CurvePairSpec:
    pair_id: str
    label_cn: str
    short_leg: str       # Front/belly leg (e.g. ZF, ZN, ZT)
    short_lots: int
    long_leg: str        # Back/long-end leg (e.g. ZN, ZB)
    long_lots: int
    cash_spread_col: str # Matching Treasury.gov bps column


CURVE_PAIRS: List[CurvePairSpec] = [
    CurvePairSpec(
        pair_id="NOB_10s30s",
        label_cn="10s30s NOB曲线 (2 ZN : 1 ZB)",
        short_leg="ZN",
        short_lots=2,
        long_leg="ZB",
        long_lots=1,
        cash_spread_col="spread_10s30s_bps",
    ),
    CurvePairSpec(
        pair_id="FITE_5s10s",
        label_cn="5s10s FITE曲线 (3 ZF : 2 ZN)",
        short_leg="ZF",
        short_lots=3,
        long_leg="ZN",
        long_lots=2,
        cash_spread_col="spread_5s10s_bps",
    ),
    CurvePairSpec(
        pair_id="TUT_2s10s",
        label_cn="2s10s TUT曲线 (2 ZT : 1 ZN)",
        short_leg="ZT",
        short_lots=2,
        long_leg="ZN",
        long_lots=1,
        cash_spread_col="spread_2s10s_bps",
    ),
]


def estimate_empirical_dv01(
    daily_futures: Dict[str, pd.DataFrame],
    treasury_gov: pd.DataFrame,
) -> pd.DataFrame:
    """Estimate empirical USD DV01 per contract (USD per 1bp yield change) over the past 252 days."""
    yield_cols = {"ZT": "nom_2y", "ZF": "nom_5y", "ZN": "nom_10y", "ZB": "nom_30y"}
    rows = []
    for sym in ["ZT", "ZF", "ZN", "ZB"]:
        spec = get_spec(sym)
        df_f = daily_futures[sym]
        y_col = yield_cols[sym]
        joined = pd.DataFrame({"px_chg": df_f["clean_diff"]}).join(
            treasury_gov[[y_col]].rename(columns={y_col: "yld"}), how="inner"
        )
        joined["dy_bps"] = joined["yld"].diff() * 100.0
        recent = joined.dropna().tail(252)
        # Regress price change on -dy_bps to get empirical DV01 in points per bp
        slope, _, r_val, _, _ = stats.linregress(-recent["dy_bps"], recent["px_chg"])
        dv01_usd = float(slope * spec.multiplier_usd)
        rows.append(
            {
                "symbol": sym,
                "active_contract": spec.active_contract,
                "multiplier_usd": spec.multiplier_usd,
                "empirical_dv01_usd_per_bp": round(dv01_usd, 2),
                "yield_r2": round(float(r_val**2), 3),
                "round_trip_cost_usd": spec.round_trip_cost_usd,
            }
        )
    return pd.DataFrame(rows)


def build_futures_spread_series(
    daily_futures: Dict[str, pd.DataFrame],
    pair: CurvePairSpec,
    lookback_z: int = 20,
) -> pd.DataFrame:
    """Build DV01-matched integer spread valuation in USD and causal rolling Z-score.

    Spread definition (Steepener value in USD):
      Steepener = +short_lots * (short_leg_px * mult) - long_lots * (long_leg_px * mult)
    When yield curve steepens (short yield falls / long yield rises), short_leg outperforms long_leg,
    so Steepener USD increases!
    """
    s1 = get_spec(pair.short_leg)
    s2 = get_spec(pair.long_leg)
    df1_src = daily_futures[pair.short_leg].copy()
    df2_src = daily_futures[pair.long_leg].copy()
    if "contract" not in df1_src.columns:
        df1_src["contract"] = [get_active_contract(pair.short_leg, ts) for ts in df1_src.index]
    if "is_contract_roll" not in df1_src.columns:
        df1_src["is_contract_roll"] = False
    if "contract" not in df2_src.columns:
        df2_src["contract"] = [get_active_contract(pair.long_leg, ts) for ts in df2_src.index]
    if "is_contract_roll" not in df2_src.columns:
        df2_src["is_contract_roll"] = False

    df1 = df1_src[["adj_close", "raw_close", "clean_diff", "contract", "is_contract_roll"]].rename(
        columns={"adj_close": "px1", "raw_close": "raw1", "clean_diff": "diff1", "contract": "c1", "is_contract_roll": "roll1"}
    )
    df2 = df2_src[["adj_close", "raw_close", "clean_diff", "contract", "is_contract_roll"]].rename(
        columns={"adj_close": "px2", "raw_close": "raw2", "clean_diff": "diff2", "contract": "c2", "is_contract_roll": "roll2"}
    )
    merged = df1.join(df2, how="inner").dropna()
    merged["is_contract_roll"] = merged["roll1"].astype(bool) | merged["roll2"].astype(bool)

    # Portfolio value of 1 Steepener unit (+short_lots*leg1 - long_lots*leg2)
    merged["spread_usd"] = (
        pair.short_lots * merged["px1"] * s1.multiplier_usd
        - pair.long_lots * merged["px2"] * s2.multiplier_usd
    )
    merged["steepener_diff_usd"] = (
        pair.short_lots * merged["diff1"] * s1.multiplier_usd
        - pair.long_lots * merged["diff2"] * s2.multiplier_usd
    )

    # Strictly causal rolling mean/std shifted by 1 so Z_t uses only history <= t-1
    roll_mean = merged["spread_usd"].rolling(lookback_z, min_periods=max(10, lookback_z // 2)).mean().shift(1)
    roll_std = merged["spread_usd"].rolling(lookback_z, min_periods=max(10, lookback_z // 2)).std(ddof=1).shift(1)
    merged["roll_mean"] = roll_mean
    merged["roll_std"] = roll_std
    merged["zscore"] = (merged["spread_usd"] - roll_mean) / roll_std.replace(0, np.nan)
    return merged.dropna(subset=["zscore"])


def compute_ou_half_life(series: pd.Series) -> float:
    """Estimate Ornstein-Uhlenbeck mean-reversion half-life in periods via AR(1) on demeaned spread."""
    s = series.dropna().values
    if len(s) < 30:
        return float("nan")
    y = np.diff(s)
    x = s[:-1] - np.mean(s[:-1])
    slope, _, _, _, _ = stats.linregress(x, y)
    # y_t = lambda * (x_{t-1} - mu) => AR(1) rho = 1 + slope
    if slope >= -1e-6:
        return 999.0
    rho = max(1e-4, 1.0 + slope)
    return float(-np.log(2.0) / np.log(rho))


def run_curve_event_study(
    spread_series: pd.Series,
    zscore_series: pd.Series,
    thresholds: Tuple[float, ...] = (1.5, 2.0, 2.5),
    pre_window: int = 5,
    post_window: int = 15,
    reset_z: float = 0.5,
) -> Dict[str, object]:
    """Perform non-overlapping Event Study around extreme curve spread Z-scores.

    For each event t0 where |Z_{t0}| >= threshold (after prior event reset below reset_z):
    - Direction is contrarian mean-reversion: dir = -sign(Z_{t0})
      (if spread Z > +thresh, we short the spread; profit = -(S_{t+k} - S_{t0}))
    - Records aligned reversion trajectory for k in [-pre_window, +post_window]
    - Measures exact empirical days to revert to:
      * halfway (|Z| <= 0.5*|Z_0| or sign flip)
      * zone (|Z| <= 0.5)
      * full mean (sign flip / Z crosses 0)
    - Measures Maximum Adverse Excursion (MAE) during [t0, t0 + post_window].
    """
    df = pd.DataFrame({"S": spread_series, "Z": zscore_series}).dropna()
    S = df["S"].values
    Z = df["Z"].values
    dates = df.index
    n = len(df)

    summary_rows: List[Dict[str, object]] = []
    trajectories: Dict[float, pd.DataFrame] = {}
    reversion_distributions: Dict[float, List[int]] = {}

    for thresh in thresholds:
        event_indices: List[int] = []
        ready = True
        for i in range(pre_window, n - post_window):
            if not ready:
                if abs(Z[i]) <= reset_z:
                    ready = True
                continue
            if abs(Z[i]) >= thresh:
                event_indices.append(i)
                ready = False

        if len(event_indices) < 3:
            summary_rows.append(
                {
                    "threshold": thresh,
                    "n_events": len(event_indices),
                    "win_rate_t3_pct": np.nan,
                    "win_rate_t5_pct": np.nan,
                    "win_rate_t10_pct": np.nan,
                    "mean_rev_t5": np.nan,
                    "p_value_t5": np.nan,
                    "median_days_to_half": np.nan,
                    "mean_days_to_half": np.nan,
                    "p75_days_to_half": np.nan,
                    "median_days_to_zone": np.nan,
                    "mean_mae": np.nan,
                }
            )
            continue

        k_grid = np.arange(-pre_window, post_window + 1)
        rev_paths = np.zeros((len(event_indices), len(k_grid)))
        z_signed_paths = np.zeros((len(event_indices), len(k_grid)))

        days_to_half: List[int] = []
        days_to_zone: List[int] = []
        maes: List[float] = []

        for idx_num, t0 in enumerate(event_indices):
            z0 = Z[t0]
            s0 = S[t0]
            contrarian_sign = -1.0 if z0 > 0 else 1.0  # Profitable direction

            # Path of spread change from t0 in profitable direction
            window_s = S[t0 - pre_window : t0 + post_window + 1]
            window_z = Z[t0 - pre_window : t0 + post_window + 1]
            rev_paths[idx_num, :] = contrarian_sign * (window_s - s0)
            z_signed_paths[idx_num, :] = (1.0 if z0 > 0 else -1.0) * window_z

            # Time to reversion metrics (looking forward up to +25 days if available)
            fwd_end = min(n, t0 + 26)
            fwd_z = Z[t0 + 1 : fwd_end]
            fwd_s = S[t0 + 1 : fwd_end]

            # Halfway reversion: |Z| <= 0.5*|Z0| or crossed zero
            half_hit = None
            zone_hit = None
            for d_idx, zv in enumerate(fwd_z, start=1):
                if half_hit is None and ((z0 > 0 and zv <= 0.5 * z0) or (z0 < 0 and zv >= 0.5 * z0)):
                    half_hit = d_idx
                if zone_hit is None and abs(zv) <= 0.5:
                    zone_hit = d_idx
            days_to_half.append(half_hit if half_hit is not None else 25)
            days_to_zone.append(zone_hit if zone_hit is not None else 25)

            # MAE in profitable units over [t0+1, t0+post_window]
            post_pnl = contrarian_sign * (S[t0 + 1 : t0 + post_window + 1] - s0)
            maes.append(float(min(0.0, np.min(post_pnl))))

        # Trajectory stats
        mean_rev = rev_paths.mean(axis=0)
        se_rev = rev_paths.std(axis=0, ddof=1) / np.sqrt(len(event_indices))
        mean_z = z_signed_paths.mean(axis=0)
        se_z = z_signed_paths.std(axis=0, ddof=1) / np.sqrt(len(event_indices))

        traj_df = pd.DataFrame(
            {
                "k": k_grid,
                "mean_reversion_pnl": mean_rev,
                "ci95_low": mean_rev - 1.96 * se_rev,
                "ci95_high": mean_rev + 1.96 * se_rev,
                "mean_abs_z": mean_z,
                "z_ci95_low": mean_z - 1.96 * se_z,
                "z_ci95_high": mean_z + 1.96 * se_z,
            }
        )
        trajectories[thresh] = traj_df
        reversion_distributions[thresh] = days_to_half

        idx_t3 = pre_window + 3
        idx_t5 = pre_window + 5
        idx_t10 = pre_window + 10
        t5_vals = rev_paths[:, idx_t5]
        t_stat, p_val = stats.ttest_1samp(t5_vals, 0.0, alternative="greater")

        summary_rows.append(
            {
                "threshold": thresh,
                "n_events": len(event_indices),
                "win_rate_t3_pct": round(100.0 * float(np.mean(rev_paths[:, idx_t3] > 0)), 1),
                "win_rate_t5_pct": round(100.0 * float(np.mean(t5_vals > 0)), 1),
                "win_rate_t10_pct": round(100.0 * float(np.mean(rev_paths[:, idx_t10] > 0)), 1),
                "mean_rev_t5": round(float(np.mean(t5_vals)), 2),
                "t_stat_t5": round(float(t_stat), 2),
                "p_value_t5": round(float(p_val), 4),
                "median_days_to_half": float(np.median(days_to_half)),
                "mean_days_to_half": round(float(np.mean(days_to_half)), 2),
                "p75_days_to_half": float(np.percentile(days_to_half, 75)),
                "median_days_to_zone": float(np.median(days_to_zone)),
                "mean_mae": round(float(np.mean(maes)), 2),
                "event_dates": [str(dates[i])[:10] for i in event_indices],
            }
        )

    return {
        "summary_df": pd.DataFrame(summary_rows),
        "trajectories": trajectories,
        "reversion_distributions": reversion_distributions,
        "ou_half_life": round(compute_ou_half_life(df["S"] - df["S"].rolling(20).mean()), 2),
    }


def backtest_curve_spread(
    daily_futures: Dict[str, pd.DataFrame],
    pair: CurvePairSpec,
    lookback_z: int = 20,
    entry_z: float = 1.6,
    exit_z: float = 0.25,
    stop_z: float = 3.2,
    max_hold_days: int = 10,
    is_split_date: str = "2025-01-01",
    last_6m_date: str = "2026-06-01",
) -> Dict[str, object]:
    """Backtest tradable 2-leg DV01-neutral futures spread strictly net of 2-leg costs."""
    df = build_futures_spread_series(daily_futures, pair, lookback_z=lookback_z)
    s1 = get_spec(pair.short_leg)
    s2 = get_spec(pair.long_leg)

    # Full 2-leg round-trip cost (all contracts on both legs)
    rt_cost_total = pair.short_lots * s1.round_trip_cost_usd + pair.long_lots * s2.round_trip_cost_usd
    half_rt_cost = 0.5 * rt_cost_total
    margin_est = 0.65 * (
        pair.short_lots * s1.initial_margin_est_usd + pair.long_lots * s2.initial_margin_est_usd
    )  # Approximate CME inter-commodity margin credit (~35% offset)

    n = len(df)
    z_vals = df["zscore"].values
    diff_usd = df["steepener_diff_usd"].values
    raw1_vals = df["raw1"].values
    raw2_vals = df["raw2"].values
    c1_vals = df["c1"].values
    c2_vals = df["c2"].values
    is_rolls = df["is_contract_roll"].values

    pos_arr = np.zeros(n, dtype=float)  # +1 = Steepener (+short_leg -long_leg), -1 = Flattener
    pnl_gross = np.zeros(n, dtype=float)
    costs = np.zeros(n, dtype=float)
    trade_log: List[Dict[str, object]] = []
    entry_events: List[Dict[str, object]] = []
    exit_events: List[Dict[str, object]] = []

    now_bjt = datetime.now(ZoneInfo("Asia/Shanghai"))
    pos = 0
    entry_idx = -1
    entry_z_val = 0.0
    entry_date_str = ""
    entry_bjt_short = ""
    entry_c1 = ""
    entry_c2 = ""
    roll_cost_accum = 0.0
    roll_notes: List[str] = []
    roll_fee_spread = round(0.55 * rt_cost_total, 2)

    for t in range(1, n):
        if pos != 0:
            pnl_gross[t] = pos * diff_usd[t]

        z = z_vals[t]
        held = t - entry_idx if pos != 0 else 0
        new_pos = pos
        exit_type_cn = ""
        exit_reason_cn = ""

        if pos == 1:  # Long steepener (entered at Z <= -entry_z)
            if z >= -exit_z:
                new_pos = 0
                exit_type_cn = "均值回归止盈"
                exit_reason_cn = f"价差回归达标: Z从 {entry_z_val:+.2f} 回升至 {z:+.2f} (目标 >= {-exit_z:+.2f})"
            elif z <= -stop_z:
                new_pos = 0
                exit_type_cn = "极值走阔止损"
                exit_reason_cn = f"曲线止损离场: Z继续恶化跌破 -{stop_z:.2f} (当前 {z:+.2f})"
            elif held >= max_hold_days:
                new_pos = 0
                exit_type_cn = "时间到期平仓"
                exit_reason_cn = f"持仓满 {max_hold_days} 个交易日时间止损离场 (离场Z={z:+.2f})"
        elif pos == -1:  # Short steepener / Flattener (entered at Z >= +entry_z)
            if z <= exit_z:
                new_pos = 0
                exit_type_cn = "均值回归止盈"
                exit_reason_cn = f"价差回归达标: Z从 {entry_z_val:+.2f} 回落至 {z:+.2f} (目标 <= {exit_z:+.2f})"
            elif z >= stop_z:
                new_pos = 0
                exit_type_cn = "极值走阔止损"
                exit_reason_cn = f"曲线止损离场: Z继续走高突破 +{stop_z:.2f} (当前 {z:+.2f})"
            elif held >= max_hold_days:
                new_pos = 0
                exit_type_cn = "时间到期平仓"
                exit_reason_cn = f"持仓满 {max_hold_days} 个交易日时间止损离场 (离场Z={z:+.2f})"

        if new_pos == 0 and pos == 0:
            if -stop_z < z <= -entry_z:
                new_pos = 1
            elif entry_z <= z < stop_z:
                new_pos = -1

        if pos != 0 and new_pos == pos and bool(is_rolls[t]):
            r_info = ny_date_to_bjt_settle(df.index[t])
            costs[t] += roll_fee_spread
            roll_cost_accum += roll_fee_spread
            roll_notes.append(
                f"{r_info['short_bjt']} [美东{str(df.index[t])[5:10]}] 双腿展期换月 {c1_vals[t - 1]}/{c2_vals[t - 1]}→{c1_vals[t]}/{c2_vals[t]} (扣展期费${roll_fee_spread:.1f})"
            )
            if entry_events:
                entry_events[-1]["target"] = (
                    f"{pair.short_lots} {entry_c1}→{c1_vals[t]} : {pair.long_lots} {entry_c2}→{c2_vals[t]} (已换月)"
                )

        if new_pos != pos:
            costs[t] += abs(new_pos - pos) * half_rt_cost
            date_str = str(df.index[t])[:10]
            t_info = ny_date_to_bjt_settle(df.index[t], now_bjt=now_bjt)
            c1_t, c2_t = str(c1_vals[t]), str(c2_vals[t])
            px_desc = (
                f"{c1_t} {format_price_dual(float(raw1_vals[t]), pair.short_leg)} / "
                f"{c2_t} {format_price_dual(float(raw2_vals[t]), pair.long_leg)}"
            )
            if pos != 0:
                net_trade_usd = round(float(pnl_gross[entry_idx + 1 : t + 1].sum() - rt_cost_total - roll_cost_accum), 2)
                rolled = bool(entry_c1 and (c1_t != entry_c1 or c2_t != entry_c2))
                exit_target = (
                    f"{pair.short_lots} {entry_c1}→{c1_t} : {pair.long_lots} {entry_c2}→{c2_t} (含换月)"
                    if rolled
                    else f"{pair.short_lots} {c1_t} : {pair.long_lots} {c2_t}"
                )
                full_exit_reason = (exit_reason_cn or "触发曲线离场条件") + (
                    f" | {'; '.join(roll_notes)}" if roll_notes else ""
                )
                trade_log.append(
                    {
                        "entry_date": entry_date_str,
                        "exit_date": date_str,
                        "entry_contracts": f"{entry_c1}/{entry_c2}",
                        "exit_contracts": f"{c1_t}/{c2_t}",
                        "rolls": len(roll_notes),
                        "side": "STEEPENER" if pos == 1 else "FLATTENER",
                        "entry_z": round(float(entry_z_val), 2),
                        "exit_z": round(float(z), 2),
                        "hold_days": held,
                        "net_usd": net_trade_usd,
                    }
                )
                exit_events.append(
                    {
                        "strategy_key": "s2",
                        "strategy_label": f"策略二({pair.pair_id})",
                        "target": exit_target,
                        "time_bjt": t_info["label_bjt"],
                        "sort_ts": t_info["sort_ts"],
                        "entry_time_bjt": entry_bjt_short,
                        "direction_cn": "平做陡曲线" if pos == 1 else "平做平曲线",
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
                entry_z_val = z
                entry_date_str = date_str
                entry_bjt_short = str(t_info["short_bjt"])
                entry_c1, entry_c2 = c1_t, c2_t
                roll_cost_accum = 0.0
                roll_notes = []
                entry_target = f"{pair.short_lots} {c1_t} : {pair.long_lots} {c2_t}"
                side_cn = (
                    f"建仓做陡 (+{pair.short_lots}{c1_t} / -{pair.long_lots}{c2_t})"
                    if new_pos == 1
                    else f"建仓做平 (-{pair.short_lots}{c1_t} / +{pair.long_lots}{c2_t})"
                )
                entry_reason = (
                    f"20日滚动价差Z={'跌破' if new_pos == 1 else '突破'} {z:+.2f} "
                    f"(极值阈值 ±{entry_z:.2f})，触发均值回归{'做陡' if new_pos == 1 else '做平'}"
                )
                entry_events.append(
                    {
                        "strategy_key": "s2",
                        "strategy_label": f"策略二({pair.pair_id})",
                        "target": entry_target,
                        "time_bjt": t_info["label_bjt"],
                        "sort_ts": t_info["sort_ts"],
                        "direction_cn": side_cn,
                        "price_desc": px_desc,
                        "reason_cn": entry_reason,
                        "status_cn": "当前持仓中",
                        "held_days": 0,
                        "entry_z": round(float(z), 2),
                    }
                )
            else:
                entry_c1 = ""
                entry_c2 = ""
                roll_cost_accum = 0.0
                roll_notes = []

        pos = new_pos
        pos_arr[t] = pos

    open_position: Dict[str, object] | None = None
    if pos != 0 and entry_events:
        held_days_now = (n - 1) - entry_idx
        entry_events[-1]["held_days"] = held_days_now
        gross_open_usd = float(pnl_gross[entry_idx + 1 :].sum())
        net_open_usd = gross_open_usd - rt_cost_total - roll_cost_accum
        short_ts = entry_bjt_short[5:16] if len(entry_bjt_short) >= 16 else entry_bjt_short
        open_position = {
            "entry_time_bjt": str(entry_events[-1]["time_bjt"]),
            "entry_time_short": short_ts,
            "entry_price_desc": str(entry_events[-1]["price_desc"]),
            "held_days": held_days_now,
            "unrealized_gross_usd": round(gross_open_usd, 2),
            "unrealized_net_usd": round(net_open_usd, 2),
        }

    df = df.copy()
    df["position"] = pos_arr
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
            "return_on_margin_pct": round(100.0 * tot / margin_est, 2),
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

    # Run event study on this exact tradable spread AND on cash yield spread
    es_futures = run_curve_event_study(df["spread_usd"], df["zscore"], thresholds=(1.5, 1.8, 2.0, 2.5))

    return {
        "pair": pair,
        "df": df,
        "trades": trade_log,
        "entry_events": entry_events,
        "exit_events": exit_events,
        "open_position": open_position,
        "rt_cost_total": rt_cost_total,
        "margin_est_usd": round(margin_est, 0),
        "entry_z": entry_z,
        "exit_z": exit_z,
        "stop_z": stop_z,
        "max_hold_days": max_hold_days,
        "event_study": es_futures,
        "metrics_all": _metrics(df, trade_log),
        "metrics_is": _metrics(df_is, tr_is) if len(df_is) > 30 else {},
        "metrics_oos": _metrics(df_oos, tr_oos) if len(df_oos) > 30 else {},
        "metrics_6m": _metrics(df_6m, tr_6m) if len(df_6m) > 20 else {},
    }


def select_best_curve_strategy(
    daily_futures: Dict[str, pd.DataFrame],
    treasury_gov: pd.DataFrame,
) -> Dict[str, object]:
    """Compare NOB (10s30s), FITE (5s10s), TUT (2s10s) and run cash + futures Event Studies."""
    candidates: List[Dict[str, object]] = []
    for pair in CURVE_PAIRS:
        for entry_z in (1.5, 1.75, 2.0):
            bt = backtest_curve_spread(daily_futures, pair, lookback_z=20, entry_z=entry_z)
            candidates.append(bt)

    def _score(r: Dict[str, object]) -> float:
        m_is = r["metrics_is"].get("sharpe", -5.0)
        m_oos = r["metrics_oos"].get("sharpe", -5.0)
        m_6m = r["metrics_6m"].get("sharpe", -5.0)
        # Prefer high OOS Sharpe and decent trade frequency (>= 1.2 trades/month)
        freq = r["metrics_all"].get("trades_per_month", 0.0)
        freq_bonus = 0.2 if freq >= 1.2 else -0.5
        return 0.35 * m_is + 0.45 * m_oos + 0.20 * m_6m + freq_bonus

    ranked = sorted(candidates, key=_score, reverse=True)
    best = ranked[0]

    # Also run official Treasury.gov cash yield spread Event Study for best pair
    col = best["pair"].cash_spread_col
    cash_s = treasury_gov[col].dropna()
    cash_m = cash_s.rolling(20, min_periods=10).mean().shift(1)
    cash_sd = cash_s.rolling(20, min_periods=10).std(ddof=1).shift(1)
    cash_z = ((cash_s - cash_m) / cash_sd.replace(0, np.nan)).dropna()
    cash_es = run_curve_event_study(cash_s.loc[cash_z.index], cash_z, thresholds=(1.5, 2.0, 2.5))

    return {
        "best": best,
        "all_candidates": ranked,
        "cash_event_study": cash_es,
        "dv01_table": estimate_empirical_dv01(daily_futures, treasury_gov),
    }


def extract_live_curve_signal(curve_selection: Dict[str, object]) -> Dict[str, object]:
    """Generate live DV01-neutral curve spread signal on H27 contracts."""
    best = curve_selection["best"]
    pair: CurvePairSpec = best["pair"]
    df: pd.DataFrame = best["df"]
    last = df.iloc[-1]
    prev = df.iloc[-2]
    pos = int(last["position"])
    prev_pos = int(prev["position"])
    z = float(last["zscore"])

    s1 = get_spec(pair.short_leg)
    s2 = get_spec(pair.long_leg)

    es_df: pd.DataFrame = best["event_study"]["summary_df"]
    # Pick closest threshold row
    row_match = es_df.iloc[(es_df["threshold"] - best["entry_z"]).abs().argsort()[:1]].iloc[0]
    med_days = row_match["median_days_to_half"]
    win_t5 = row_match["win_rate_t5_pct"]

    just_exited = (prev_pos != 0 and pos == 0)
    last_exit = best.get("exit_events", [])[-1] if best.get("exit_events") else None
    last_entry = best.get("entry_events", [])[-1] if best.get("entry_events") else None
    roll_std = float(last["roll_std"]) if np.isfinite(last["roll_std"]) else 0.0

    if pos == 1:
        sig = "STEEPENER"
        badge_class = "STEEPENER"
        action_cn = (
            f"做陡曲线 (Steepener): 买入 {pair.short_lots}手 {s1.active_contract} + "
            f"卖出 {pair.long_lots}手 {s2.active_contract}"
        )
        tp_usd = max(0.0, (abs(z) - best["exit_z"]) * roll_std)
        sl_usd = max(0.0, (best["stop_z"] - abs(z)) * roll_std)
        spread_tp_sl_cn = (
            f"止盈线: Z回升至 -{best['exit_z']:.2f} (距今约 +${tp_usd:.0f}/组) | "
            f"止损线: Z跌破 -{best['stop_z']:.2f} (约 -${sl_usd:.0f}/组) 或满{best['max_hold_days']}天"
        )
    elif pos == -1:
        sig = "FLATTENER"
        badge_class = "FLATTENER"
        action_cn = (
            f"做平曲线 (Flattener): 卖出 {pair.short_lots}手 {s1.active_contract} + "
            f"买入 {pair.long_lots}手 {s2.active_contract}"
        )
        tp_usd = max(0.0, (abs(z) - best["exit_z"]) * roll_std)
        sl_usd = max(0.0, (best["stop_z"] - abs(z)) * roll_std)
        spread_tp_sl_cn = (
            f"止盈线: Z回落至 +{best['exit_z']:.2f} (距今约 +${tp_usd:.0f}/组) | "
            f"止损线: Z升破 +{best['stop_z']:.2f} (约 -${sl_usd:.0f}/组) 或满{best['max_hold_days']}天"
        )
    else:
        sig = "FLAT"
        if just_exited and last_exit:
            badge_class = "EXIT_ALERT"
            action_cn = (
                f"🚨 平仓离场 ({last_exit['exit_type_cn']}): 请平掉原"
                f"{'做陡' if prev_pos == 1 else '做平'}双腿头寸"
            )
        else:
            badge_class = "FLAT"
            action_cn = f"空仓观望 (等待 |Z| >= {best['entry_z']:.2f} 触发极值入场)"
        spread_tp_sl_cn = (
            f"入场阈值: |Z|>={best['entry_z']:.2f} | 止盈: |Z|<={best['exit_z']:.2f} | "
            f"止损: |Z|>={best['stop_z']:.2f} (1σ价差≈${roll_std:.0f}/组)"
        )

    open_pos = best.get("open_position")
    entry_time_short = ""
    entry_price_desc = ""
    held_days = 0
    unrealized_gross_usd = None
    unrealized_net_usd = None

    if pos != 0 and open_pos:
        entry_time_short = str(open_pos["entry_time_short"])
        entry_price_desc = str(open_pos["entry_price_desc"])
        held_days = int(open_pos["held_days"])
        unrealized_gross_usd = float(open_pos["unrealized_gross_usd"])
        unrealized_net_usd = float(open_pos["unrealized_net_usd"])
        pnl_word = "浮盈" if unrealized_gross_usd >= 0 else "浮亏"
        pnl_disp = f"{pnl_word} {unrealized_gross_usd:+.1f} USD (扣费净 {unrealized_net_usd:+.1f} USD)"
        lifecycle_cn = (
            f"首次触发: {open_pos['entry_time_bjt']} (入场Z={last_entry.get('entry_z', z) if last_entry else z:+.2f}, "
            f"已持仓 {held_days}/{best['max_hold_days']} 天 | 最新{pnl_disp})"
        )
        if abs(z) >= 1.8:
            catchup_advice_cn = "✅ 价差仍处极值区(|Z|>=1.8)，早起/次日未建仓者仍可双腿同步入场"
        elif abs(z) >= 1.0:
            catchup_advice_cn = "⚠️ 价差已部分收敛，新仓不追，已持仓者继续拿至 |Z|<=0.25 止盈"
        else:
            catchup_advice_cn = "⛔ 已接近回归目标，严禁追单（原仓等待平仓信号）"
    else:
        lifecycle_cn = (
            f"最近平仓: {last_exit['time_bjt']} | {last_exit['exit_type_cn']} ({last_exit['net_usd']:+.1f} USD)"
            if last_exit
            else "近期暂无已完结交易"
        )
        catchup_advice_cn = (
            f"🚨 刚刚触发平仓: {last_exit['reason_cn']}"
            if (just_exited and last_exit)
            else f"当前空仓待命，等待 |Z| >= {best['entry_z']:.2f} 触发"
        )

    bar_info = ny_date_to_bjt_settle(df.index[-1], now_bjt=datetime.now(ZoneInfo("Asia/Shanghai")))

    return {
        "pair_id": pair.pair_id,
        "pair_label": pair.label_cn,
        "date": str(df.index[-1])[:10],
        "bar_time_bjt": bar_info["label_bjt"],
        "signal": sig,
        "badge_class": badge_class,
        "just_exited": just_exited,
        "position": pos,
        "prev_position": prev_pos,
        "action_cn": action_cn,
        "zscore": round(z, 2),
        "entry_z": best["entry_z"],
        "exit_z": best["exit_z"],
        "stop_z": best["stop_z"],
        "leg1_contract": s1.active_contract,
        "leg1_lots": pair.short_lots,
        "leg1_price_dual": format_price_dual(float(last["raw1"]), pair.short_leg),
        "leg2_contract": s2.active_contract,
        "leg2_lots": pair.long_lots,
        "leg2_price_dual": format_price_dual(float(last["raw2"]), pair.long_leg),
        "entry_time_short": entry_time_short,
        "entry_price_desc": entry_price_desc,
        "held_days": held_days,
        "unrealized_gross_usd": unrealized_gross_usd,
        "unrealized_net_usd": unrealized_net_usd,
        "expected_reversion_days": med_days,
        "event_study_win_t5_pct": win_t5,
        "ou_half_life_days": best["event_study"]["ou_half_life"],
        "spread_tp_sl_cn": spread_tp_sl_cn,
        "lifecycle_cn": lifecycle_cn,
        "catchup_advice_cn": catchup_advice_cn,
        "last_exit_reason": last_exit["reason_cn"] if last_exit else "",
        "recent_entries": list(best.get("entry_events", [])[-5:][::-1]),
        "recent_exits": list(best.get("exit_events", [])[-5:][::-1]),
    }
