"""Strategy 2: DV01-Neutral Macro-Aligned Yield Curve Pullback MR (`MACRO_MR_FOU_5sU10`).

Production Strategy:
- Pair: FOU 5sU10 = 2 ZF (5Y T-Note) : 1 TN (Ultra 10Y T-Note)
  * Empirical parallel-shift DV01 residual is only ~3.7% (true small-lot DV01-neutral!).
  * Both ZF and TN are quarterly CBOT contracts with synchronized rolls and tight liquidity.
- Macro Policy Filter (Official Treasury.gov 2Y Nominal Yield):
  * 2Y EMA(10) < 2Y EMA(45) -> Dovish / Bull-Steepening regime (+1): ONLY buy steepener pullbacks (Z <= -1.0).
  * 2Y EMA(10) >= 2Y EMA(45) -> Hawkish / Bear-Flattening regime (-1): ONLY sell steepener bounces (Z >= +1.0).
- Exit Rules:
  * Macro-aligned profit target: Z >= +0.50 (for steepener) or Z <= -0.50 (for flattener)
  * Policy regime flip: immediate exit if 2Y EMA(10)/EMA(45) reverses direction
  * Extreme stop-loss: |Z| >= 3.00
  * Max holding horizon: 15 trading days

Provides:
1. Empirical DV01 verification across ZT / ZF / ZN / TN / ZB.
2. Ornstein-Uhlenbeck AR(1) half-life estimation.
3. Macro-Aligned vs Counter-Macro Filtered Event Study ([-5, +15] days, 95% CI, win rates & t-stats).
4. Full 2-leg net-of-cost backtest (IS 2022-2024 vs OOS 2025-2026 vs Last 6M) + live signal extractor.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy import stats

from src.contracts import format_price_dual, get_active_contract, get_spec, ny_date_to_bjt_settle


@dataclass(frozen=True)
class CurvePairSpec:
    pair_id: str
    label_cn: str
    short_leg: str       # Front/belly leg (e.g. ZF, ZN, ZT)
    short_lots: int
    long_leg: str        # Back/long-end leg (e.g. TN, ZN, ZB)
    long_lots: int
    cash_spread_col: str # Matching Treasury.gov bps column
    margin_offset: float = 0.60


PRIMARY_PAIR = CurvePairSpec(
    pair_id="MACRO_MR_FOU_5sU10",
    label_cn="5sU10 顺2Y大势回调 (2 ZF : 1 TN)",
    short_leg="ZF",
    short_lots=2,
    long_leg="TN",
    long_lots=1,
    cash_spread_col="spread_5s10s_bps",
    margin_offset=0.60,
)

BENCHMARK_PAIRS: List[CurvePairSpec] = [
    PRIMARY_PAIR,
    CurvePairSpec(
        pair_id="NOB_10s30s",
        label_cn="10s30s NOB曲线 (2 ZN : 1 ZB)",
        short_leg="ZN",
        short_lots=2,
        long_leg="ZB",
        long_lots=1,
        cash_spread_col="spread_10s30s_bps",
        margin_offset=0.65,
    ),
    CurvePairSpec(
        pair_id="FITE_5s10s",
        label_cn="5s10s FITE曲线 (3 ZF : 2 ZN)",
        short_leg="ZF",
        short_lots=3,
        long_leg="ZN",
        long_lots=2,
        cash_spread_col="spread_5s10s_bps",
        margin_offset=0.55,
    ),
]


def estimate_empirical_dv01(
    daily_futures: Dict[str, pd.DataFrame],
    treasury_gov: pd.DataFrame,
) -> pd.DataFrame:
    """Estimate empirical USD DV01 per contract (USD per 1bp yield change) over the past 252 days."""
    yield_cols = {"ZT": "nom_2y", "ZF": "nom_5y", "ZN": "nom_10y", "TN": "nom_10y", "ZB": "nom_30y"}
    rows = []
    for sym in ["ZT", "ZF", "ZN", "TN", "ZB"]:
        if sym not in daily_futures:
            continue
        spec = get_spec(sym)
        df_f = daily_futures[sym]
        y_col = yield_cols[sym]
        joined = pd.DataFrame({"px_chg": df_f["clean_diff"]}).join(
            treasury_gov[[y_col]].rename(columns={y_col: "yld"}), how="inner"
        )
        joined["dy_bps"] = joined["yld"].diff() * 100.0
        recent = joined.dropna().tail(252)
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
    treasury_gov: Optional[pd.DataFrame] = None,
    lookback_z: int = 20,
    y2_fast_span: int = 10,
    y2_slow_span: int = 45,
) -> pd.DataFrame:
    """Build DV01-matched integer spread valuation in USD, causal rolling Z-score, and 2Y policy regime.

    Spread definition (Steepener value in USD):
      Steepener = +short_lots * (short_leg_px * mult) - long_lots * (long_leg_px * mult)
    When yield curve steepens (front yield falls / back yield rises), short_leg outperforms long_leg,
    so Steepener USD increases.
    """
    s1 = get_spec(pair.short_leg)
    s2 = get_spec(pair.long_leg)
    df1_src = daily_futures[pair.short_leg].copy()
    df2_src = daily_futures[pair.long_leg].copy()
    for src_df, sym in ((df1_src, pair.short_leg), (df2_src, pair.long_leg)):
        if "contract" not in src_df.columns:
            src_df["contract"] = [get_active_contract(sym, ts) for ts in src_df.index]
        if "is_contract_roll" not in src_df.columns:
            src_df["is_contract_roll"] = False

    df1 = df1_src[["adj_close", "raw_close", "clean_diff", "contract", "is_contract_roll"]].rename(
        columns={"adj_close": "px1", "raw_close": "raw1", "clean_diff": "diff1", "contract": "c1", "is_contract_roll": "roll1"}
    )
    df2 = df2_src[["adj_close", "raw_close", "clean_diff", "contract", "is_contract_roll"]].rename(
        columns={"adj_close": "px2", "raw_close": "raw2", "clean_diff": "diff2", "contract": "c2", "is_contract_roll": "roll2"}
    )
    merged = df1.join(df2, how="inner").dropna()
    merged["is_contract_roll"] = merged["roll1"].astype(bool) | merged["roll2"].astype(bool)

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

    # Causal 2Y Policy Yield Regime (from official Treasury.gov nom_2y)
    if treasury_gov is not None and "nom_2y" in treasury_gov.columns:
        y2 = treasury_gov["nom_2y"].reindex(merged.index).ffill().bfill()
        ema_f = y2.ewm(span=y2_fast_span, adjust=False).mean()
        ema_s = y2.ewm(span=y2_slow_span, adjust=False).mean()
        merged["y2_yield"] = y2
        merged["y2_ema_fast"] = ema_f
        merged["y2_ema_slow"] = ema_s
        merged["y2_diff_bps"] = (ema_f - ema_s) * 100.0
        # +1 = 2Y falling (Dovish / Bull Steepener bias), -1 = 2Y rising (Hawkish / Bear Flattener bias)
        merged["macro_regime"] = np.where(ema_f < ema_s, 1, -1)
    else:
        merged["y2_yield"] = np.nan
        merged["y2_ema_fast"] = np.nan
        merged["y2_ema_slow"] = np.nan
        merged["y2_diff_bps"] = 0.0
        merged["macro_regime"] = 0

    return merged.dropna(subset=["zscore"])


def compute_ou_half_life(series: pd.Series) -> float:
    """Estimate Ornstein-Uhlenbeck mean-reversion half-life in periods via AR(1) on demeaned spread."""
    s = series.dropna().values
    if len(s) < 30:
        return float("nan")
    y = np.diff(s)
    x = s[:-1] - np.mean(s[:-1])
    slope, _, _, _, _ = stats.linregress(x, y)
    if slope >= -1e-6:
        return 999.0
    rho = max(1e-4, 1.0 + slope)
    return float(-np.log(2.0) / np.log(rho))


def run_curve_event_study(
    spread_series: pd.Series,
    zscore_series: pd.Series,
    thresholds: Tuple[float, ...] = (1.0, 1.5, 2.0),
    pre_window: int = 5,
    post_window: int = 15,
    reset_z: float = 0.5,
) -> Dict[str, object]:
    """Generic non-overlapping Event Study around extreme Z-scores (used for cash curve diagnostics)."""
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
            summary_rows.append({"threshold": thresh, "n_events": len(event_indices)})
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
            contrarian_sign = -1.0 if z0 > 0 else 1.0
            window_s = S[t0 - pre_window : t0 + post_window + 1]
            window_z = Z[t0 - pre_window : t0 + post_window + 1]
            rev_paths[idx_num, :] = contrarian_sign * (window_s - s0)
            z_signed_paths[idx_num, :] = (1.0 if z0 > 0 else -1.0) * window_z

            fwd_z = Z[t0 + 1 : min(n, t0 + 26)]
            half_hit, zone_hit = None, None
            for d_idx, zv in enumerate(fwd_z, start=1):
                if half_hit is None and ((z0 > 0 and zv <= 0.5 * z0) or (z0 < 0 and zv >= 0.5 * z0)):
                    half_hit = d_idx
                if zone_hit is None and abs(zv) <= 0.5:
                    zone_hit = d_idx
            days_to_half.append(half_hit if half_hit is not None else 25)
            days_to_zone.append(zone_hit if zone_hit is not None else 25)
            post_pnl = contrarian_sign * (S[t0 + 1 : t0 + post_window + 1] - s0)
            maes.append(float(min(0.0, np.min(post_pnl))))

        mean_rev = rev_paths.mean(axis=0)
        se_rev = rev_paths.std(axis=0, ddof=1) / np.sqrt(len(event_indices))
        mean_z = z_signed_paths.mean(axis=0)
        se_z = z_signed_paths.std(axis=0, ddof=1) / np.sqrt(len(event_indices))
        trajectories[thresh] = pd.DataFrame(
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
        reversion_distributions[thresh] = days_to_half
        t5_vals = rev_paths[:, pre_window + 5]
        t10_vals = rev_paths[:, pre_window + 10]
        t_stat, p_val = stats.ttest_1samp(t10_vals, 0.0, alternative="greater")
        summary_rows.append(
            {
                "threshold": thresh,
                "n_events": len(event_indices),
                "win_rate_t3_pct": round(100.0 * float(np.mean(rev_paths[:, pre_window + 3] > 0)), 1),
                "win_rate_t5_pct": round(100.0 * float(np.mean(t5_vals > 0)), 1),
                "win_rate_t10_pct": round(100.0 * float(np.mean(t10_vals > 0)), 1),
                "mean_rev_t5": round(float(np.mean(t5_vals)), 2),
                "mean_rev_t10": round(float(np.mean(t10_vals)), 2),
                "t_stat_t10": round(float(t_stat), 2),
                "p_value_t10": round(float(p_val), 4),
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


def run_macro_aligned_event_study(
    df: pd.DataFrame,
    aligned_entries: List[Tuple[int, int]],
    entry_z: float = 1.0,
    stop_z: float = 3.0,
    pre_window: int = 5,
    post_window: int = 15,
) -> Dict[str, object]:
    """Event Study specifically for MACRO_MR_FOU_5sU10:
    - Computes [-5, +15] clean cumulative USD reversion path & 95% CI on actual Macro-Aligned entries.
    - Also computes Filtered Counter-Macro false-signal path for side-by-side statistical proof.
    """
    cum_clean = df["steepener_diff_usd"].cumsum().values
    z_arr = df["zscore"].values
    reg_arr = df["macro_regime"].values
    n = len(df)
    k_grid = np.arange(-pre_window, post_window + 1)

    def _collect(events: List[Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray, List[int], List[float]]:
        p_rows, z_rows, d_zero, maes = [], [], [], []
        for idx, d in events:
            if idx - pre_window < 0 or idx + post_window >= n:
                continue
            p_path = d * (cum_clean[idx + k_grid] - cum_clean[idx])
            z_path = d * z_arr[idx + k_grid]
            if not (np.all(np.isfinite(p_path)) and np.all(np.isfinite(z_path))):
                continue
            p_rows.append(p_path)
            z_rows.append(z_path)
            fwd_z = d * z_arr[idx + 1 : min(n, idx + 26)]
            hit = None
            for step, zv in enumerate(fwd_z, start=1):
                if zv >= 0.0:
                    hit = step
                    break
            d_zero.append(hit if hit is not None else 20)
            maes.append(float(min(0.0, np.min(p_path[pre_window + 1 :]))))
        return np.array(p_rows, dtype=float), np.array(z_rows, dtype=float), d_zero, maes

    # Counter-macro filtered events (same |Z| threshold, 10d cooldown, opposite to 2Y trend)
    counter_events: List[Tuple[int, int]] = []
    last_c = -999
    for t in range(46, n - post_window):
        if t - last_c < 10:
            continue
        zt, reg = z_arr[t], int(reg_arr[t])
        if not np.isfinite(zt):
            continue
        if reg == -1 and -stop_z < zt <= -entry_z:
            counter_events.append((t, 1))
            last_c = t
        elif reg == 1 and entry_z <= zt < stop_z:
            counter_events.append((t, -1))
            last_c = t

    p_al, z_al, d_zero, maes = _collect(aligned_entries)
    p_ct, _, _, _ = _collect(counter_events)

    mean_p = p_al.mean(axis=0)
    se_p = p_al.std(axis=0, ddof=1) / np.sqrt(max(len(p_al), 1))
    mean_z = z_al.mean(axis=0)
    se_z = z_al.std(axis=0, ddof=1) / np.sqrt(max(len(z_al), 1))
    mean_ct = p_ct.mean(axis=0) if len(p_ct) >= 3 else np.zeros_like(mean_p)

    traj_df = pd.DataFrame(
        {
            "k": k_grid,
            "mean_reversion_pnl": mean_p,
            "ci95_low": mean_p - 1.96 * se_p,
            "ci95_high": mean_p + 1.96 * se_p,
            "counter_mean_pnl": mean_ct,
            "mean_dir_z": mean_z,
            "z_ci95_low": mean_z - 1.96 * se_z,
            "z_ci95_high": mean_z + 1.96 * se_z,
        }
    )

    t5_vals = p_al[:, pre_window + 5]
    t10_vals = p_al[:, pre_window + 10]
    t13_vals = p_al[:, pre_window + 13]
    t_stat_10, p_val_10 = stats.ttest_1samp(t10_vals, 0.0, alternative="greater")
    t_stat_13, p_val_13 = stats.ttest_1samp(t13_vals, 0.0, alternative="greater")
    peak_k = int(np.argmax(mean_p[pre_window + 1 :])) + 1

    summary_df = pd.DataFrame(
        [
            {
                "threshold": entry_z,
                "n_events": len(p_al),
                "n_counter_filtered": len(p_ct),
                "win_rate_t3_pct": round(100.0 * float(np.mean(p_al[:, pre_window + 3] > 0)), 1),
                "win_rate_t5_pct": round(100.0 * float(np.mean(t5_vals > 0)), 1),
                "win_rate_t10_pct": round(100.0 * float(np.mean(t10_vals > 0)), 1),
                "win_rate_t13_pct": round(100.0 * float(np.mean(t13_vals > 0)), 1),
                "mean_rev_t5": round(float(np.mean(t5_vals)), 2),
                "mean_rev_t10": round(float(np.mean(t10_vals)), 2),
                "mean_rev_t13": round(float(np.mean(t13_vals)), 2),
                "peak_day": peak_k,
                "peak_rev_usd": round(float(mean_p[pre_window + peak_k]), 2),
                "t_stat_t10": round(float(t_stat_10), 2),
                "p_value_t10": round(float(p_val_10), 4),
                "t_stat_t13": round(float(t_stat_13), 2),
                "p_value_t13": round(float(p_val_13), 4),
                "median_days_to_half": float(np.median(d_zero)),
                "mean_days_to_half": round(float(np.mean(d_zero)), 2),
                "p75_days_to_half": float(np.percentile(d_zero, 75)),
                "mean_mae": round(float(np.mean(maes)), 2),
            }
        ]
    )

    return {
        "summary_df": summary_df,
        "trajectories": {entry_z: traj_df},
        "reversion_distributions": {entry_z: d_zero},
        "ou_half_life": round(compute_ou_half_life(df["spread_usd"] - df["spread_usd"].rolling(20).mean()), 2),
    }


def backtest_macro_curve_spread(
    daily_futures: Dict[str, pd.DataFrame],
    treasury_gov: pd.DataFrame,
    pair: CurvePairSpec = PRIMARY_PAIR,
    lookback_z: int = 20,
    entry_z: float = 1.0,
    exit_z: float = 0.5,
    stop_z: float = 3.0,
    max_hold_days: int = 15,
    y2_fast_span: int = 10,
    y2_slow_span: int = 45,
    is_split_date: str = "2025-01-01",
    last_6m_date: str = "2026-06-01",
) -> Dict[str, object]:
    """Backtest MACRO_MR_FOU_5sU10 (2Y-Policy-Aligned Pullback MR on 2 ZF : 1 TN) strictly net of 2-leg costs."""
    df = build_futures_spread_series(
        daily_futures,
        pair,
        treasury_gov=treasury_gov,
        lookback_z=lookback_z,
        y2_fast_span=y2_fast_span,
        y2_slow_span=y2_slow_span,
    )
    # Match exact 2022-01-03+ backtest horizon used in research validation
    df = df[df.index >= pd.Timestamp("2022-01-03")].copy()

    s1 = get_spec(pair.short_leg)
    s2 = get_spec(pair.long_leg)

    rt_cost_total = pair.short_lots * s1.round_trip_cost_usd + pair.long_lots * s2.round_trip_cost_usd
    half_rt_cost = 0.5 * rt_cost_total
    margin_est = pair.margin_offset * (
        pair.short_lots * s1.initial_margin_est_usd + pair.long_lots * s2.initial_margin_est_usd
    )

    n = len(df)
    z_vals = df["zscore"].values
    reg_vals = df["macro_regime"].values.astype(int)
    diff_usd = df["steepener_diff_usd"].values
    raw1_vals = df["raw1"].values
    raw2_vals = df["raw2"].values
    c1_vals = df["c1"].values
    c2_vals = df["c2"].values
    is_rolls = df["is_contract_roll"].values
    y2_diff_vals = df["y2_diff_bps"].values

    pos_arr = np.zeros(n, dtype=float)  # +1 = Steepener (+2 ZF / -1 TN), -1 = Flattener (-2 ZF / +1 TN)
    pnl_gross = np.zeros(n, dtype=float)
    costs = np.zeros(n, dtype=float)
    trade_log: List[Dict[str, object]] = []
    entry_events: List[Dict[str, object]] = []
    exit_events: List[Dict[str, object]] = []
    aligned_entry_indices: List[Tuple[int, int]] = []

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

    # Warm-up 45 days for slow 2Y EMA before first entry
    warmup = max(y2_slow_span + 1, 25)
    for t in range(1, n):
        if pos != 0:
            pnl_gross[t] = pos * diff_usd[t]

        if t < warmup:
            pos_arr[t] = pos
            continue

        z = z_vals[t]
        reg = int(reg_vals[t])
        held = t - entry_idx if pos != 0 else 0
        new_pos = pos
        exit_type_cn = ""
        exit_reason_cn = ""

        if pos == 1:  # Long steepener (+2 ZF / -1 TN) in dovish regime
            if z >= exit_z:
                new_pos = 0
                exit_type_cn = "顺势回归止盈"
                exit_reason_cn = f"价差顺势回归达标: Z从 {entry_z_val:+.2f} 回升至 {z:+.2f} (止盈线 >= +{exit_z:.2f})"
            elif reg == -1:
                new_pos = 0
                exit_type_cn = "2Y风向反转平仓"
                exit_reason_cn = f"2Y政策利率风向转鹰 (EMA10-EMA45={y2_diff_vals[t]:+.1f}bp)，强制平做陡单 (离场Z={z:+.2f})"
            elif z <= -stop_z:
                new_pos = 0
                exit_type_cn = "极值走阔止损"
                exit_reason_cn = f"曲线止损离场: Z跌破 -{stop_z:.2f} (当前 {z:+.2f})"
            elif held >= max_hold_days:
                new_pos = 0
                exit_type_cn = "时间到期平仓"
                exit_reason_cn = f"持仓满 {max_hold_days} 个交易日时间止损离场 (离场Z={z:+.2f})"
        elif pos == -1:  # Short steepener / Flattener (-2 ZF / +1 TN) in hawkish regime
            if z <= -exit_z:
                new_pos = 0
                exit_type_cn = "顺势回归止盈"
                exit_reason_cn = f"价差顺势回归达标: Z从 {entry_z_val:+.2f} 回落至 {z:+.2f} (止盈线 <= -{exit_z:.2f})"
            elif reg == 1:
                new_pos = 0
                exit_type_cn = "2Y风向反转平仓"
                exit_reason_cn = f"2Y政策利率风向转鸽 (EMA10-EMA45={y2_diff_vals[t]:+.1f}bp)，强制平做平单 (离场Z={z:+.2f})"
            elif z >= stop_z:
                new_pos = 0
                exit_type_cn = "极值走阔止损"
                exit_reason_cn = f"曲线止损离场: Z升破 +{stop_z:.2f} (当前 {z:+.2f})"
            elif held >= max_hold_days:
                new_pos = 0
                exit_type_cn = "时间到期平仓"
                exit_reason_cn = f"持仓满 {max_hold_days} 个交易日时间止损离场 (离场Z={z:+.2f})"

        if new_pos == 0 and pos == 0:
            if reg == 1 and -stop_z < z <= -entry_z:
                new_pos = 1
            elif reg == -1 and entry_z <= z < stop_z:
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
                aligned_entry_indices.append((t, int(new_pos)))
                entry_target = f"{pair.short_lots} {c1_t} : {pair.long_lots} {c2_t}"
                side_cn = (
                    f"建仓做陡 (+{pair.short_lots}{c1_t} / -{pair.long_lots}{c2_t})"
                    if new_pos == 1
                    else f"建仓做平 (-{pair.short_lots}{c1_t} / +{pair.long_lots}{c2_t})"
                )
                reg_label = (
                    f"2Y下行牛陡大势(EMA差{y2_diff_vals[t]:+.1f}bp)"
                    if new_pos == 1
                    else f"2Y上行熊平大势(EMA差{y2_diff_vals[t]:+.1f}bp)"
                )
                entry_reason = (
                    f"{reg_label} + 20日价差回调至 Z={z:+.2f} "
                    f"(顺势入场门槛 {'<=' if new_pos == 1 else '>='} {'-' if new_pos == 1 else '+'}{entry_z:.2f})"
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

    es_macro = run_macro_aligned_event_study(df, aligned_entry_indices, entry_z=entry_z, stop_z=stop_z)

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
        "event_study": es_macro,
        "metrics_all": _metrics(df, trade_log),
        "metrics_is": _metrics(df_is, tr_is) if len(df_is) > 30 else {},
        "metrics_oos": _metrics(df_oos, tr_oos) if len(df_oos) > 30 else {},
        "metrics_6m": _metrics(df_6m, tr_6m) if len(df_6m) > 20 else {},
    }


def select_best_curve_strategy(
    daily_futures: Dict[str, pd.DataFrame],
    treasury_gov: pd.DataFrame,
) -> Dict[str, object]:
    """Run production Strategy 2 (`MACRO_MR_FOU_5sU10`: 2 ZF : 1 TN) + cash spread Event Study."""
    best = backtest_macro_curve_spread(
        daily_futures,
        treasury_gov,
        pair=PRIMARY_PAIR,
        lookback_z=20,
        entry_z=1.0,
        exit_z=0.5,
        stop_z=3.0,
        max_hold_days=15,
    )

    # Also compute benchmark comparison runs for backtest_summary.json transparency
    all_candidates = [best]
    for bp in BENCHMARK_PAIRS[1:]:
        if bp.short_leg in daily_futures and bp.long_leg in daily_futures:
            all_candidates.append(
                backtest_macro_curve_spread(
                    daily_futures, treasury_gov, pair=bp, lookback_z=20, entry_z=1.0, exit_z=0.5, stop_z=3.0, max_hold_days=15
                )
            )

    # Official Treasury.gov cash 5s10s yield spread Event Study
    col = best["pair"].cash_spread_col
    cash_s = treasury_gov[col].dropna()
    cash_m = cash_s.rolling(20, min_periods=10).mean().shift(1)
    cash_sd = cash_s.rolling(20, min_periods=10).std(ddof=1).shift(1)
    cash_z = ((cash_s - cash_m) / cash_sd.replace(0, np.nan)).dropna()
    cash_es = run_curve_event_study(cash_s.loc[cash_z.index], cash_z, thresholds=(1.0, 1.5, 2.0))

    return {
        "best": best,
        "all_candidates": all_candidates,
        "cash_event_study": cash_es,
        "dv01_table": estimate_empirical_dv01(daily_futures, treasury_gov),
    }


def extract_live_curve_signal(
    curve_selection: Dict[str, object],
    hourly_futures: Dict[str, pd.DataFrame] | None = None,
) -> Dict[str, object]:
    """Generate live DV01-neutral MACRO_MR_FOU_5sU10 signal strictly on settled daily bars,
    plus a read-only intraday live Z-score preview that never repaints official position state.
    """
    best = curve_selection["best"]
    pair: CurvePairSpec = best["pair"]
    df: pd.DataFrame = best["df"]
    last = df.iloc[-1]
    prev = df.iloc[-2]
    pos = int(last["position"])
    prev_pos = int(prev["position"])
    z = float(last["zscore"])
    macro_regime = int(last["macro_regime"])
    y2_f = float(last["y2_ema_fast"])
    y2_s = float(last["y2_ema_slow"])
    y2_diff_bp = float(last["y2_diff_bps"])

    s1 = get_spec(pair.short_leg)
    s2 = get_spec(pair.long_leg)

    es_df: pd.DataFrame = best["event_study"]["summary_df"]
    row_match = es_df.iloc[0]
    med_days = float(row_match.get("median_days_to_half", 9.0))
    win_t5 = float(row_match.get("win_rate_t5_pct", 59.6))
    win_t10 = float(row_match.get("win_rate_t10_pct", 59.6))
    win_t13 = float(row_match.get("win_rate_t13_pct", 65.4))
    peak_day = int(row_match.get("peak_day", 13))

    if macro_regime == 1:
        macro_regime_short_cn = f"2Y风向:牛陡/只做陡(EMA差{y2_diff_bp:+.1f}bp)"
        macro_regime_cn = (
            f"鸽派牛陡大势 (2Y EMA10={y2_f:.3f}% < EMA45={y2_s:.3f}%, 差{y2_diff_bp:+.1f}bp) → 仅允许逢回调做陡 (Z<=-{best['entry_z']:.1f})"
        )
        wait_hint_cn = f"等待回调至 Z <= -{best['entry_z']:.1f} 触发顺势做陡 (+{pair.short_lots}{s1.active_contract}/-{pair.long_lots}{s2.active_contract})"
    else:
        macro_regime_short_cn = f"2Y风向:熊平/只做平(EMA差{y2_diff_bp:+.1f}bp)"
        macro_regime_cn = (
            f"鹰派熊平大势 (2Y EMA10={y2_f:.3f}% >= EMA45={y2_s:.3f}%, 差{y2_diff_bp:+.1f}bp) → 仅允许逢反弹做平 (Z>=+{best['entry_z']:.1f})"
        )
        wait_hint_cn = f"等待反弹至 Z >= +{best['entry_z']:.1f} 触发顺势做平 (-{pair.short_lots}{s1.active_contract}/+{pair.long_lots}{s2.active_contract})"

    just_exited = (prev_pos != 0 and pos == 0)
    last_exit = best.get("exit_events", [])[-1] if best.get("exit_events") else None
    last_entry = best.get("entry_events", [])[-1] if best.get("entry_events") else None
    roll_std = float(last["roll_std"]) if np.isfinite(last["roll_std"]) else 0.0

    if pos == 1:
        sig = "STEEPENER"
        badge_class = "STEEPENER"
        action_cn = (
            f"顺势做陡 (Steepener): 买入 {pair.short_lots}手 {s1.active_contract} + "
            f"卖出 {pair.long_lots}手 {s2.active_contract}"
        )
        tp_usd = max(0.0, (best["exit_z"] - z) * roll_std)
        sl_usd = max(0.0, (best["stop_z"] + z) * roll_std)
        spread_tp_sl_cn = (
            f"顺势止盈: Z升至 +{best['exit_z']:.2f} (距今约 +${tp_usd:.0f}/组) | "
            f"止损: Z破 -{best['stop_z']:.2f} (约 -${sl_usd:.0f}/组)、2Y转鹰或满{best['max_hold_days']}天"
        )
    elif pos == -1:
        sig = "FLATTENER"
        badge_class = "FLATTENER"
        action_cn = (
            f"顺势做平 (Flattener): 卖出 {pair.short_lots}手 {s1.active_contract} + "
            f"买入 {pair.long_lots}手 {s2.active_contract}"
        )
        tp_usd = max(0.0, (z + best["exit_z"]) * roll_std)
        sl_usd = max(0.0, (best["stop_z"] - z) * roll_std)
        spread_tp_sl_cn = (
            f"顺势止盈: Z跌至 -{best['exit_z']:.2f} (距今约 +${tp_usd:.0f}/组) | "
            f"止损: Z破 +{best['stop_z']:.2f} (约 -${sl_usd:.0f}/组)、2Y转鸽或满{best['max_hold_days']}天"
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
            action_cn = f"空仓观望 ({wait_hint_cn})"
        spread_tp_sl_cn = (
            f"顺势入场: {'Z<=-1.0' if macro_regime == 1 else 'Z>=+1.0'} | "
            f"止盈: {'Z>=+0.5' if macro_regime == 1 else 'Z<=-0.5'} | "
            f"止损: |Z|>={best['stop_z']:.1f}/2Y反转/满{best['max_hold_days']}天 (1σ≈${roll_std:.0f}/组)"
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
        # Direction-aligned signed Z: negative means still deep in entry zone
        dir_z = pos * z
        if dir_z <= -0.9:
            catchup_advice_cn = "✅ 价差仍在顺势回调入场区，未建仓者可双腿同步入场"
        elif dir_z <= 0.0:
            catchup_advice_cn = "⚠️ 价差已开始向均值修复，新仓不追，已持仓者拿至顺势止盈线(±0.5)"
        else:
            catchup_advice_cn = "⛔ 已越过均值进入止盈冲刺段，严禁追单（原仓等待平仓信号）"
    else:
        lifecycle_cn = (
            f"最近平仓: {last_exit['time_bjt']} | {last_exit['exit_type_cn']} ({last_exit['net_usd']:+.1f} USD)"
            if last_exit
            else "近期暂无已完结交易"
        )
        catchup_advice_cn = (
            f"🚨 刚刚触发平仓: {last_exit['reason_cn']}"
            if (just_exited and last_exit)
            else f"当前空仓待命，{wait_hint_cn}"
        )

    bar_info = ny_date_to_bjt_settle(df.index[-1], now_bjt=datetime.now(ZoneInfo("Asia/Shanghai")))

    # Read-only intraday Z-score preview (strictly observational, NEVER touches official position/signal!)
    intraday_z = None
    intraday_preview_cn = ""
    intraday_time_bjt = ""
    if hourly_futures and pair.short_leg in hourly_futures and pair.long_leg in hourly_futures:
        h1 = hourly_futures[pair.short_leg]
        h2 = hourly_futures[pair.long_leg]
        px1_live = h1.attrs.get("live_quote_price") or (float(h1["raw_close"].iloc[-1]) if not h1.empty else None)
        px2_live = h2.attrs.get("live_quote_price") or (float(h2["raw_close"].iloc[-1]) if not h2.empty else None)
        intraday_time_bjt = str(h2.attrs.get("live_quote_time_bjt") or h1.attrs.get("live_quote_time_bjt") or "")
        if px1_live is not None and px2_live is not None and len(df) >= 20:
            next_mean = float(df["spread_usd"].iloc[-20:].mean())
            next_std = float(df["spread_usd"].iloc[-20:].std(ddof=1))
            if np.isfinite(next_std) and next_std > 1e-6:
                delta_usd = (
                    pair.short_lots * (float(px1_live) - float(last["raw1"])) * s1.multiplier_usd
                    - pair.long_lots * (float(px2_live) - float(last["raw2"])) * s2.multiplier_usd
                )
                live_spread = float(last["spread_usd"]) + delta_usd
                intraday_z = round((live_spread - next_mean) / next_std, 2)
                tm_tag = f" ({intraday_time_bjt[-5:]} BJT)" if intraday_time_bjt else ""
                p1_str = format_price_dual(float(px1_live), pair.short_leg)
                p2_str = format_price_dual(float(px2_live), pair.long_leg)
                if pos == 0:
                    crossed = (macro_regime == 1 and -best["stop_z"] < intraday_z <= -best["entry_z"]) or (
                        macro_regime == -1 and best["entry_z"] <= intraday_z < best["stop_z"]
                    )
                    if crossed:
                        dir_lbl = "做陡" if macro_regime == 1 else "做平"
                        intraday_preview_cn = (
                            f"⚡ 盘中实时估算 Z≈{intraday_z:+.2f}{tm_tag} (已触及{dir_lbl}门槛，若维持至次日美东结算定型将正式触发建仓，当前暂不改官方持仓) | "
                            f"盘中 {s1.active_contract} {p1_str} / {s2.active_contract} {p2_str}"
                        )
                    else:
                        intraday_preview_cn = (
                            f"盘中实时估算 Z≈{intraday_z:+.2f}{tm_tag} (未达正式入场门槛，正式信号按已结算日线锁定) | "
                            f"盘中 {s1.active_contract} {p1_str} / {s2.active_contract} {p2_str}"
                        )
                else:
                    mtm_open_gross = (float(unrealized_gross_usd) if unrealized_gross_usd is not None else 0.0) + pos * delta_usd
                    intraday_preview_cn = (
                        f"盘中实时估算 Z≈{intraday_z:+.2f}{tm_tag} | 盘中实时浮盈亏约 {mtm_open_gross:+.1f} USD "
                        f"(正式平仓按已结算日线定型) | {s1.active_contract} {p1_str} / {s2.active_contract} {p2_str}"
                    )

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
        "intraday_zscore": intraday_z,
        "intraday_time_bjt": intraday_time_bjt,
        "intraday_preview_cn": intraday_preview_cn,
        "entry_z": best["entry_z"],
        "exit_z": best["exit_z"],
        "stop_z": best["stop_z"],
        "macro_regime": macro_regime,
        "macro_regime_cn": macro_regime_cn,
        "macro_regime_short_cn": macro_regime_short_cn,
        "y2_ema_fast": round(y2_f, 3),
        "y2_ema_slow": round(y2_s, 3),
        "y2_diff_bps": round(y2_diff_bp, 1),
        "dv01_note_cn": "2 ZF : 1 TN 实证平行DV01净敞口仅3.7% (真中性)",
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
        "event_study_win_t10_pct": win_t10,
        "event_study_win_t13_pct": win_t13,
        "event_study_peak_day": peak_day,
        "ou_half_life_days": best["event_study"]["ou_half_life"],
        "spread_tp_sl_cn": spread_tp_sl_cn,
        "lifecycle_cn": lifecycle_cn,
        "catchup_advice_cn": catchup_advice_cn,
        "last_exit_reason": last_exit["reason_cn"] if last_exit else "",
        "recent_entries": list(best.get("entry_events", [])[-5:][::-1]),
        "recent_exits": list(best.get("exit_events", [])[-5:][::-1]),
    }
