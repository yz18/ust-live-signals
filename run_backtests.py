"""Full Backtest, Event Study, 1-Month Mandate Simulation & Chart Generation Runner."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.data_loader import audit_missing_values, load_all_market_data
from src.strategies.curve_neutral import select_best_curve_strategy
from src.strategies.macro_fundamental import select_best_macro_strategy
from src.strategies.tech_1h import select_best_tech_1h

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

REPORTS_DIR = BASE_DIR / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

ARTIFACT_DIR = Path(r"C:\Users\97748\.gemini\antigravity\brain\a4ecf673-a87c-4bc7-8468-b36fc391fc86")


def rolling_1m_mandate_stats(daily_pnl: pd.Series, window_days: int = 21) -> Dict[str, float]:
    """Evaluate historical 21-trading-day (1-month) rolling live mandate outcomes."""
    s = daily_pnl.dropna()
    if len(s) < window_days + 5:
        return {}
    roll_1m = s.rolling(window_days).sum().dropna()
    return {
        "windows_count": int(len(roll_1m)),
        "median_1m_usd": round(float(roll_1m.median()), 2),
        "mean_1m_usd": round(float(roll_1m.mean()), 2),
        "win_1m_pct": round(100.0 * float((roll_1m > 0).mean()), 1),
        "p05_1m_usd": round(float(np.percentile(roll_1m, 5)), 2),
        "p95_1m_usd": round(float(np.percentile(roll_1m, 95)), 2),
    }


def main() -> None:
    print("[1/5] Loading live US Treasury Futures, Treasury.gov Curves & Cross-Asset Data...")
    mkt = load_all_market_data(use_cache=True)
    audits = [
        audit_missing_values(mkt["treasury_gov"], "Treasury.gov"),
        audit_missing_values(mkt["hourly_futures"]["ZN"], "ZN=F 1h"),
        audit_missing_values(mkt["daily_futures"]["ZN"], "ZN=F 1d"),
    ]
    print("Data Audits:", json.dumps(audits, ensure_ascii=False))

    print("\n[2/5] Evaluating Strategy 1 (1H Technical Strategies on ZN / ZF / ZB)...")
    best_s1, all_s1 = select_best_tech_1h(mkt["hourly_futures"], lots=1)
    print(f"Selected Strategy 1: {best_s1['config'].name}")
    for r in all_s1:
        print(
            f"  - {r['config'].name}: ALL={r['metrics_all']} | IS={r['metrics_is']} | "
            f"OOS={r['metrics_oos']} | 6M={r['metrics_6m']}"
        )

    print("\n[3/5] Evaluating Strategy 2 (DV01-Neutral Curve Spreads + Event Study)...")
    s2_sel = select_best_curve_strategy(mkt["daily_futures"], mkt["treasury_gov"])
    best_s2 = s2_sel["best"]
    print(f"Selected Strategy 2: {best_s2['pair'].label_cn} (entry_z={best_s2['entry_z']})")
    print("Empirical DV01 Table:\n", s2_sel["dv01_table"].to_string(index=False))
    print(
        f"Futures Spread Backtest: ALL={best_s2['metrics_all']} | IS={best_s2['metrics_is']} | "
        f"OOS={best_s2['metrics_oos']} | 6M={best_s2['metrics_6m']}"
    )
    print("Event Study (Tradable Futures Spread, OU half-life =", best_s2["event_study"]["ou_half_life"], "days):")
    print(best_s2["event_study"]["summary_df"].drop(columns=["event_dates"], errors="ignore").to_string(index=False))
    print("Event Study (Official Treasury.gov Cash Yield Spread, OU half-life =", s2_sel["cash_event_study"]["ou_half_life"], "days):")
    print(s2_sel["cash_event_study"]["summary_df"].drop(columns=["event_dates"], errors="ignore").to_string(index=False))

    es_fut_tbl = best_s2["event_study"]["summary_df"].drop(columns=["event_dates"], errors="ignore").copy()
    es_fut_tbl["series_type"] = "Futures_DV01_Spread_USD"
    es_cash_tbl = s2_sel["cash_event_study"]["summary_df"].drop(columns=["event_dates"], errors="ignore").copy()
    es_cash_tbl["series_type"] = "TreasuryGov_Cash_Yield_bps"
    pd.concat([es_fut_tbl, es_cash_tbl], ignore_index=True).to_csv(
        REPORTS_DIR / "event_study_table.csv", index=False, encoding="utf-8-sig"
    )

    print("\n[4/5] Evaluating Strategy 3 (Fixed-Income Valuation, Institutional Flow & Macro Residual)...")
    best_s3, all_s3 = select_best_macro_strategy(mkt["daily_raw"], mkt["daily_futures"], mkt["treasury_gov"], lots=1)
    print(f"Selected Strategy 3: {best_s3['config'].name}")
    for r in all_s3:
        print(
            f"  - {r['config'].name}: ALL={r['metrics_all']} | IS={r['metrics_is']} | "
            f"OOS={r['metrics_oos']} | 6M={r['metrics_6m']}"
        )

    s1_daily = best_s1["df"]["net_pnl"].resample("1D").sum()
    s1_daily.index = s1_daily.index.tz_localize(None)
    s2_daily = best_s2["df"]["net_pnl"].copy()
    s3_daily = best_s3["df"]["net_pnl"].copy()

    comb_df = pd.DataFrame({"S1_Tech1H": s1_daily, "S2_CurveNeutral": s2_daily, "S3_Macro": s3_daily}).dropna(how="all").fillna(0.0)
    start_common = max(s1_daily[s1_daily != 0].index.min(), s2_daily.index.min(), s3_daily.index.min())
    comb_active = comb_df[comb_df.index >= start_common].copy()
    comb_active = comb_active[comb_active.index.day_of_week < 5]
    comb_active["Portfolio_Total"] = comb_active["S1_Tech1H"] + comb_active["S2_CurveNeutral"] + comb_active["S3_Macro"]

    m_port = float(comb_active["Portfolio_Total"].mean())
    s_port = float(comb_active["Portfolio_Total"].std(ddof=1))
    port_sharpe = (m_port / s_port) * np.sqrt(252.0) if s_port > 1e-9 else 0.0
    port_eq = comb_active["Portfolio_Total"].cumsum()
    port_mdd = float((port_eq - port_eq.cummax()).min())
    corr_mat = comb_active[["S1_Tech1H", "S2_CurveNeutral", "S3_Macro"]].corr().round(3)

    mandate_stats = {
        "S1_Tech1H": rolling_1m_mandate_stats(comb_active["S1_Tech1H"]),
        "S2_CurveNeutral": rolling_1m_mandate_stats(comb_active["S2_CurveNeutral"]),
        "S3_Macro": rolling_1m_mandate_stats(comb_active["S3_Macro"]),
        "Portfolio_Total": rolling_1m_mandate_stats(comb_active["Portfolio_Total"]),
    }

    print("\n[5/5] Portfolio Correlation & Rolling 1-Month (21-Day) Mandate Simulation:")
    print("Correlation Matrix:\n", corr_mat)
    print(f"Combined Net PnL (since {str(start_common)[:10]}): ${port_eq.iloc[-1]:.2f} | Sharpe: {port_sharpe:.2f} | MaxDD: ${port_mdd:.2f}")
    print("Rolling 1-Month Mandate Stats:", json.dumps(mandate_stats, indent=2, ensure_ascii=False))

    # ---------------- Generate 4 High-Resolution Charts ----------------
    # Chart 1: Strategy 1 (1H Technical)
    df1 = best_s1["df"].iloc[160:].copy()
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=False, gridspec_kw={"height_ratios": [1.3, 1]})
    axes[0].plot(df1.index, df1["cum_net_usd"], color="#1f77b4", lw=1.8, label="策略1 1小时线累计净收益 (扣除成本, USD)")
    axes[0].axvline(pd.Timestamp("2025-09-01", tz="UTC"), color="#d62728", ls="--", lw=1.2, label="样本外切分点 (2025-09-01)")
    axes[0].fill_between(df1.index, df1["cum_net_usd"], 0, alpha=0.12, color="#1f77b4")
    axes[0].set_title(f"策略一: {best_s1['config'].name} 1小时级别净值曲线 (1手 {best_s1['spec'].active_contract})", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("累计净盈亏 (USD)")
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.3)

    # Bottom panel: Recent 60 days price + 72H Bollinger Channel
    df1_recent = df1.tail(1200)
    axes[1].plot(df1_recent.index, df1_recent["close"], color="#333333", lw=1.1, label="滚续调整价格")
    axes[1].plot(df1_recent.index, df1_recent["bb_mean"], color="#ff7f0e", lw=1.1, label="72H 滚动均线")
    axes[1].plot(df1_recent.index, df1_recent["bb_upper"], color="#d62728", ls="--", lw=0.9, label=f"+{best_s1['config'].param_a:.1f}σ 做空通道")
    axes[1].plot(df1_recent.index, df1_recent["bb_lower"], color="#2ca02c", ls="--", lw=0.9, label=f"-{best_s1['config'].param_a:.1f}σ 做多通道")
    axes[1].set_title("近60天 1小时线通道与实盘入场边界示例", fontsize=11)
    axes[1].set_ylabel("期货价格 (点数)")
    axes[1].legend(loc="upper left", ncol=2, fontsize=8.5)
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    c1_path = CHARTS_DIR / "strategy1_1h_backtest.png"
    fig.savefig(c1_path, dpi=150)
    plt.close(fig)

    # Chart 2: Strategy 2 (4-panel Event Study & Curve Neutral Backtest)
    df2 = best_s2["df"]
    traj_dict = best_s2["event_study"]["trajectories"]
    if best_s2["entry_z"] in traj_dict:
        es_traj = traj_dict[best_s2["entry_z"]]
    else:
        es_traj = next(iter(traj_dict.values()))

    rev_dict = best_s2["event_study"]["reversion_distributions"]
    if best_s2["entry_z"] in rev_dict:
        rev_dist = rev_dict[best_s2["entry_z"]]
    else:
        rev_dist = next(iter(rev_dict.values()))

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5))
    axes[0, 0].plot(df2.index, df2["zscore"], color="#1f77b4", lw=1.0, label="20日滚动Z-Score")
    axes[0, 0].axhline(best_s2["entry_z"], color="#d62728", ls="--", lw=1.0, label=f"顺势入场门槛 ±{best_s2['entry_z']}")
    axes[0, 0].axhline(-best_s2["entry_z"], color="#d62728", ls="--", lw=1.0)
    axes[0, 0].axhline(0, color="black", lw=0.7, alpha=0.5)
    axes[0, 0].set_title(f"A. {best_s2['pair'].label_cn} 价差Z-Score", fontweight="bold")
    axes[0, 0].legend(loc="upper right", fontsize=8.5)
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(es_traj["k"], es_traj["mean_reversion_pnl"], color="#16a34a", lw=2.2, marker="o", ms=3.8, label="顺2Y政策触发回归收益 (USD)")
    axes[0, 1].fill_between(es_traj["k"], es_traj["ci95_low"], es_traj["ci95_high"], color="#16a34a", alpha=0.20, label="95% 置信区间")
    if "counter_mean_pnl" in es_traj.columns:
        axes[0, 1].plot(es_traj["k"], es_traj["counter_mean_pnl"], color="#ef4444", ls="--", lw=1.4, marker="x", ms=3.5, alpha=0.80, label="被过滤的逆政策假信号 (对照)")
    axes[0, 1].axvline(0, color="#d62728", ls="--", lw=1.1, label="极值触发日 T=0")
    axes[0, 1].axhline(0, color="black", lw=0.7, alpha=0.5)
    axes[0, 1].set_title(f"B. 事件研究法: 顺2Y大势 |Z|>={best_s2['entry_z']} 触发后 [-5, +15]日回归", fontweight="bold")
    axes[0, 1].set_xlabel("相对触发日天数 (T+k)")
    axes[0, 1].set_ylabel("方向修正后累积回归 (USD)")
    axes[0, 1].legend(loc="upper left", fontsize=8.0)
    axes[0, 1].grid(alpha=0.3)

    bins = np.arange(0.5, max(rev_dist) + 1.5, 1.0)
    axes[1, 0].hist(rev_dist, bins=bins, color="#9467bd", alpha=0.75, edgecolor="white", label="回归穿零所需交易日")
    axes[1, 0].axvline(np.median(rev_dist), color="#d62728", ls="--", lw=1.6, label=f"中位数={np.median(rev_dist):.1f}天 | 均值={np.mean(rev_dist):.1f}天")
    axes[1, 0].set_title("C. 事件回归所需时间分布 (穿零回归天数)", fontweight="bold")
    axes[1, 0].set_xlabel("回归所需交易日")
    axes[1, 0].set_ylabel("历史事件次数")
    axes[1, 0].legend(loc="upper right", fontsize=8.5)
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(df2.index, df2["cum_net_usd"], color="#ff7f0e", lw=1.8, label="扣双边成本净收益 (USD)")
    axes[1, 1].axvline(pd.Timestamp("2025-01-01"), color="#d62728", ls="--", lw=1.1, label="样本外切分 (2025-01-01)")
    axes[1, 1].set_title(f"D. MACRO_MR_FOU_5sU10 双边扣费净值 (成本 ${best_s2['rt_cost_total']:.0f}/组)", fontweight="bold")
    axes[1, 1].set_ylabel("累计净盈亏 (USD)")
    axes[1, 1].legend(loc="upper left", fontsize=8.5)
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    c2_path = CHARTS_DIR / "strategy2_curve_event_study.png"
    fig.savefig(c2_path, dpi=150)
    plt.close(fig)

    # Chart 3: Strategy 3 (Daily Macro Fundamental)
    df3 = best_s3["df"]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    axes[0].plot(df3.index, df3["cum_net_usd"], color="#2ca02c", lw=1.8, label="策略3 基本面宏观策略累计净收益 (USD)")
    axes[0].axvline(pd.Timestamp("2025-01-01"), color="#d62728", ls="--", lw=1.2, label="样本外切分 (2025-01-01)")
    axes[0].fill_between(df3.index, df3["cum_net_usd"], 0, alpha=0.12, color="#2ca02c")
    axes[0].set_title(f"策略三: {best_s3['config'].name} 日度基本面量化净值 (1手 {best_s3['spec'].active_contract})", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("累计净盈亏 (USD)")
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.3)

    axes[1].plot(df3.index, df3["signal_score"], color="#1f77b4", lw=1.0, label="基本面综合因子得分 (期限溢价+实际利率+机构日历+宏观残差)")
    axes[1].axhline(best_s3["config"].entry_thresh, color="#2ca02c", ls="--", lw=1.0, label=f"做多美债阈值 +{best_s3['config'].entry_thresh:.2f}")
    axes[1].axhline(-best_s3["config"].entry_thresh, color="#d62728", ls="--", lw=1.0, label=f"做空美债阈值 -{best_s3['config'].entry_thresh:.2f}")
    axes[1].axhline(0, color="black", lw=0.6, alpha=0.5)
    axes[1].set_ylabel("因子得分")
    axes[1].legend(loc="upper left", fontsize=8.5)
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    c3_path = CHARTS_DIR / "strategy3_macro_fundamental.png"
    fig.savefig(c3_path, dpi=150)
    plt.close(fig)

    # Chart 4: Combined 3-Strategy Portfolio & 1-Month Mandate Distribution
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.4, 1]})
    axes[0].plot(comb_active.index, comb_active["S1_Tech1H"].cumsum(), lw=1.2, alpha=0.85, label="策略1 (1H技术)")
    axes[0].plot(comb_active.index, comb_active["S2_CurveNeutral"].cumsum(), lw=1.2, alpha=0.85, label="策略2 (曲线中性)")
    axes[0].plot(comb_active.index, comb_active["S3_Macro"].cumsum(), lw=1.2, alpha=0.85, label="策略3 (日度基本面)")
    axes[0].plot(comb_active.index, port_eq, color="black", lw=2.2, label=f"三策略组合 (Sharpe={port_sharpe:.2f})")
    axes[0].set_title("三策略小仓位组合净值对比 (2024-07 至 2026-12)", fontweight="bold")
    axes[0].set_ylabel("累计净盈亏 (USD)")
    axes[0].legend(loc="upper left", fontsize=8.5)
    axes[0].grid(alpha=0.3)

    roll_1m_port = comb_active["Portfolio_Total"].rolling(21).sum().dropna()
    axes[1].hist(roll_1m_port, bins=24, color="#1f77b4", alpha=0.75, edgecolor="white")
    axes[1].axvline(0, color="black", lw=1.2, ls="-")
    axes[1].axvline(roll_1m_port.median(), color="#d62728", lw=1.6, ls="--", label=f"1个月中位数=${roll_1m_port.median():.0f} | 胜率={(roll_1m_port>0).mean()*100:.1f}%")
    axes[1].set_title("滚动1个月(21交易日)实盘盈亏分布", fontweight="bold")
    axes[1].set_xlabel("单月净盈亏 (USD)")
    axes[1].set_ylabel("滚动窗口数")
    axes[1].legend(loc="upper left", fontsize=8.5)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    c4_path = CHARTS_DIR / "portfolio_1month_mandate.png"
    fig.savefig(c4_path, dpi=150)
    plt.close(fig)

    if ARTIFACT_DIR.exists():
        for cp in [c1_path, c2_path, c3_path, c4_path]:
            shutil.copy2(cp, ARTIFACT_DIR / cp.name)

    summary = {
        "data_audits": audits,
        "strategy_1": {
            "selected": best_s1["config"].name,
            "symbol": best_s1["config"].symbol,
            "active_contract": best_s1["spec"].active_contract,
            "metrics_all": best_s1["metrics_all"],
            "metrics_is": best_s1["metrics_is"],
            "metrics_oos": best_s1["metrics_oos"],
            "metrics_6m": best_s1["metrics_6m"],
            "candidates": [
                {
                    "name": r["config"].name,
                    "all": r["metrics_all"],
                    "is": r["metrics_is"],
                    "oos": r["metrics_oos"],
                    "m6": r["metrics_6m"],
                }
                for r in all_s1
            ],
        },
        "strategy_2": {
            "selected_pair": best_s2["pair"].pair_id,
            "label_cn": best_s2["pair"].label_cn,
            "entry_z": best_s2["entry_z"],
            "exit_z": best_s2["exit_z"],
            "stop_z": best_s2["stop_z"],
            "rt_cost_total_usd": best_s2["rt_cost_total"],
            "margin_est_usd": best_s2["margin_est_usd"],
            "metrics_all": best_s2["metrics_all"],
            "metrics_is": best_s2["metrics_is"],
            "metrics_oos": best_s2["metrics_oos"],
            "metrics_6m": best_s2["metrics_6m"],
            "ou_half_life_futures_days": best_s2["event_study"]["ou_half_life"],
            "ou_half_life_cash_days": s2_sel["cash_event_study"]["ou_half_life"],
            "dv01_table": s2_sel["dv01_table"].to_dict(orient="records"),
            "event_study_futures": best_s2["event_study"]["summary_df"].drop(columns=["event_dates"], errors="ignore").to_dict(orient="records"),
            "event_study_cash": s2_sel["cash_event_study"]["summary_df"].drop(columns=["event_dates"], errors="ignore").to_dict(orient="records"),
            "all_pairs_summary": [
                {
                    "pair_id": c["pair"].pair_id,
                    "entry_z": c["entry_z"],
                    "all": c["metrics_all"],
                    "is": c["metrics_is"],
                    "oos": c["metrics_oos"],
                    "m6": c["metrics_6m"],
                }
                for c in s2_sel["all_candidates"]
            ],
        },
        "strategy_3": {
            "selected": best_s3["config"].name,
            "symbol": best_s3["config"].symbol,
            "active_contract": best_s3["spec"].active_contract,
            "metrics_all": best_s3["metrics_all"],
            "metrics_is": best_s3["metrics_is"],
            "metrics_oos": best_s3["metrics_oos"],
            "metrics_6m": best_s3["metrics_6m"],
            "candidates": [
                {
                    "name": r["config"].name,
                    "all": r["metrics_all"],
                    "is": r["metrics_is"],
                    "oos": r["metrics_oos"],
                    "m6": r["metrics_6m"],
                }
                for r in all_s3
            ],
        },
        "portfolio": {
            "start_date": str(start_common)[:10],
            "net_usd": round(float(port_eq.iloc[-1]), 2),
            "sharpe": round(float(port_sharpe), 2),
            "max_dd_usd": round(float(port_mdd), 2),
            "correlation": corr_mat.to_dict(),
            "rolling_1m_mandate": mandate_stats,
        },
    }
    (REPORTS_DIR / "backtest_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nSaved backtest_summary.json, event_study_table.csv, and 4 PNG charts successfully.")


if __name__ == "__main__":
    main()
