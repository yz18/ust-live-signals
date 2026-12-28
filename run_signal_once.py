"""Live Single-Pass US Treasury Signal Generator (H27 Active Contracts).

Fetches fresh 1H + 1D futures, Treasury.gov curves, cross-asset macro indicators, and live RSS news,
computes actionable signals for all 3 strategies, logs to logs/signal_history.csv, saves
reports/latest_signals.json, and dispatches Windows/Webhook/Email alerts on signal changes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict
from zoneinfo import ZoneInfo

import yaml

BJT = ZoneInfo("Asia/Shanghai")

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.contracts import get_roll_schedule_info, ny_date_to_bjt_settle
from src.data_loader import load_all_market_data
from src.news_sentiment import fetch_live_macro_news
from src.notifier import dispatch_notifications
from src.strategies.curve_neutral import extract_live_curve_signal, select_best_curve_strategy
from src.strategies.macro_fundamental import extract_live_macro_signal, select_best_macro_strategy
from src.strategies.tech_1h import extract_live_tech_1h_signal, select_best_tech_1h

REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)


def _deep_merge(base: Dict[str, object], override: Dict[str, object]) -> Dict[str, object]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config() -> Dict[str, object]:
    cfg_path = BASE_DIR / "config.yaml"
    cfg: Dict[str, object] = {}
    if cfg_path.exists():
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    local_path = BASE_DIR / "config.local.yaml"
    if local_path.exists():
        local_cfg = yaml.safe_load(local_path.read_text(encoding="utf-8")) or {}
        if isinstance(local_cfg, dict):
            cfg = _deep_merge(cfg, local_cfg)
    return cfg


def generate_live_report(use_cache: bool = False) -> Dict[str, object]:
    cfg = load_config()
    mkt = load_all_market_data(use_cache=use_cache, hourly_ttl_sec=180, daily_ttl_sec=900)
    news_info = fetch_live_macro_news(max_items=15)

    s1_cfg = cfg.get("strategy_1_tech_1h", {})
    pref_sym = str(s1_cfg.get("symbol", "TN")).upper()
    best_s1, all_s1 = select_best_tech_1h(
        mkt["hourly_futures"], lots=int(s1_cfg.get("lots", 1)), prefer_symbol=pref_sym
    )
    # Prefer the configured contract's Bollinger MeanRev run so primary display stays consistent
    pref_runs = [r for r in all_s1 if r["config"].symbol == pref_sym and r["config"].mode == "bollinger_meanrev"]
    primary_s1 = pref_runs[0] if pref_runs else best_s1
    s1_sig = extract_live_tech_1h_signal(primary_s1)

    comp_sym = "ZN" if pref_sym == "TN" else ("ZF" if pref_sym == "ZN" else "TN")
    comp_runs = [r for r in all_s1 if r["config"].symbol == comp_sym and r["config"].mode == "bollinger_meanrev"]
    if comp_runs:
        comp_sig = extract_live_tech_1h_signal(comp_runs[0])
        s1_sig["reason_cn"] += (
            f" | 另{comp_sig['contract']}: {comp_sig['action_cn']} (BB_Z={comp_sig['bb_z']:+.2f}, 现价{comp_sig['price_dual']})"
        )

    s2_sel = select_best_curve_strategy(mkt["daily_futures"], mkt["treasury_gov"])
    s2_sig = extract_live_curve_signal(s2_sel, hourly_futures=mkt["hourly_futures"])

    s3_cfg = cfg.get("strategy_3_macro_fundamental", {})
    s3_pref_sym = str(s3_cfg.get("symbol", "TN")).upper()
    best_s3, _ = select_best_macro_strategy(
        mkt["daily_raw"],
        mkt["daily_futures"],
        mkt["treasury_gov"],
        lots=int(s3_cfg.get("lots", 1)),
        prefer_symbol=s3_pref_sym,
    )
    s3_sig = extract_live_macro_signal(best_s3, news_info, hourly_futures=mkt["hourly_futures"])

    # Latest yield curve snapshot from Treasury.gov
    tgov = mkt["treasury_gov"]
    tgov_clean = tgov.dropna(subset=["nom_10y"])
    last_y = tgov_clean.iloc[-1]
    as_of_ny = str(tgov_clean.index[-1])[:10]
    ys_bjt = ny_date_to_bjt_settle(as_of_ny)
    yield_snapshot = {
        "as_of_date": as_of_ny,
        "as_of_bjt": f"{ys_bjt['short_bjt']} (美东{as_of_ny[5:]}官方收盘)",
        "nom_2y": round(float(last_y.get("nom_2y", float("nan"))), 3),
        "nom_5y": round(float(last_y.get("nom_5y", float("nan"))), 3),
        "nom_10y": round(float(last_y.get("nom_10y", float("nan"))), 3),
        "nom_30y": round(float(last_y.get("nom_30y", float("nan"))), 3),
        "real_10y": round(float(last_y.get("real_10y", float("nan"))), 3),
        "be_10y": round(float(last_y.get("be_10y", float("nan"))), 3),
        "spread_5s10s_bps": round(float(last_y.get("spread_5s10s_bps", float("nan"))), 1),
        "spread_10s30s_bps": round(float(last_y.get("spread_10s30s_bps", float("nan"))), 1),
    }

    all_entries = sorted(
        list(s1_sig.get("recent_entries", []))
        + list(s2_sig.get("recent_entries", []))
        + list(s3_sig.get("recent_entries", [])),
        key=lambda x: str(x.get("sort_ts", "")),
        reverse=True,
    )[:5]
    all_exits = sorted(
        list(s1_sig.get("recent_exits", []))
        + list(s2_sig.get("recent_exits", []))
        + list(s3_sig.get("recent_exits", [])),
        key=lambda x: str(x.get("sort_ts", "")),
        reverse=True,
    )[:5]

    roll_info = get_roll_schedule_info()
    freshness = mkt.get("freshness", {"is_stale": False, "latest_1h_age_min": 0.0, "reason_cn": ""})
    report = {
        "generated_at_bjt": datetime.now(BJT).strftime("%Y-%m-%d %H:%M:%S"),
        "active_contract_note": roll_info["roll_banner_cn"],
        "roll_schedule": roll_info,
        "data_freshness": freshness,
        "yield_snapshot": yield_snapshot,
        "strategy_1": s1_sig,
        "strategy_2": s2_sig,
        "strategy_3": s3_sig,
        "trade_history": {
            "all": {"entries": all_entries, "exits": all_exits},
            "s1": {"entries": s1_sig.get("recent_entries", []), "exits": s1_sig.get("recent_exits", [])},
            "s2": {"entries": s2_sig.get("recent_entries", []), "exits": s2_sig.get("recent_exits", [])},
            "s3": {"entries": s3_sig.get("recent_entries", []), "exits": s3_sig.get("recent_exits", [])},
        },
        "news": news_info,
    }
    (REPORTS_DIR / "latest_signals.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if not freshness.get("is_stale", False):
        csv_path = LOGS_DIR / "signal_history.csv"
        write_header = not csv_path.exists()
        with csv_path.open("a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(
                    [
                        "generated_at_bjt",
                        "s1_contract",
                        "s1_signal",
                        "s1_price",
                        "s2_pair",
                        "s2_signal",
                        "s2_zscore",
                        "s3_contract",
                        "s3_signal",
                        "s3_macro_score",
                        "news_score",
                    ]
                )
            w.writerow(
                [
                    report["generated_at_bjt"],
                    s1_sig["contract"],
                    s1_sig["signal"],
                    s1_sig["price"],
                    s2_sig["pair_id"],
                    s2_sig["signal"],
                    s2_sig["zscore"],
                    s3_sig["contract"],
                    s3_sig["signal"],
                    s3_sig["macro_score"],
                    news_info["aggregate_score"],
                ]
            )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate live US Treasury Futures signals.")
    parser.add_argument("--use-cache", action="store_true", help="Allow recent cached data")
    parser.add_argument("--force-popup", action="store_true", help="Force notification dispatch")
    parser.add_argument("--no-popup", action="store_true", help="Disable Windows toast/beep")
    parser.add_argument(
        "--allow-webhooks",
        action="store_true",
        help="Explicitly allow local run to send Feishu/WeCom/DingTalk webhooks (off by default to avoid cloud conflicts)",
    )
    args = parser.parse_args()

    cfg = load_config()
    report = generate_live_report(use_cache=args.use_cache)
    allow_local_wh = bool((cfg.get("notifications") or {}).get("local_dashboard_push_webhooks", False))
    disable_webhooks = not (args.allow_webhooks or allow_local_wh)
    notif = dispatch_notifications(
        report,
        cfg,
        force_popup=args.force_popup,
        disable_popup=args.no_popup,
        disable_webhooks=disable_webhooks,
    )

    print("=" * 72)
    print(f"美债期货实盘信号雷达 | 生成时间(BJT): {report['generated_at_bjt']}")
    print(report["active_contract_note"])
    print("=" * 72)
    print(notif["digest"])
    print("-" * 72)
    ys = report["yield_snapshot"]
    print(
        f"官方美债收益率曲线 ({ys['as_of_date']}): 2Y={ys['nom_2y']}% | 5Y={ys['nom_5y']}% | "
        f"10Y={ys['nom_10y']}% (TIPS实际={ys['real_10y']}%, 盈亏平衡={ys['be_10y']}%) | 30Y={ys['nom_30y']}%"
    )
    print(f"策略1详情: {report['strategy_1']['reason_cn']}")
    print(f"策略2详情: Leg1={report['strategy_2']['leg1_contract']} @ {report['strategy_2']['leg1_price_dual']} | Leg2={report['strategy_2']['leg2_contract']} @ {report['strategy_2']['leg2_price_dual']}")
    print(f"策略3因子拆解: {report['strategy_3']['factor_breakdown']}")
    if report["news"]["upcoming_events"]:
        print("近期高危宏观事件日历 (北京时间):")
        for ev in report["news"]["upcoming_events"]:
            print(f"  * [{ev['impact']}] {ev['date']} {ev['time_bjt']} - {ev['event']}")
    print(f"通知渠道状态: changed={notif['changed_keys']} | sent={notif['sent_channels']}")


if __name__ == "__main__":
    main()
