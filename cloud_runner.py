"""24/7 Cloud Hourly Runner & Static Mobile Dashboard Generator (GitHub Actions + GitHub Pages).

Workflow:
1. Restores previous signal state (last_signal_state.json) and signal_history.csv from --prev-state-dir
   so signal-flip detection and historical logs persist across stateless cloud runs.
2. Fetches fresh live market data, official Treasury curves, and RSS news, and runs all 3 strategies.
3. Dispatches mobile/email notifications via GitHub Secrets (Feishu/WeCom/DingTalk/PushPlus/ServerChan/Bark/SMTP).
4. Exports a self-contained mobile-responsive static dashboard into --output-dir (site/).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from run_signal_once import generate_live_report, load_config
from src.notifier import dispatch_notifications

REPORTS_DIR = BASE_DIR / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"
LOGS_DIR = BASE_DIR / "logs"


def _restore_prev_state(prev_dir: Path) -> None:
    if not prev_dir.exists():
        return
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    for fname in ("last_signal_state.json", "signal_history.csv"):
        src = prev_dir / fname
        if src.exists() and src.stat().st_size > 0:
            shutil.copy2(src, LOGS_DIR / fname)


def _read_recent_history(csv_path: Path, limit: int = 20) -> List[Dict[str, str]]:
    if not csv_path.exists():
        return []
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        return rows[-limit:][::-1]
    except Exception:
        return []


def _render_static_html() -> str:
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>美债期货 24/7 云端实盘信号雷达</title>
<style>
  body { font-family: "Microsoft YaHei", -apple-system, BlinkMacSystemFont, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 16px; }
  .wrap { max-width: 1280px; margin: 0 auto; }
  .header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; background: #1e293b; padding: 16px 20px; border-radius: 12px; border: 1px solid #334155; margin-bottom: 16px; }
  .title { font-size: 19px; font-weight: 700; color: #f8fafc; }
  .sub { font-size: 13px; color: #94a3b8; margin-top: 4px; line-height: 1.5; }
  .btn { background: #2563eb; color: #fff; border: none; padding: 10px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 13px; }
  .btn:hover { background: #1d4ed8; }
  .grid3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 16px; }
  .grid2 { display: grid; grid-template-columns: 1.05fr 0.95fr; gap: 14px; margin-bottom: 16px; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 15px; }
  .card h3 { margin: 0 0 10px 0; font-size: 15px; color: #93c5fd; }
  .badge { display: inline-block; padding: 4px 10px; border-radius: 6px; font-weight: 700; font-size: 14px; margin-bottom: 10px; }
  .LONG, .STEEPENER { background: #14532d; color: #86efac; border: 1px solid #22c55e; }
  .SHORT, .FLATTENER { background: #7f1d1d; color: #fca5a5; border: 1px solid #ef4444; }
  .EXIT_ALERT { background: #78350f; color: #fde047; border: 1px solid #f59e0b; }
  .FLAT { background: #334155; color: #cbd5e1; border: 1px solid #64748b; }
  .kv { font-size: 13px; line-height: 1.7; color: #cbd5e1; word-break: break-word; }
  .kv strong { color: #f8fafc; }
  .advice-box { margin-top: 8px; padding: 7px 10px; border-radius: 7px; background: #0f172a; border: 1px solid #334155; font-size: 12.5px; line-height: 1.55; }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
  .tab-btn { background: #0f172a; color: #cbd5e1; border: 1px solid #334155; padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 12.5px; }
  .tab-btn.active { background: #2563eb; color: #fff; border-color: #2563eb; font-weight: 600; }
  .hist-item { border-bottom: 1px solid #334155; padding: 9px 0; font-size: 12.5px; line-height: 1.6; }
  .hist-item:last-child { border-bottom: none; }
  .status-open { background: #14532d; color: #86efac; padding: 1px 6px; border-radius: 4px; font-size: 11px; font-weight: 700; }
  .status-closed { background: #334155; color: #94a3b8; padding: 1px 6px; border-radius: 4px; font-size: 11px; }
  .exit-tag { background: #78350f; color: #fde047; padding: 1px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; }
  .pnl-pos { color: #4ade80; font-weight: 700; }
  .pnl-neg { color: #f87171; font-weight: 700; }
  .news-item { border-bottom: 1px solid #334155; padding: 8px 0; font-size: 13px; line-height: 1.5; }
  .news-item:last-child { border-bottom: none; }
  .tag-pos { color: #4ade80; font-weight: 700; }
  .tag-neg { color: #f87171; font-weight: 700; }
  .tag-neu { color: #94a3b8; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { text-align: left; padding: 7px 6px; border-bottom: 1px solid #334155; }
  th { color: #93c5fd; }
  .charts { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 16px; }
  .charts img { width: 100%; border-radius: 10px; border: 1px solid #334155; background: #fff; }
  @media (max-width: 960px) { .grid3, .grid2, .charts { grid-template-columns: 1fr; } body { padding: 10px; } }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <div class="title">美债期货 24/7 云端实盘信号雷达 (GitHub Actions 每小时自动更新)</div>
      <div class="sub" id="metaLine">正在加载云端最新信号...</div>
    </div>
    <div>
      <button class="btn" onclick="loadData()">刷新页面状态</button>
    </div>
  </div>

  <div class="grid3" id="cards"></div>

  <div class="card" style="margin-bottom: 16px;">
    <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:10px;">
      <h3 style="margin:0;">最近 5 次建仓 &amp; 最近 5 次平仓历史回溯（含触发原因与扣费净盈亏）</h3>
      <div class="tabs" style="margin:0;" id="histTabs">
        <button class="tab-btn active" onclick="setHistFilter('all', this)">全部三策略汇总</button>
        <button class="tab-btn" onclick="setHistFilter('s1', this)">策略一 (1H技术)</button>
        <button class="tab-btn" onclick="setHistFilter('s2', this)">策略二 (曲线中性)</button>
        <button class="tab-btn" onclick="setHistFilter('s3', this)">策略三 (基本面)</button>
      </div>
    </div>
    <div class="grid2" style="margin-bottom:0;">
      <div style="background:#0f172a; border:1px solid #334155; border-radius:10px; padding:12px;">
        <div style="font-weight:700; color:#86efac; margin-bottom:6px; font-size:13.5px;">🟢 最近 5 次建仓信号（含触发原因）</div>
        <div id="entryHistoryPanel" class="kv">加载中...</div>
      </div>
      <div style="background:#0f172a; border:1px solid #334155; border-radius:10px; padding:12px;">
        <div style="font-weight:700; color:#fde047; margin-bottom:6px; font-size:13.5px;">🟠 最近 5 次平仓信号（含离场原因与净盈亏）</div>
        <div id="exitHistoryPanel" class="kv">加载中...</div>
      </div>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <h3>宏观因子拆解与近期高危事件日历 (BJT)</h3>
      <div id="macroPanel" class="kv"></div>
    </div>
    <div class="card">
      <h3>实时美联储 & 美债新闻情绪流 (RSS)</h3>
      <div id="newsPanel"></div>
    </div>
  </div>

  <div class="card">
    <h3>最近云端信号触发历史记录</h3>
    <div style="overflow-x:auto;" id="historyPanel" class="kv"></div>
  </div>

  <div class="charts">
    <div class="card"><h3>策略一: 1小时线技术回测净值</h3><img src="./charts/strategy1_1h_backtest.png" alt="Strategy 1"></div>
    <div class="card"><h3>策略二: 5sU10 顺2Y大势回调与事件研究法</h3><img src="./charts/strategy2_curve_event_study.png?v=macro_fou_v2" alt="Strategy 2"></div>
    <div class="card"><h3>策略三: 日度基本面公允价值模型</h3><img src="./charts/strategy3_macro_fundamental.png" alt="Strategy 3"></div>
    <div class="card"><h3>三策略组合与1个月滚动盈亏分布</h3><img src="./charts/portfolio_1month_mandate.png?v=macro_fou_v2" alt="Portfolio"></div>
  </div>
</div>

<script>
let currentHistFilter = "all";
let latestPayload = null;

function setHistFilter(key, btn) {
  currentHistFilter = key;
  document.querySelectorAll("#histTabs .tab-btn").forEach(b => b.classList.remove("active"));
  if (btn) btn.classList.add("active");
  if (latestPayload) renderTradeHistory(latestPayload);
}

function renderTradeHistory(d) {
  const th = (d.trade_history && d.trade_history[currentHistFilter]) || { entries: [], exits: [] };
  const entries = th.entries || [];
  const exits = th.exits || [];

  document.getElementById("entryHistoryPanel").innerHTML = entries.length === 0
    ? "<div style='color:#94a3b8'>暂无建仓记录</div>"
    : entries.map(e => {
        const stCls = (e.status_cn || "").includes("持仓中") ? "status-open" : "status-closed";
        return `<div class="hist-item">
          <div><strong>${e.time_bjt}</strong> · <span style="color:#93c5fd">${e.strategy_label}</span> · <span class="${stCls}">${e.status_cn || ""}</span></div>
          <div><strong>${e.direction_cn}</strong> (${e.target}) @ ${e.price_desc}</div>
          <div style="color:#94a3b8">触发原因: ${e.reason_cn}</div>
        </div>`;
      }).join("");

  document.getElementById("exitHistoryPanel").innerHTML = exits.length === 0
    ? "<div style='color:#94a3b8'>暂无平仓记录</div>"
    : exits.map(x => {
        const pnlCls = x.net_usd >= 0 ? "pnl-pos" : "pnl-neg";
        const pnlStr = `${x.net_usd >= 0 ? "+" : ""}$${x.net_usd.toFixed(2)}`;
        return `<div class="hist-item">
          <div><strong>${x.time_bjt}</strong> · <span style="color:#93c5fd">${x.strategy_label}</span> · <span class="exit-tag">${x.exit_type_cn}</span> · <span class="${pnlCls}">${pnlStr}</span></div>
          <div><strong>${x.direction_cn}</strong> (${x.target}) @ ${x.price_desc} | 持仓 ${x.hold_desc} (原建仓 ${x.entry_time_bjt})</div>
          <div style="color:#94a3b8">离场原因: ${x.reason_cn}</div>
        </div>`;
      }).join("");
}

function render(d) {
  latestPayload = d;
  const ys = d.yield_snapshot || {};
  const staleWarn = (d.data_freshness && d.data_freshness.is_stale) ? `⚠️ [${d.data_freshness.reason_cn}] ` : "";
  document.getElementById("metaLine").innerText =
    `${staleWarn}全站统一北京时间: ${d.generated_at_bjt} BJT | 官方收益率(${ys.as_of_bjt || ys.as_of_date || ""}): 2Y=${ys.nom_2y}% 5Y=${ys.nom_5y}% 10Y=${ys.nom_10y}% (实际${ys.real_10y}%) 30Y=${ys.nom_30y}% | ${d.active_contract_note}`;

  const s1 = d.strategy_1, s2 = d.strategy_2, s3 = d.strategy_3;
  document.getElementById("cards").innerHTML = `
    <div class="card">
      <h3>策略一: 1H量化技术 (${s1.contract})</h3>
      <div class="badge ${s1.badge_class || s1.signal}">${s1.action_cn}</div>
      <div class="kv">
        <div><strong>行情时间:</strong> ${s1.bar_time_bjt}</div>
        <div><strong>最新价格:</strong> ${s1.price_dual}</div>
        <div><strong>固定挂单止损(锁死):</strong> ${s1.hard_stop_loss_dual ? `${s1.hard_stop_loss_dual} (逆向${s1.hard_stop_32nds || "1'04"} / -$${s1.hard_stop_usd || 1125})` : `开仓即锁死 ±${s1.hard_stop_32nds || "1'04"} (-$${s1.hard_stop_usd || 1125})`}</div>
        <div><strong>动态±3.8σ急杀线:</strong> ${s1.dynamic_stop_loss_dual || s1.stop_loss_dual} | <strong>目标均线:</strong> ${s1.take_profit_dual}</div>
        <div><strong>逻辑:</strong> ${s1.reason_cn}</div>
      </div>
      <div class="advice-box">
        <div><strong>周期跟踪:</strong> ${s1.lifecycle_cn || ""}</div>
        <div><strong>醒来/错过评估:</strong> ${s1.catchup_advice_cn || ""}</div>
      </div>
    </div>
    <div class="card">
      <h3>策略二: 曲线中性 (${s2.pair_label})</h3>
      <div class="badge ${s2.badge_class || s2.signal}">${s2.action_cn}</div>
      <div class="kv">
        <div><strong>行情基准:</strong> ${s2.bar_time_bjt || ""}</div>
        ${s2.macro_regime_cn ? `<div><strong>2Y政策风向:</strong> ${s2.macro_regime_cn}</div>` : ""}
        <div><strong>已结算价差 Z-Score:</strong> ${s2.zscore > 0 ? "+" : ""}${s2.zscore} (顺势入场阈值 ±${s2.entry_z})</div>
        ${s2.intraday_preview_cn ? `<div><strong>盘中实时参考:</strong> <span style="color:#93c5fd">${s2.intraday_preview_cn}</span></div>` : ""}
        <div><strong>Leg 1 (${s2.leg1_contract} x${s2.leg1_lots}):</strong> ${s2.leg1_price_dual}</div>
        <div><strong>Leg 2 (${s2.leg2_contract} x${s2.leg2_lots}):</strong> ${s2.leg2_price_dual}</div>
        <div><strong>止盈/止损边界:</strong> ${s2.spread_tp_sl_cn || ""}</div>
        <div><strong>事件研究预期:</strong> 回归中位数 ${s2.expected_reversion_days} 天 | ${s2.event_study_win_t13_pct ? `T+${s2.event_study_peak_day || 13}峰值胜率 ${s2.event_study_win_t13_pct}%` : `T+5胜率 ${s2.event_study_win_t5_pct}%`} | OU半衰期 ${s2.ou_half_life_days} 天</div>
      </div>
      <div class="advice-box">
        <div><strong>周期跟踪:</strong> ${s2.lifecycle_cn || ""}</div>
        <div><strong>醒来/错过评估:</strong> ${s2.catchup_advice_cn || ""}</div>
      </div>
    </div>
    <div class="card">
      <h3>策略三: 基本面+新闻 (${s3.contract})</h3>
      <div class="badge ${s3.badge_class || s3.signal}">${s3.action_cn}</div>
      <div class="kv">
        <div><strong>行情基准:</strong> ${s3.bar_time_bjt || ""}</div>
        <div><strong>模型得分:</strong> ${s3.macro_score > 0 ? "+" : ""}${s3.macro_score} | <strong>新闻情绪:</strong> ${d.news.aggregate_score > 0 ? "+" : ""}${d.news.aggregate_score} (${d.news.regime_cn})</div>
        <div><strong>已结算收盘价:</strong> ${s3.price_dual} | <strong>日线ATR止损:</strong> ${s3.stop_loss_dual}</div>
        ${s3.intraday_preview_cn ? `<div><strong>盘中实时参考:</strong> <span style="color:#93c5fd">${s3.intraday_preview_cn}</span></div>` : ""}
        <div><strong>10Y收益率 vs 宏观预测:</strong> ${s3.actual_yield_10y}% vs ${s3.fv_yield_10y_pred}%</div>
      </div>
      <div class="advice-box">
        <div><strong>周期跟踪:</strong> ${s3.lifecycle_cn || ""}</div>
        <div><strong>醒来/错过评估:</strong> ${s3.catchup_advice_cn || ""}</div>
      </div>
    </div>
  `;

  renderTradeHistory(d);

  const fb = s3.factor_breakdown || {};
  const rs = d.roll_schedule || {};
  const rollText = rs.roll_banner_cn || d.active_contract_note || "";
  const evHtml = (d.news.upcoming_events || []).map(ev =>
    `<div>• <strong>[${ev.impact}] ${ev.date} ${ev.time_bjt}</strong>: ${ev.event}</div>`
  ).join("");
  document.getElementById("macroPanel").innerHTML = `
    <div><strong>主力换月日程:</strong> ${rollText}</div>
    <hr style="border-color:#334155">
    <div><strong>期限溢价偏离(10Y vs 2Y锚):</strong> ${fb.term_premium_z} | <strong>TIPS实际利率估值(Real Z):</strong> ${fb.real_yield_z}</div>
    <div><strong>跨资产5日残差(Ridge):</strong> ${fb.cross_asset_resid_z} | <strong>机构月末/拍卖日历流:</strong> ${fb.inst_calendar_flow}</div>
    <hr style="border-color:#334155">
    <div><strong>未来高波动事件预警:</strong></div>
    ${evHtml}
  `;

  document.getElementById("newsPanel").innerHTML = (d.news.top_headlines || []).slice(0, 7).map(n => {
    const cls = n.score > 0.15 ? "tag-pos" : (n.score < -0.15 ? "tag-neg" : "tag-neu");
    return `<div class="news-item"><span class="${cls}">[${n.label_cn}]</span> (${n.pub_bjt}) <a href="${n.link}" target="_blank" style="color:#e2e8f0;text-decoration:none;">${n.title}</a></div>`;
  }).join("");

  const hist = d.recent_history || [];
  if (hist.length === 0) {
    document.getElementById("historyPanel").innerText = "暂无历史记录";
  } else {
    const rowsHtml = hist.slice(0, 12).map(r => `
      <tr>
        <td>${r.generated_at_bjt}</td>
        <td>${r.s1_contract}: ${r.s1_signal} (${r.s1_price})</td>
        <td>${r.s2_pair}: ${r.s2_signal} (Z=${r.s2_zscore})</td>
        <td>${r.s3_contract}: ${r.s3_signal} (${r.s3_macro_score})</td>
        <td>${r.news_score}</td>
      </tr>`).join("");
    document.getElementById("historyPanel").innerHTML = `
      <table>
        <thead><tr><th>时间(BJT)</th><th>策略一(1H)</th><th>策略二(曲线)</th><th>策略三(基本面)</th><th>新闻情绪</th></tr></thead>
        <tbody>${rowsHtml}</tbody>
      </table>`;
  }
}

async function loadData() {
  const res = await fetch("./latest_signals.json?t=" + Date.now(), { cache: "no-store" });
  const data = await res.json();
  render(data);
}

loadData();
setInterval(loadData, 60000);
</script>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Cloud hourly UST signal runner & static site generator.")
    parser.add_argument("--output-dir", default="site")
    parser.add_argument("--prev-state-dir", default="prev_site")
    parser.add_argument("--use-cache", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = BASE_DIR / out_dir
    prev_dir = Path(args.prev_state_dir)
    if not prev_dir.is_absolute():
        prev_dir = BASE_DIR / prev_dir

    _restore_prev_state(prev_dir)

    cfg = load_config()
    report = generate_live_report(use_cache=args.use_cache)
    force_push = os.environ.get("FORCE_PUSH", "").strip().lower() in ("1", "true", "yes")
    notif = dispatch_notifications(
        report,
        cfg,
        force_popup=force_push,
        disable_popup=True,
        cloud_mode=True,
        force_push=force_push,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    charts_out = out_dir / "charts"
    charts_out.mkdir(parents=True, exist_ok=True)

    # Attach recent history & safe non-secret push diagnostics for static dashboard & local sync verification
    report["recent_history"] = _read_recent_history(LOGS_DIR / "signal_history.csv", limit=20)
    report["cloud_push_status"] = {
        "feishu_secret_configured": bool(os.environ.get("FEISHU_WEBHOOK_URL", "").strip()),
        "sent_channels": notif["sent_channels"],
        "changed_keys": notif["changed_keys"],
        "trigger_event": os.environ.get("GITHUB_EVENT_NAME", "local"),
    }
    report["sync_meta"] = {
        "source": "cloud",
        "snapshot_id": f"{report['generated_at_bjt'].replace(' ', 'T')}+08:00",
        "trigger_event": os.environ.get("GITHUB_EVENT_NAME", "local"),
        "github_run_id": os.environ.get("GITHUB_RUN_ID", ""),
        "github_run_number": os.environ.get("GITHUB_RUN_NUMBER", ""),
        "feishu_header_tag": notif.get("header_tag", ""),
        "feishu_sent": "feishu" in notif.get("sent_channels", []),
        "feishu_digest": notif.get("digest", ""),
    }
    (out_dir / "latest_signals.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "index.html").write_text(_render_static_html(), encoding="utf-8")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    for fname in ("last_signal_state.json", "signal_history.csv"):
        src = LOGS_DIR / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)

    if CHARTS_DIR.exists():
        for png in CHARTS_DIR.glob("*.png"):
            shutil.copy2(png, charts_out / png.name)

    print("=" * 68)
    print(f"[Cloud Runner] Time(BJT): {report['generated_at_bjt']} | ForcePush={force_push}")
    print(notif["digest"])
    print(f"Changed={notif['changed_keys']} | Channels={notif['sent_channels']}")
    print(f"Static dashboard exported to: {out_dir}")


if __name__ == "__main__":
    main()
