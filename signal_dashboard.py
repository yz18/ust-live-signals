"""Zero-Cost Local Auto-Refreshing Signal Web Dashboard (http://127.0.0.1:8765).

Replaces paid TradingView alerts with:
- Automatic background signal refresh every hour at :11 past the hour (after CME/Yahoo 10-min feed delay)
- Instant manual 'Refresh Now' button
- Browser Web Audio + Desktop Notification on signal flips
- Live view of all 3 strategies (H27 contracts + CBOT 32nds), Event Study stats, Macro Factors, and Live Fed/UST News!
"""

from __future__ import annotations

import argparse
import html
import json
import socket
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from run_signal_once import generate_live_report, load_config
from src.notifier import dispatch_notifications

REPORTS_DIR = BASE_DIR / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"
MAX_STALE_SEC = 900  # Refresh automatically if latest_signals.json is older than 15 minutes

_LOCK = threading.RLock()
_REFRESHING = False


def _read_cached_report() -> Dict[str, object] | None:
    latest_path = REPORTS_DIR / "latest_signals.json"
    if latest_path.exists():
        try:
            return json.loads(latest_path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _ensure_latest_report(force_refresh: bool = False) -> Dict[str, object]:
    global _REFRESHING
    latest_path = REPORTS_DIR / "latest_signals.json"

    if not force_refresh:
        cached = _read_cached_report()
        if cached is not None:
            age = time.time() - latest_path.stat().st_mtime
            if _REFRESHING:
                cached["is_refreshing"] = True
                return cached
            if age <= MAX_STALE_SEC:
                cached["is_refreshing"] = False
                return cached

    with _LOCK:
        # Re-check inside lock in case another thread just finished refreshing
        if not force_refresh:
            cached = _read_cached_report()
            if cached is not None and (time.time() - latest_path.stat().st_mtime) <= MAX_STALE_SEC:
                cached["is_refreshing"] = False
                return cached
        _REFRESHING = True
        try:
            report = generate_live_report(use_cache=False)
            cfg = load_config()
            disable_webhooks = not bool((cfg.get("notifications") or {}).get("local_dashboard_push_webhooks", False))
            dispatch_notifications(
                report,
                cfg,
                force_popup=False,
                disable_popup=False,
                disable_webhooks=disable_webhooks,
            )
            report["is_refreshing"] = False
            return report
        finally:
            _REFRESHING = False


def _background_scheduler(refresh_minute: int = 11) -> None:
    last_run_hour_key = ""
    latest_path = REPORTS_DIR / "latest_signals.json"
    while True:
        now = datetime.now()
        hour_key = now.strftime("%Y-%m-%d %H")
        file_stale = (not latest_path.exists()) or ((time.time() - latest_path.stat().st_mtime) > 3600)
        if (now.minute >= refresh_minute and hour_key != last_run_hour_key) or file_stale:
            try:
                _ensure_latest_report(force_refresh=True)
                last_run_hour_key = hour_key
            except Exception:
                pass
        time.sleep(20)


def _render_html() -> str:
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>美债期货实盘信号雷达 (Zero-Cost Signal Hub)</title>
<style>
  body { font-family: "Microsoft YaHei", -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }
  .wrap { max-width: 1280px; margin: 0 auto; }
  .header { display: flex; justify-content: space-between; align-items: center; background: #1e293b; padding: 16px 22px; border-radius: 12px; border: 1px solid #334155; margin-bottom: 18px; }
  .title { font-size: 20px; font-weight: 700; color: #f8fafc; }
  .sub { font-size: 13px; color: #94a3b8; margin-top: 4px; }
  .btn { background: #2563eb; color: #fff; border: none; padding: 10px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; }
  .btn:hover { background: #1d4ed8; }
  .grid3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 18px; }
  .grid2 { display: grid; grid-template-columns: 1.1fr 0.9fr; gap: 16px; margin-bottom: 18px; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 16px; }
  .card h3 { margin: 0 0 10px 0; font-size: 15px; color: #93c5fd; }
  .badge { display: inline-block; padding: 4px 10px; border-radius: 6px; font-weight: 700; font-size: 14px; margin-bottom: 10px; }
  .LONG, .STEEPENER { background: #14532d; color: #86efac; border: 1px solid #22c55e; }
  .SHORT, .FLATTENER { background: #7f1d1d; color: #fca5a5; border: 1px solid #ef4444; }
  .EXIT_ALERT { background: #78350f; color: #fde047; border: 1px solid #f59e0b; }
  .FLAT { background: #334155; color: #cbd5e1; border: 1px solid #64748b; }
  .kv { font-size: 13px; line-height: 1.7; color: #cbd5e1; }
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
  .news-item { border-bottom: 1px solid #334155; padding: 8px 0; font-size: 13px; }
  .news-item:last-child { border-bottom: none; }
  .tag-pos { color: #4ade80; font-weight: 700; }
  .tag-neg { color: #f87171; font-weight: 700; }
  .tag-neu { color: #94a3b8; }
  .charts { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .charts img { width: 100%; border-radius: 10px; border: 1px solid #334155; background: #fff; }
  @media (max-width: 980px) { .grid3, .grid2, .charts { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <div class="title">美债期货实盘信号雷达 (1H技术 + 曲线中性 + 基本面新闻)</div>
      <div class="sub" id="metaLine">正在加载最新信号...</div>
    </div>
    <div>
      <button class="btn" id="refreshBtn" onclick="manualRefresh()">立即刷新实盘信号</button>
    </div>
  </div>

  <div class="grid3" id="cards"></div>

  <div class="card" style="margin-bottom: 18px;">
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

  <div class="charts">
    <div class="card"><h3>策略一: 1小时线技术回测净值</h3><img src="/charts/strategy1_1h_backtest.png" alt="Strategy 1"></div>
    <div class="card"><h3>策略二: 曲线中性与事件研究法</h3><img src="/charts/strategy2_curve_event_study.png" alt="Strategy 2"></div>
    <div class="card"><h3>策略三: 日度基本面公允价值模型</h3><img src="/charts/strategy3_macro_fundamental.png" alt="Strategy 3"></div>
    <div class="card"><h3>三策略组合与1个月滚动盈亏分布</h3><img src="/charts/portfolio_1month_mandate.png" alt="Portfolio"></div>
  </div>
</div>

<script>
let lastSigKey = "";
let isManualRefreshing = false;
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

function playBeep() {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator();
    osc.type = "sine";
    osc.frequency.setValueAtTime(880, ctx.currentTime);
    osc.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.25);
  } catch (e) {}
}

function render(d) {
  latestPayload = d;
  const ys = d.yield_snapshot || {};
  const syncNote = d.is_refreshing ? " [后台正在同步最新行情...]" : "";
  const staleWarn = (d.data_freshness && d.data_freshness.is_stale) ? `⚠️ [${d.data_freshness.reason_cn}] ` : "";
  document.getElementById("metaLine").innerText =
    `${staleWarn}全站统一北京时间: ${d.generated_at_bjt} BJT${syncNote} | 官方收益率(${ys.as_of_bjt || ys.as_of_date || ""}): 2Y=${ys.nom_2y}% 5Y=${ys.nom_5y}% 10Y=${ys.nom_10y}% (实际${ys.real_10y}%) 30Y=${ys.nom_30y}% | ${d.active_contract_note}`;

  const s1 = d.strategy_1, s2 = d.strategy_2, s3 = d.strategy_3;
  const sigKey = `${s1.signal}|${s2.signal}|${s3.signal}`;
  if (lastSigKey && lastSigKey !== sigKey) {
    playBeep();
    if ("Notification" in window && Notification.permission === "granted") {
      new Notification("美债期货信号变化!", { body: `1H:${s1.signal} | 曲线:${s2.signal} | 基本面:${s3.signal}` });
    }
  }
  lastSigKey = sigKey;

  document.getElementById("cards").innerHTML = `
    <div class="card">
      <h3>策略一: 1H量化技术 (${s1.contract})</h3>
      <div class="badge ${s1.badge_class || s1.signal}">${s1.action_cn}</div>
      <div class="kv">
        <div><strong>行情时间:</strong> ${s1.bar_time_bjt}</div>
        <div><strong>最新价格:</strong> ${s1.price_dual}</div>
        <div><strong>保护止损:</strong> ${s1.stop_loss_dual} | <strong>目标均线:</strong> ${s1.take_profit_dual}</div>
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
        <div><strong>当前价差 Z-Score:</strong> ${s2.zscore > 0 ? "+" : ""}${s2.zscore} (入场阈值 ±${s2.entry_z})</div>
        <div><strong>Leg 1 (${s2.leg1_contract} x${s2.leg1_lots}):</strong> ${s2.leg1_price_dual}</div>
        <div><strong>Leg 2 (${s2.leg2_contract} x${s2.leg2_lots}):</strong> ${s2.leg2_price_dual}</div>
        <div><strong>止盈/止损边界:</strong> ${s2.spread_tp_sl_cn || ""}</div>
        <div><strong>事件研究预期:</strong> 回归中位数 ${s2.expected_reversion_days} 天 | T+5胜率 ${s2.event_study_win_t5_pct}% | OU半衰期 ${s2.ou_half_life_days} 天</div>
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
        <div><strong>最新价格:</strong> ${s3.price_dual} | <strong>日线ATR止损:</strong> ${s3.stop_loss_dual}</div>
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
    <div><strong>未来高波动事件预警 (切忌在关键数据前裸仓硬扛):</strong></div>
    ${evHtml}
  `;

  document.getElementById("newsPanel").innerHTML = (d.news.top_headlines || []).slice(0, 7).map(n => {
    const cls = n.score > 0.15 ? "tag-pos" : (n.score < -0.15 ? "tag-neg" : "tag-neu");
    return `<div class="news-item"><span class="${cls}">[${n.label_cn}]</span> (${n.pub_bjt}) <a href="${n.link}" target="_blank" style="color:#e2e8f0;text-decoration:none;">${n.title}</a></div>`;
  }).join("");
}

async function fetchSignals() {
  if (isManualRefreshing) return;
  try {
    const res = await fetch("/api/signals?t=" + Date.now(), { cache: "no-store" });
    const data = await res.json();
    if (!isManualRefreshing) {
      render(data);
    }
  } catch (e) {}
}

async function manualRefresh() {
  if (isManualRefreshing) return;
  isManualRefreshing = true;
  const btn = document.getElementById("refreshBtn");
  if (btn) {
    btn.disabled = true;
    btn.innerText = "正在刷新行情...";
  }
  document.getElementById("metaLine").innerText = "正在并发抓取最新行情与新闻，预计 15~35 秒，请稍候...";
  try {
    const res = await fetch("/api/refresh?t=" + Date.now(), { cache: "no-store" });
    const data = await res.json();
    render(data);
  } catch (e) {
    document.getElementById("metaLine").innerText = "刷新失败，请检查网络连接后重试。";
  } finally {
    isManualRefreshing = false;
    if (btn) {
      btn.disabled = false;
      btn.innerText = "立即刷新实盘信号";
    }
  }
}

if ("Notification" in window && Notification.permission === "default") {
  Notification.requestPermission();
}
fetchSignals();
setInterval(fetchSignals, 60000);
</script>
</body>
</html>"""


class SignalHandler(BaseHTTPRequestHandler):
    def _send_no_cache(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path == "/":
            self._send_no_cache(200, "text/html; charset=utf-8", _render_html().encode("utf-8"))
        elif path == "/api/signals":
            data = _ensure_latest_report(force_refresh=False)
            self._send_no_cache(200, "application/json; charset=utf-8", json.dumps(data, ensure_ascii=False).encode("utf-8"))
        elif path == "/api/refresh":
            data = _ensure_latest_report(force_refresh=True)
            self._send_no_cache(200, "application/json; charset=utf-8", json.dumps(data, ensure_ascii=False).encode("utf-8"))
        elif path.startswith("/charts/"):
            fname = Path(path).name
            fpath = CHARTS_DIR / fname
            if fpath.exists() and fpath.suffix == ".png":
                body = fpath.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def log_message(self, format: str, *args) -> None:
        return  # Keep console clean


class ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
    """Single-instance HTTP server that prevents Windows SO_REUSEADDR multi-bind stacking."""

    allow_reuse_address = False

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def main() -> None:
    parser = argparse.ArgumentParser(description="Start local zero-cost UST Futures Signal Dashboard.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    try:
        srv = ExclusiveThreadingHTTPServer((args.host, args.port), SignalHandler)
    except OSError:
        print(f"[提示] 端口 {args.port} 已有实盘信号服务在运行，无需重复启动，正在为您打开 {url} ...")
        if not args.no_browser:
            webbrowser.open(url)
        return

    cfg = load_config()
    refresh_min = int(cfg.get("dashboard", {}).get("auto_refresh_minute", 11))

    # Refresh in background immediately on startup if file is missing or older than 5 minutes
    latest_path = REPORTS_DIR / "latest_signals.json"
    if (not latest_path.exists()) or ((time.time() - latest_path.stat().st_mtime) > 300):
        threading.Thread(target=_ensure_latest_report, kwargs={"force_refresh": True}, daemon=True).start()

    t = threading.Thread(target=_background_scheduler, args=(refresh_min,), daemon=True)
    t.start()

    print(f"US Treasury Signal Hub running at {url} (Auto-refresh every hour at :{refresh_min:02d})")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()


if __name__ == "__main__":
    main()
