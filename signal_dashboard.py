"""Zero-Cost Local Signal Web Dashboard (http://127.0.0.1:8765) with Cloud Single-Source-of-Truth Sync.

Architecture (Zero Cloud/Local Conflict & 100% Feishu Consistency):
- Default mode mirrors the authoritative Cloud snapshot (https://yz18.github.io/ust-live-signals/latest_signals.json),
  so every price, Z-score, macro score, news score, and signal displayed locally matches Feishu 100%.
- Feishu/Webhook alerts are strictly owned by the 24/7 Cloud runner (local dashboard NEVER sends Feishu alerts).
- Includes an explicit '本地即时重算' button when you want right-this-second intraday quotes, complete with an
  automatic side-by-side comparison against the latest Cloud/Feishu snapshot.
"""

from __future__ import annotations

import argparse
import copy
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
from typing import Dict, Tuple
from zoneinfo import ZoneInfo

import requests

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from run_signal_once import generate_live_report, load_config
from src.notifier import dispatch_notifications

BJT = ZoneInfo("Asia/Shanghai")
REPORTS_DIR = BASE_DIR / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"
DEFAULT_CLOUD_URL = "https://yz18.github.io/ust-live-signals/latest_signals.json"
CLOUD_CACHE_TTL_SEC = 30  # Avoid hitting GitHub Pages more than once per 30s on auto polling
LOCAL_FALLBACK_STALE_SEC = 900

_LOCK = threading.RLock()
_REFRESHING = False
_VIEW_MODE = "cloud"  # "cloud" | "local_override"
_LAST_CLOUD_SNAPSHOT: Dict[str, object] | None = None
_LAST_CLOUD_FETCH_TS: float = 0.0
_LAST_CLOUD_ERROR: str = ""
_LAST_NOTIFIED_CLOUD_TS: str = ""
_LAST_LOCAL_REPORT: Dict[str, object] | None = None


def _read_cached_report() -> Dict[str, object] | None:
    latest_path = REPORTS_DIR / "latest_signals.json"
    if latest_path.exists():
        try:
            return json.loads(latest_path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _calc_bjt_age_min(generated_at_bjt: str) -> float:
    try:
        dt = datetime.strptime(generated_at_bjt.strip()[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=BJT)
        return max(0.0, round((datetime.now(BJT) - dt).total_seconds() / 60.0, 1))
    except Exception:
        return 9999.0


def _get_cloud_cfg(cfg: Dict[str, object]) -> Tuple[bool, str, float]:
    dash_cfg = cfg.get("dashboard", {}) or {}
    enabled = bool(dash_cfg.get("cloud_sync_enabled", True))
    url = str(dash_cfg.get("cloud_snapshot_url", "") or DEFAULT_CLOUD_URL).strip()
    stale_warn = float(dash_cfg.get("cloud_sync_stale_warn_min", 80))
    return enabled, url, stale_warn


def _fetch_cloud_snapshot(url: str, force: bool = False, timeout: float = 8.0) -> Tuple[Dict[str, object] | None, str]:
    global _LAST_CLOUD_SNAPSHOT, _LAST_CLOUD_FETCH_TS, _LAST_CLOUD_ERROR
    if not force and _LAST_CLOUD_SNAPSHOT is not None and (time.time() - _LAST_CLOUD_FETCH_TS) <= CLOUD_CACHE_TTL_SEC:
        return copy.deepcopy(_LAST_CLOUD_SNAPSHOT), ""

    sep = "&" if "?" in url else "?"
    req_url = f"{url}{sep}t={int(time.time() * 1000)}"
    try:
        resp = requests.get(
            req_url,
            headers={"Cache-Control": "no-cache", "Pragma": "no-cache", "User-Agent": "UST-Signal-Hub/1.0"},
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict) or "strategy_1" not in data or "generated_at_bjt" not in data:
            raise ValueError("Invalid cloud snapshot schema")
        _LAST_CLOUD_SNAPSHOT = data
        _LAST_CLOUD_FETCH_TS = time.time()
        _LAST_CLOUD_ERROR = ""
        return copy.deepcopy(data), ""
    except Exception as exc:
        err = str(exc)
        _LAST_CLOUD_ERROR = err
        return None, err


def _compare_with_cloud(local_rep: Dict[str, object], cloud_rep: Dict[str, object] | None) -> Tuple[bool, str]:
    if not cloud_rep:
        return False, "暂未获取到云端/飞书最新快照，无法比对"
    cloud_ts = str(cloud_rep.get("generated_at_bjt", ""))
    diffs = []
    labels = [("strategy_1", "策略一(1H)"), ("strategy_2", "策略二(曲线)"), ("strategy_3", "策略三(基本面)")]
    for key, label in labels:
        c_sig = str((cloud_rep.get(key) or {}).get("signal", ""))
        l_sig = str((local_rep.get(key) or {}).get("signal", ""))
        if c_sig != l_sig:
            diffs.append(f"{label}: 飞书={c_sig} vs 本地={l_sig}")
    if not diffs:
        return True, f"✅ 三策略方向与最近一期飞书/云端快照({cloud_ts} BJT)完全一致（盘中实时价格略有浮动属正常）"
    return False, f"⚠️ 盘中方向相对飞书/云端快照({cloud_ts} BJT)已变化: {'; '.join(diffs)}（云端将在下一轮自动更新并推送飞书）"


def _extract_feishu_digest(cloud_rep: Dict[str, object] | None) -> str:
    if not cloud_rep:
        return ""
    sm = cloud_rep.get("sync_meta") or {}
    if isinstance(sm, dict) and sm.get("feishu_digest"):
        return str(sm["feishu_digest"])
    return ""


def _notify_local_only(report: Dict[str, object], cfg: Dict[str, object]) -> None:
    """Trigger local Windows popup/beep only (strictly disables all Feishu/remote webhooks)."""
    allow_local_wh = bool((cfg.get("notifications") or {}).get("local_dashboard_push_webhooks", False))
    dispatch_notifications(
        report,
        cfg,
        force_popup=False,
        disable_popup=False,
        disable_webhooks=(not allow_local_wh),
    )


def _get_dashboard_report(mode: str = "auto") -> Dict[str, object]:
    """Fetch dashboard payload.

    Modes:
      - 'auto': returns authoritative Cloud snapshot (or stays on fresh local override until newer cloud arrives)
      - 'sync_cloud': forces immediate sync with Cloud/Feishu authoritative snapshot
      - 'local_live': runs fresh local calculation (never pushes Feishu) and compares against Cloud/Feishu
    """
    global _REFRESHING, _VIEW_MODE, _LAST_LOCAL_REPORT, _LAST_NOTIFIED_CLOUD_TS
    cfg = load_config()
    cloud_enabled, cloud_url, stale_warn_min = _get_cloud_cfg(cfg)

    with _LOCK:
        # 1) Explicit local live recompute (does NOT push Feishu; shows live comparison vs Cloud/Feishu)
        if mode == "local_live":
            _REFRESHING = True
            try:
                cloud_snap, _ = _fetch_cloud_snapshot(cloud_url, force=False) if cloud_enabled else (None, "")
                report = generate_live_report(use_cache=False)
                _notify_local_only(report, cfg)
                matches, diff_cn = _compare_with_cloud(report, cloud_snap)
                cloud_ts = str(cloud_snap.get("generated_at_bjt", "")) if cloud_snap else ""
                report["local_sync_status"] = {
                    "mode": "local_override",
                    "matches_cloud": matches,
                    "cloud_generated_at_bjt": cloud_ts,
                    "cloud_age_min": _calc_bjt_age_min(cloud_ts) if cloud_ts else None,
                    "feishu_digest": _extract_feishu_digest(cloud_snap),
                    "banner_cn": (
                        f"🔵 本地即时重算 ({report['generated_at_bjt']} BJT · 仅本地展示，绝不推飞书) | {diff_cn}"
                    ),
                }
                report["is_refreshing"] = False
                _VIEW_MODE = "local_override"
                _LAST_LOCAL_REPORT = copy.deepcopy(report)
                return report
            finally:
                _REFRESHING = False

        # 2) Cloud Single-Source-of-Truth Sync (default for 'auto' and 'sync_cloud')
        if cloud_enabled:
            force_cloud = (mode == "sync_cloud")
            cloud_snap, cloud_err = _fetch_cloud_snapshot(cloud_url, force=force_cloud)

            # If user previously clicked 'local_live', keep showing it on auto-poll ONLY until a newer Cloud snapshot arrives
            if (
                mode == "auto"
                and _VIEW_MODE == "local_override"
                and _LAST_LOCAL_REPORT is not None
            ):
                local_ts = str(_LAST_LOCAL_REPORT.get("generated_at_bjt", ""))
                cloud_ts = str(cloud_snap.get("generated_at_bjt", "")) if cloud_snap else ""
                if not cloud_snap or cloud_ts <= local_ts:
                    out = copy.deepcopy(_LAST_LOCAL_REPORT)
                    out["is_refreshing"] = _REFRESHING
                    return out
                # A newer cloud snapshot arrived -> automatically return to authoritative cloud mode
                _VIEW_MODE = "cloud"

            if cloud_snap is not None:
                _VIEW_MODE = "cloud"
                cloud_ts = str(cloud_snap.get("generated_at_bjt", ""))
                age_min = _calc_bjt_age_min(cloud_ts)
                sm = cloud_snap.get("sync_meta") or {}
                cps = cloud_snap.get("cloud_push_status") or {}
                trig = str(sm.get("trigger_event") or cps.get("trigger_event") or "cloud")
                is_stale_cloud = age_min > stale_warn_min

                if is_stale_cloud:
                    status_mode = "cloud_stale_warning"
                    banner_cn = (
                        f"🟡 云端/飞书最新快照停留在 {cloud_ts} BJT（已滞后 {age_min:.0f} 分钟，触发源={trig}）| "
                        f"为防口径冲突当前仍显示云端同源数据；请检查外部定时器或点击右侧「本地即时重算」"
                    )
                else:
                    status_mode = "cloud_synced"
                    banner_cn = (
                        f"🟢 已与云端/飞书 100% 同源同步 | 云端快照: {cloud_ts} BJT（距今 {age_min:.0f} 分钟，触发源={trig}）| "
                        f"飞书由云端单脑推送，本地零冲突"
                    )

                cloud_snap["local_sync_status"] = {
                    "mode": status_mode,
                    "matches_cloud": True,
                    "cloud_generated_at_bjt": cloud_ts,
                    "cloud_age_min": age_min,
                    "cloud_trigger_event": trig,
                    "feishu_digest": _extract_feishu_digest(cloud_snap),
                    "banner_cn": banner_cn,
                }
                cloud_snap["is_refreshing"] = False

                # Persist synced cloud snapshot locally as offline backup and pop local Windows toast on new cloud updates
                try:
                    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
                    (REPORTS_DIR / "latest_signals.json").write_text(
                        json.dumps(cloud_snap, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                except Exception:
                    pass

                if cloud_ts and cloud_ts != _LAST_NOTIFIED_CLOUD_TS:
                    _LAST_NOTIFIED_CLOUD_TS = cloud_ts
                    try:
                        _notify_local_only(cloud_snap, cfg)
                    except Exception:
                        pass

                return cloud_snap

        # 3) Fallback if cloud sync is disabled or temporarily unreachable
        cached = _read_cached_report()
        latest_path = REPORTS_DIR / "latest_signals.json"
        if cached is not None and (time.time() - latest_path.stat().st_mtime) <= LOCAL_FALLBACK_STALE_SEC:
            cached["is_refreshing"] = _REFRESHING
            cached["local_sync_status"] = {
                "mode": "local_fallback",
                "matches_cloud": False,
                "cloud_generated_at_bjt": "",
                "feishu_digest": _extract_feishu_digest(cached),
                "banner_cn": f"🟠 暂无法连接云端看板（{_LAST_CLOUD_ERROR or '已关闭云端同步'}），当前展示本地最近缓存（绝不推飞书）",
            }
            return cached

        _REFRESHING = True
        try:
            report = generate_live_report(use_cache=False)
            _notify_local_only(report, cfg)
            report["local_sync_status"] = {
                "mode": "local_fallback",
                "matches_cloud": False,
                "cloud_generated_at_bjt": "",
                "feishu_digest": "",
                "banner_cn": f"🟠 暂无法连接云端看板（{_LAST_CLOUD_ERROR or '已关闭云端同步'}），已自动降级为本地计算（绝不推飞书）",
            }
            report["is_refreshing"] = False
            return report
        finally:
            _REFRESHING = False


def _background_cloud_poller(interval_sec: int = 180) -> None:
    """Lightweight background poller that syncs new Cloud/Feishu snapshots every 3 minutes."""
    while True:
        try:
            _get_dashboard_report(mode="auto")
        except Exception:
            pass
        time.sleep(interval_sec)


def _render_html() -> str:
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>美债期货实盘信号雷达 (Zero-Cost Signal Hub)</title>
<style>
  body { font-family: "Microsoft YaHei", -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }
  .wrap { max-width: 1280px; margin: 0 auto; }
  .header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; background: #1e293b; padding: 16px 22px; border-radius: 12px; border: 1px solid #334155; margin-bottom: 12px; }
  .title { font-size: 20px; font-weight: 700; color: #f8fafc; }
  .sub { font-size: 13px; color: #94a3b8; margin-top: 4px; }
  .btn-group { display: flex; flex-wrap: wrap; gap: 8px; }
  .btn { background: #2563eb; color: #fff; border: none; padding: 9px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 13px; }
  .btn:hover { background: #1d4ed8; }
  .btn-secondary { background: #334155; color: #e2e8f0; border: 1px solid #475569; }
  .btn-secondary:hover { background: #475569; }
  .sync-bar { padding: 10px 14px; border-radius: 10px; font-size: 13px; line-height: 1.5; margin-bottom: 14px; border: 1px solid #334155; background: #1e293b; }
  .sync-ok { background: #052e16; border-color: #16a34a; color: #bbf7d0; }
  .sync-warn { background: #451a03; border-color: #d97706; color: #fde68a; }
  .sync-local { background: #172554; border-color: #3b82f6; color: #bfdbfe; }
  .feishu-box { background: #0f172a; border: 1px dashed #334155; border-radius: 10px; padding: 10px 14px; margin-bottom: 16px; font-size: 12.5px; color: #cbd5e1; white-space: pre-wrap; line-height: 1.6; display: none; }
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
      <div class="title">美债期货实盘信号雷达 (云端/飞书同源同步 · 本地零冲突)</div>
      <div class="sub" id="metaLine">正在同步云端/飞书最新权威快照...</div>
    </div>
    <div class="btn-group">
      <button class="btn" id="syncCloudBtn" onclick="syncCloudNow()">同步云端/飞书最新</button>
      <button class="btn btn-secondary" id="refreshLocalBtn" onclick="manualLocalRefresh()">本地即时重算(不推飞书)</button>
    </div>
  </div>

  <div class="sync-bar" id="syncBar">正在检查云端与飞书同步状态...</div>
  <div class="feishu-box" id="feishuBox"></div>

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
    <div class="card"><h3>策略二: 5sU10 顺2Y大势回调与事件研究法</h3><img src="/charts/strategy2_curve_event_study.png?v=macro_fou_v2" alt="Strategy 2"></div>
    <div class="card"><h3>策略三: 日度基本面公允价值模型</h3><img src="/charts/strategy3_macro_fundamental.png" alt="Strategy 3"></div>
    <div class="card"><h3>三策略组合与1个月滚动盈亏分布</h3><img src="/charts/portfolio_1month_mandate.png?v=macro_fou_v2" alt="Portfolio"></div>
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

  const ls = d.local_sync_status || {};
  const syncBar = document.getElementById("syncBar");
  if (syncBar) {
    syncBar.className = "sync-bar " + (
      ls.mode === "cloud_synced" ? "sync-ok" :
      ls.mode === "local_override" ? "sync-local" : "sync-warn"
    );
    syncBar.innerText = ls.banner_cn || "🟢 已与云端/飞书同源同步";
  }
  const feishuBox = document.getElementById("feishuBox");
  if (feishuBox) {
    if (ls.feishu_digest) {
      feishuBox.style.display = "block";
      feishuBox.innerText = "📨 最近一期云端飞书推送口径（权威对照）：\\n" + ls.feishu_digest;
    } else {
      feishuBox.style.display = "none";
    }
  }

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
    if (!res.ok) throw new Error("HTTP " + res.status);
    const data = await res.json();
    if (!isManualRefreshing) {
      render(data);
    }
  } catch (e) {
    const ml = document.getElementById("metaLine");
    if (ml && (!latestPayload)) {
      ml.innerText = "加载信号失败 (" + (e && e.message ? e.message : e) + ")，请点击右上角「同步云端/飞书最新」重试。";
    }
  }
}

async function syncCloudNow() {
  if (isManualRefreshing) return;
  isManualRefreshing = true;
  const btn = document.getElementById("syncCloudBtn");
  if (btn) {
    btn.disabled = true;
    btn.innerText = "正在同步云端...";
  }
  try {
    const res = await fetch("/api/sync_cloud?t=" + Date.now(), { cache: "no-store" });
    const data = await res.json();
    render(data);
  } catch (e) {
    document.getElementById("metaLine").innerText = "同步云端失败，请检查网络连接后重试。";
  } finally {
    isManualRefreshing = false;
    if (btn) {
      btn.disabled = false;
      btn.innerText = "同步云端/飞书最新";
    }
  }
}

async function manualLocalRefresh() {
  if (isManualRefreshing) return;
  isManualRefreshing = true;
  const btn = document.getElementById("refreshLocalBtn");
  if (btn) {
    btn.disabled = true;
    btn.innerText = "正在本地重算...";
  }
  document.getElementById("metaLine").innerText = "正在本地并发抓取最新盘中行情（仅本地查看，绝不推飞书），预计 15~35 秒...";
  try {
    const res = await fetch("/api/refresh_local?t=" + Date.now(), { cache: "no-store" });
    const data = await res.json();
    render(data);
  } catch (e) {
    document.getElementById("metaLine").innerText = "本地重算失败，请检查网络连接后重试。";
  } finally {
    isManualRefreshing = false;
    if (btn) {
      btn.disabled = false;
      btn.innerText = "本地即时重算(不推飞书)";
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
            data = _get_dashboard_report(mode="auto")
            self._send_no_cache(200, "application/json; charset=utf-8", json.dumps(data, ensure_ascii=False).encode("utf-8"))
        elif path in ("/api/refresh", "/api/sync_cloud"):
            data = _get_dashboard_report(mode="sync_cloud")
            self._send_no_cache(200, "application/json; charset=utf-8", json.dumps(data, ensure_ascii=False).encode("utf-8"))
        elif path == "/api/refresh_local":
            data = _get_dashboard_report(mode="local_live")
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

    # Immediately sync authoritative Cloud/Feishu snapshot on startup (zero Yahoo delay, 100% consistent with Feishu)
    threading.Thread(target=_get_dashboard_report, kwargs={"mode": "sync_cloud"}, daemon=True).start()

    t = threading.Thread(target=_background_cloud_poller, args=(180,), daemon=True)
    t.start()

    print(f"US Treasury Signal Hub running at {url} (Cloud/Feishu Single-Source Sync, polling every 3 min)")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()


if __name__ == "__main__":
    main()
