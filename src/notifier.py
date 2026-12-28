"""Multi-channel zero-cost signal notification module (Local Windows + 24/7 Cloud).

Supports:
1. Out-of-the-box Windows Native Toast/Balloon Popup + Audio Alert (via PowerShell).
2. Feishu (飞书), WeCom (企业微信), DingTalk (钉钉) Custom Group Bot Webhooks.
3. Personal WeChat without group chats: PushPlus (pushplus.plus) & Server酱 (sct.ftqq.com).
4. iPhone Native Push: Bark (day.app).
5. Optional SMTP Email.
6. Reads secrets from environment variables first (for GitHub Actions Secrets), falling back to config.yaml.
7. State deduplication in logs/last_signal_state.json + twice-daily cloud briefing at 09:xx & 21:xx BJT.
"""

from __future__ import annotations

import json
import os
import smtplib
import subprocess
import sys
from datetime import datetime
from email.mime.text import MIMEText
from pathlib import Path
from typing import Dict, List
from zoneinfo import ZoneInfo

import requests

BJT = ZoneInfo("Asia/Shanghai")
BASE_DIR = Path(__file__).resolve().parent.parent
STATE_FILE = BASE_DIR / "logs" / "last_signal_state.json"
LOCAL_UI_STATE_FILE = BASE_DIR / "logs" / "local_ui_state.json"
STATE_FILE.parent.mkdir(parents=True, exist_ok=True)


def _load_last_state(state_file: Path = STATE_FILE) -> Dict[str, str]:
    if state_file.exists():
        try:
            return json.loads(state_file.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_state(state: Dict[str, str], state_file: Path = STATE_FILE) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _windows_notify(title: str, message: str, popup: bool = True, beep: bool = True) -> None:
    if sys.platform != "win32":
        return
    if beep:
        try:
            import winsound

            winsound.MessageBeep(winsound.MB_ICONASTERISK)
        except Exception:
            pass
    if popup:
        safe_title = title.replace("'", "''").replace('"', "")
        safe_msg = message.replace("'", "''").replace('"', "").replace("\n", " | ")[:220]
        ps_cmd = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$n = New-Object System.Windows.Forms.NotifyIcon; "
            "$n.Icon = [System.Drawing.SystemIcons]::Information; "
            "$n.Visible = $true; "
            f"$n.ShowBalloonTip(8000, '{safe_title}', '{safe_msg}', [System.Windows.Forms.ToolTipIcon]::Info); "
            "Start-Sleep -Seconds 2; $n.Dispose()"
        )
        try:
            subprocess.Popen(
                ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_cmd],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            pass


def _post_json(url: str, payload: Dict[str, object]) -> bool:
    try:
        r = requests.post(url, json=payload, timeout=10)
        if r.status_code >= 300:
            print(f"[Notifier Error] HTTP {r.status_code}: {r.text[:200]}", file=sys.stderr)
            return False
        try:
            js = r.json()
            if isinstance(js, dict):
                for key in ("code", "StatusCode", "errcode"):
                    if key in js and int(js[key]) != 0:
                        print(f"[Notifier Error] Webhook rejected payload: {js}", file=sys.stderr)
                        return False
        except Exception:
            pass
        return True
    except Exception as exc:
        print(f"[Notifier Error] Request failed: {exc}", file=sys.stderr)
        return False


def _format_pnl_tag(gross: object, net: object) -> str:
    if gross is None:
        return ""
    g = float(gross)
    g_label = "浮盈" if g >= 0 else "浮亏"
    g_str = f"+${g:.1f}" if g >= 0 else f"-${abs(g):.1f}"
    if net is not None:
        n = float(net)
        n_str = f"+${n:.1f}" if n >= 0 else f"-${abs(n):.1f}"
        return f"最新{g_label} {g_str} (扣费净 {n_str})"
    return f"最新{g_label} {g_str}"


def format_signal_digest(
    report: Dict[str, object],
    header_tag: str = "【美债期货实盘信号】",
    closed_keys: List[str] | None = None,
    dashboard_url: str = "",
) -> str:
    s1 = report["strategy_1"]
    s2 = report["strategy_2"]
    s3 = report["strategy_3"]
    news = report["news"]
    ys = report.get("yield_snapshot", {})
    hard_32 = s1.get("hard_stop_32nds") or "1'04"
    hard_usd = s1.get("hard_stop_usd") or 1125
    if int(s1.get("position", 0)) != 0 and s1.get("hard_stop_loss_dual"):
        s1_sl_desc = (
            f"固定硬止损挂单 {s1['hard_stop_loss_dual']} "
            f"(开仓锁死-${hard_usd}, 动态3.8σ {s1.get('dynamic_stop_loss_dual', '')})"
        )
    else:
        s1_sl_desc = (
            f"止损参考 {s1['stop_loss_dual']} "
            f"(开仓锁死±{hard_32}/-${hard_usd})"
        )
    lines = [
        f"{header_tag}{report['generated_at_bjt']} (BJT)",
        f"美债曲线({ys.get('as_of_bjt') or ys.get('as_of_date', '')}): 2Y={ys.get('nom_2y')}% | 5Y={ys.get('nom_5y')}% | 10Y={ys.get('nom_10y')}% | 30Y={ys.get('nom_30y')}%",
        f"1) 1H技术({s1['contract']}): {s1['action_cn']} | 现价 {s1['price_dual']} | {s1_sl_desc}",
    ]
    if int(s1.get("position", 0)) != 0 and s1.get("entry_price_dual"):
        pnl_s1 = _format_pnl_tag(s1.get("unrealized_gross_usd"), s1.get("unrealized_net_usd"))
        lines.append(
            f"   └ 持仓追踪: 建仓 {s1.get('entry_time_short', '')} @ {s1['entry_price_dual']} | {pnl_s1} | 已持{s1.get('held_hours', 0)}h"
        )

    s2_reg = f" | {s2['macro_regime_short_cn']}" if s2.get("macro_regime_short_cn") else ""
    s2_live_z = f" | 盘中参考Z≈{s2['intraday_zscore']:+.2f}" if s2.get("intraday_zscore") is not None else ""
    lines.append(
        f"2) 曲线中性({s2['pair_label']}): {s2['action_cn']} | 收盘Z={s2['zscore']:+.2f}{s2_live_z}{s2_reg} | 预计回归 {s2['expected_reversion_days']} 天"
    )
    if int(s2.get("position", 0)) != 0 and s2.get("entry_price_desc"):
        pnl_s2 = _format_pnl_tag(s2.get("unrealized_gross_usd"), s2.get("unrealized_net_usd"))
        lines.append(
            f"   └ 持仓追踪: 建仓 {s2.get('entry_time_short', '')} @ {s2['entry_price_desc']} | {pnl_s2} | 已持{s2.get('held_days', 0)}天"
        )

    s3_px = f" | 现价 {s3['price_dual']}" if s3.get("price_dual") else ""
    lines.append(
        f"3) 基本面({s3['contract']}): {s3['action_cn']}{s3_px} | 宏观得分 {s3['macro_score']:+.2f} | 新闻 {news['aggregate_score']:+.2f} ({news['regime_cn']})"
    )
    if int(s3.get("position", 0)) != 0 and s3.get("entry_price_dual"):
        pnl_s3 = _format_pnl_tag(s3.get("unrealized_gross_usd"), s3.get("unrealized_net_usd"))
        lines.append(
            f"   └ 持仓追踪: 建仓 {s3.get('entry_time_short', '')} @ {s3['entry_price_dual']} | {pnl_s3} | 已持{s3.get('held_days', 0)}天"
        )
    exit_notes: List[str] = []
    for k, s_obj, name in [("s1", s1, "策略一"), ("s2", s2, "策略二"), ("s3", s3, "策略三")]:
        if s_obj.get("just_exited"):
            reason = s_obj.get("last_exit_reason") or s_obj.get("action_cn")
            exit_notes.append(f"🚨 {name}平仓提醒: {reason}")
        elif closed_keys and k in closed_keys:
            exit_notes.append(f"⚠️ {name}状态同步: 已由上期持仓状态重置为空仓（非新触发平仓，请以当前看板为准）")
    if exit_notes:
        lines.extend(exit_notes)
    roll_sched = report.get("roll_schedule") or {}
    if isinstance(roll_sched, dict) and roll_sched.get("in_roll_window"):
        lines.append(f"🔄 {roll_sched.get('roll_banner_cn', '')}")
    if dashboard_url:
        lines.append(f"📊 实时云端看板: {dashboard_url}")
    return "\n".join(lines)


def _env_or_cfg(env_key: str, cfg_dict: Dict[str, object], cfg_key: str) -> str:
    val = os.environ.get(env_key, "")
    if val and val.strip():
        return val.strip()
    return str(cfg_dict.get(cfg_key, "") or "").strip()


def dispatch_notifications(
    report: Dict[str, object],
    cfg: Dict[str, object],
    force_popup: bool = False,
    disable_popup: bool = False,
    cloud_mode: bool = False,
    force_push: bool = False,
    disable_webhooks: bool = False,
) -> Dict[str, object]:
    notif_cfg = cfg.get("notifications", {}) or {}
    is_stale = bool((report.get("data_freshness") or {}).get("is_stale", False))
    if is_stale and not force_push:
        return {
            "changed_keys": [],
            "sent_channels": [],
            "digest": format_signal_digest(report),
            "skipped_stale": True,
        }
    curr_state = {
        "s1": str(report["strategy_1"]["signal"]),
        "s2": str(report["strategy_2"]["signal"]),
        "s3": str(report["strategy_3"]["signal"]),
    }
    active_state_file = LOCAL_UI_STATE_FILE if disable_webhooks else STATE_FILE
    prev_state = _load_last_state(active_state_file)
    changed_keys: List[str] = [k for k, v in curr_state.items() if prev_state.get(k) != v]
    closed_keys: List[str] = [
        k for k in changed_keys if prev_state.get(k) not in (None, "", "FLAT") and curr_state[k] == "FLAT"
    ]
    strat_map = {"s1": report["strategy_1"], "s2": report["strategy_2"], "s3": report["strategy_3"]}
    confirmed_closed_keys: List[str] = [
        k for k in closed_keys if bool(strat_map[k].get("just_exited"))
    ]
    opened_keys: List[str] = [
        k for k in changed_keys if curr_state[k] != "FLAT"
    ]

    only_on_change = bool(notif_cfg.get("push_on_signal_change_only", True))
    heartbeat = bool(notif_cfg.get("push_hourly_heartbeat", False))
    bjt_now = datetime.now(BJT)
    bjt_hour = bjt_now.hour
    last_hb_hour = str(prev_state.get("_last_heartbeat_hour", "") or "")
    current_hour_key = bjt_now.strftime("%Y-%m-%d %H")
    hourly_due = heartbeat and (last_hb_hour != current_hour_key)
    cloud_briefing = cloud_mode and (bjt_hour in (9, 21)) and (last_hb_hour != current_hour_key)

    if confirmed_closed_keys and opened_keys:
        header_tag = "【🚨美债平仓+新建仓信号】"
    elif confirmed_closed_keys:
        header_tag = "【🚨美债平仓离场信号】"
    elif opened_keys:
        header_tag = "【🚀美债新建仓信号】"
    elif changed_keys:
        header_tag = "【🔄美债状态同步变动】"
    elif force_push:
        header_tag = "【✅美债云端实时播报】"
    elif hourly_due:
        header_tag = "【⏱️美债每小时定时播报】"
    elif cloud_briefing:
        header_tag = "【📋美债早晚定时巡检】"
    else:
        header_tag = "【美债期货实盘信号】"

    should_send = (
        force_popup
        or force_push
        or (not only_on_change)
        or bool(changed_keys)
        or hourly_due
        or cloud_briefing
    )

    dashboard_url = str(notif_cfg.get("cloud_dashboard_url", "") or "").strip()
    digest = format_signal_digest(
        report,
        header_tag=header_tag,
        closed_keys=closed_keys,
        dashboard_url=dashboard_url,
    )
    title = f"{header_tag} {report['generated_at_bjt']} BJT"
    sent_channels: List[str] = []

    if should_send:
        if (
            not cloud_mode
            and not disable_popup
            and sys.platform == "win32"
            and (notif_cfg.get("windows_popup", True) or notif_cfg.get("windows_beep", True))
        ):
            _windows_notify(
                title=title,
                message=digest,
                popup=bool(notif_cfg.get("windows_popup", True)),
                beep=bool(notif_cfg.get("windows_beep", True)),
            )
            sent_channels.append("windows_toast")

        if not disable_webhooks:
            feishu_url = _env_or_cfg("FEISHU_WEBHOOK_URL", notif_cfg, "feishu_webhook_url")
            if feishu_url and _post_json(feishu_url, {"msg_type": "text", "content": {"text": digest}}):
                sent_channels.append("feishu")

            wecom_url = _env_or_cfg("WECOM_WEBHOOK_URL", notif_cfg, "wecom_webhook_url")
            if wecom_url and _post_json(wecom_url, {"msgtype": "text", "text": {"content": digest}}):
                sent_channels.append("wecom")

            ding_url = _env_or_cfg("DINGTALK_WEBHOOK_URL", notif_cfg, "dingtalk_webhook_url")
            if ding_url and _post_json(ding_url, {"msgtype": "text", "text": {"content": digest}}):
                sent_channels.append("dingtalk")

            pushplus_token = _env_or_cfg("PUSHPLUS_TOKEN", notif_cfg, "pushplus_token")
            if pushplus_token and _post_json(
                "https://www.pushplus.plus/send",
                {"token": pushplus_token, "title": title, "content": digest, "template": "txt"},
            ):
                sent_channels.append("pushplus")

            serverchan_key = _env_or_cfg("SERVERCHAN_KEY", notif_cfg, "serverchan_key")
            if serverchan_key and _post_json(
                f"https://sctapi.ftqq.com/{serverchan_key}.send",
                {"title": title, "desp": digest.replace("\n", "\n\n")},
            ):
                sent_channels.append("serverchan")

            bark_url = _env_or_cfg("BARK_URL", notif_cfg, "bark_url")
            if bark_url:
                if _post_json(bark_url.rstrip("/"), {"title": title, "body": digest, "group": "美债期货实盘"}):
                    sent_channels.append("bark")

            email_cfg = notif_cfg.get("email", {}) or {}
            smtp_host = _env_or_cfg("EMAIL_SMTP_HOST", email_cfg, "smtp_host")
            smtp_port = int(_env_or_cfg("EMAIL_SMTP_PORT", email_cfg, "smtp_port") or 465)
            sender = _env_or_cfg("EMAIL_SENDER", email_cfg, "sender")
            password = _env_or_cfg("EMAIL_PASSWORD", email_cfg, "password")
            recipient = _env_or_cfg("EMAIL_RECIPIENT", email_cfg, "recipient") or sender
            email_enabled = bool(email_cfg.get("enabled", False)) or (bool(sender) and bool(password) and bool(smtp_host))
            if email_enabled and smtp_host and sender and password and recipient:
                try:
                    msg = MIMEText(digest, "plain", "utf-8")
                    msg["Subject"] = title
                    msg["From"] = sender
                    msg["To"] = recipient
                    with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=10) as srv:
                        srv.login(sender, password)
                        srv.send_message(msg)
                    sent_channels.append("email")
                except Exception:
                    pass

    remote_sent = any(ch != "windows_toast" for ch in sent_channels)
    new_hb_hour = current_hour_key if (should_send and sent_channels and (disable_webhooks or remote_sent)) else last_hb_hour
    state_to_save = dict(curr_state)
    if new_hb_hour:
        state_to_save["_last_heartbeat_hour"] = new_hb_hour
    _save_state(state_to_save, active_state_file)
    return {
        "changed_keys": changed_keys,
        "sent_channels": sent_channels,
        "digest": digest,
        "header_tag": header_tag,
        "should_send": should_send,
    }
