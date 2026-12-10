"""CME/CBOT US Treasury Futures Contract Specifications, Roll Calendar & Pricing Helpers.

Institutional roll-over rule:
- CBOT Treasury quarterly contracts cycle through H (Mar), M (Jun), U (Sep), Z (Dec).
- First Notice Day (FND) is the last US business day of the month preceding the delivery month.
- Institutional front-month roll-out occurs 2 US business days prior to FND (e.g., Aug 27 for U26->Z26,
  Nov 25 for Z26->H27, Feb 24 for H27->M27) so live positions never enter the illiquid delivery month.
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Dict, List, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

NY_TZ = ZoneInfo("America/New_York")
BJT_TZ = ZoneInfo("Asia/Shanghai")
QUARTER_MONTHS: Tuple[Tuple[int, str], ...] = ((3, "H"), (6, "M"), (9, "U"), (12, "Z"))


def _fourth_thursday_nov(yr: int) -> date:
    d = date(yr, 11, 1)
    return d + timedelta(days=((3 - d.weekday()) % 7) + 21)


def _is_us_bday(d: date) -> bool:
    if d.weekday() >= 5:
        return False
    if (d.month, d.day) in ((1, 1), (7, 4), (12, 25)):
        return False
    if d.month == 11 and d == _fourth_thursday_nov(d.year):
        return False
    return True


def _prev_us_bday(d: date, n: int = 1) -> date:
    cur = d
    step = 0
    while step < n:
        cur -= timedelta(days=1)
        if _is_us_bday(cur):
            step += 1
    return cur


def _count_us_bdays(d_start: date, d_end: date) -> int:
    if d_end <= d_start:
        return 0
    cur = d_start
    cnt = 0
    while cur < d_end:
        cur += timedelta(days=1)
        if _is_us_bday(cur):
            cnt += 1
    return cnt


def cbot_first_notice_date(delivery_year: int, delivery_month: int) -> date:
    """First Notice Day = last US business day of the month preceding delivery_month."""
    return _prev_us_bday(date(delivery_year, delivery_month, 1), 1)


def cbot_roll_date(delivery_year: int, delivery_month: int) -> date:
    """Institutional active front-month roll-out date = 2 US business days before FND."""
    return _prev_us_bday(cbot_first_notice_date(delivery_year, delivery_month), 2)


def _to_ny_date(dt_val=None) -> date:
    if dt_val is None:
        ts = pd.Timestamp.now(tz="America/New_York")
        return ts.date()
    ts = pd.Timestamp(dt_val)
    if ts.tz is not None:
        ts = ts.tz_convert("America/New_York")
    return ts.date()


def ny_date_to_bjt_settle(dt_val, now_bjt: datetime | None = None) -> Dict[str, object]:
    """Convert a US Eastern trade date to its exact DST-aware Beijing Time CME settlement timestamp."""
    d = _to_ny_date(dt_val)
    ny_settle = datetime(d.year, d.month, d.day, 15, 0, tzinfo=NY_TZ)
    bjt_settle = ny_settle.astimezone(BJT_TZ)
    settle_hm = bjt_settle.strftime("%Y-%m-%d %H:%M")
    ny_mmdd = f"{d.month:02d}-{d.day:02d}"

    if now_bjt is not None and bjt_settle > now_bjt:
        now_hm = now_bjt.astimezone(BJT_TZ).strftime("%Y-%m-%d %H:%M")
        return {
            "label_bjt": f"{now_hm} BJT (美东{ny_mmdd}盘中·待{bjt_settle.strftime('%m-%d %H:%M')} BJT结算)",
            "short_bjt": f"{now_hm} BJT (美东{ny_mmdd}盘中)",
            "sort_ts": now_hm,
            "settle_bjt": f"{settle_hm} BJT",
            "ny_date": d.isoformat(),
            "is_intraday": True,
        }
    return {
        "label_bjt": f"{settle_hm} BJT (美东{ny_mmdd}结算)",
        "short_bjt": f"{settle_hm} BJT",
        "sort_ts": settle_hm,
        "settle_bjt": f"{settle_hm} BJT",
        "ny_date": d.isoformat(),
        "is_intraday": False,
    }


def get_contract_code_for_date(dt_val=None) -> str:
    """Return active CBOT quarterly contract suffix (e.g. 'U26', 'Z26', 'H27') for a date."""
    d = _to_ny_date(dt_val)
    for yr in (d.year, d.year + 1):
        for m, code in QUARTER_MONTHS:
            if d < cbot_roll_date(yr, m):
                return f"{code}{yr % 100:02d}"
    return f"H{(d.year + 1) % 100:02d}"


def get_active_contract(root: str, dt_val=None) -> str:
    """Return full contract symbol (e.g. 'ZNZ26', 'ZNH27') active on dt_val."""
    clean_root = root.upper().replace("=F", "")[:2]
    return f"{clean_root}{get_contract_code_for_date(dt_val)}"


def get_recent_cbt_chain(dt_val=None) -> Dict[str, object]:
    """Return active contract, preceding quarter, next quarter, and exact CBOT roll boundaries."""
    d = _to_ny_date(dt_val)
    cycles: List[Tuple[int, int, str, date]] = []
    for yr in range(d.year - 1, d.year + 2):
        for m, code in QUARTER_MONTHS:
            cycles.append((yr, m, f"{code}{yr % 100:02d}", cbot_roll_date(yr, m)))

    idx = next(i for i, item in enumerate(cycles) if d < item[3])
    curr_yr, curr_m, curr_code, next_roll_out = cycles[idx]
    _, _, prev_code, curr_roll_in = cycles[idx - 1]
    _, _, _, prev_roll_in = cycles[idx - 2]
    _, _, next_code, _ = cycles[idx + 1]
    next_fnd = cbot_first_notice_date(curr_yr, curr_m)
    return {
        "curr_code": curr_code,
        "curr_roll_in": curr_roll_in,
        "next_roll_out": next_roll_out,
        "next_fnd": next_fnd,
        "next_code": next_code,
        "prev_code": prev_code,
        "prev_roll_in": prev_roll_in,
    }


def get_roll_schedule_info(dt_val=None) -> Dict[str, object]:
    """Return JSON-serializable CBOT roll schedule metadata for dashboards and notifications."""
    d = _to_ny_date(dt_val)
    chain = get_recent_cbt_chain(dt_val)
    bdays_to_next = _count_us_bdays(d, chain["next_roll_out"])
    in_roll_window = bdays_to_next <= 3
    active_contracts = {r: get_active_contract(r, dt_val) for r in ("ZT", "ZF", "ZN", "TN", "ZB")}
    last_r = ny_date_to_bjt_settle(chain["curr_roll_in"])
    next_r = ny_date_to_bjt_settle(chain["next_roll_out"])
    next_fnd_str = chain["next_fnd"].strftime("%m-%d")
    curr_ro_str = chain["curr_roll_in"].strftime("%m-%d")
    next_ro_str = chain["next_roll_out"].strftime("%m-%d")
    if in_roll_window:
        banner = (
            f"换月窗口警报: 距 {chain['curr_code']}→{chain['next_code']} 机构换月"
            f"（{next_r['short_bjt']} [美东{next_ro_str}]）仅剩 {bdays_to_next} 个交易日，"
            f"请于首通知日（美东{next_fnd_str}）前完成展期"
        )
    else:
        banner = (
            f"当前主力为 {chain['curr_code']}（{chain['prev_code']}→{chain['curr_code']} 已于 "
            f"{last_r['short_bjt']} [美东{curr_ro_str}] 完成切换）；"
            f"下次换月: {next_r['short_bjt']} [美东{next_ro_str}] 切向 {chain['next_code']}（首通知日 美东{next_fnd_str}）"
        )
    return {
        "active_code": chain["curr_code"],
        "prev_code": chain["prev_code"],
        "next_code": chain["next_code"],
        "last_roll_date": chain["curr_roll_in"].isoformat(),
        "next_roll_date": chain["next_roll_out"].isoformat(),
        "next_fnd_date": chain["next_fnd"].isoformat(),
        "last_roll_bjt": last_r["short_bjt"],
        "next_roll_bjt": next_r["short_bjt"],
        "bdays_to_next_roll": bdays_to_next,
        "in_roll_window": in_roll_window,
        "active_contracts": active_contracts,
        "roll_banner_cn": banner,
    }


@dataclass(frozen=True)
class FuturesSpec:
    yahoo_ticker: str
    root: str
    active_contract: str
    name_cn: str
    multiplier_usd: float
    tick_size: float
    tick_value_usd: float
    round_trip_cost_usd: float
    approx_duration_yrs: float
    initial_margin_est_usd: float
    subticks_per_32nd: int  # 8 for ZT (1/256), 4 for ZF (1/128), 2 for ZN (1/64), 1 for ZB (1/32)


TREASURY_SPECS: Dict[str, FuturesSpec] = {
    "ZT": FuturesSpec(
        yahoo_ticker="ZT=F",
        root="ZT",
        active_contract=get_active_contract("ZT"),
        name_cn="2年期美债期货",
        multiplier_usd=2000.0,
        tick_size=1.0 / 256.0,
        tick_value_usd=7.8125,
        round_trip_cost_usd=12.0,
        approx_duration_yrs=1.85,
        initial_margin_est_usd=1300.0,
        subticks_per_32nd=8,
    ),
    "ZF": FuturesSpec(
        yahoo_ticker="ZF=F",
        root="ZF",
        active_contract=get_active_contract("ZF"),
        name_cn="5年期美债期货",
        multiplier_usd=1000.0,
        tick_size=1.0 / 128.0,
        tick_value_usd=7.8125,
        round_trip_cost_usd=11.0,
        approx_duration_yrs=4.35,
        initial_margin_est_usd=1500.0,
        subticks_per_32nd=4,
    ),
    "ZN": FuturesSpec(
        yahoo_ticker="ZN=F",
        root="ZN",
        active_contract=get_active_contract("ZN"),
        name_cn="10年期美债期货",
        multiplier_usd=1000.0,
        tick_size=1.0 / 64.0,
        tick_value_usd=15.625,
        round_trip_cost_usd=19.0,
        approx_duration_yrs=7.0,
        initial_margin_est_usd=2300.0,
        subticks_per_32nd=2,
    ),
    "TN": FuturesSpec(
        yahoo_ticker="TN=F",
        root="TN",
        active_contract=get_active_contract("TN"),
        name_cn="超10年期美债期货",
        multiplier_usd=1000.0,
        tick_size=1.0 / 64.0,
        tick_value_usd=15.625,
        round_trip_cost_usd=22.0,
        approx_duration_yrs=8.5,
        initial_margin_est_usd=2800.0,
        subticks_per_32nd=2,
    ),
    "ZB": FuturesSpec(
        yahoo_ticker="ZB=F",
        root="ZB",
        active_contract=get_active_contract("ZB"),
        name_cn="30年期美债期货",
        multiplier_usd=1000.0,
        tick_size=1.0 / 32.0,
        tick_value_usd=31.25,
        round_trip_cost_usd=35.0,
        approx_duration_yrs=16.5,
        initial_margin_est_usd=4200.0,
        subticks_per_32nd=1,
    ),
}


def get_spec(symbol: str) -> FuturesSpec:
    key = symbol.upper().replace("=F", "")
    for k in TREASURY_SPECS:
        if key.startswith(k):
            return TREASURY_SPECS[k]
    raise KeyError(f"Unknown Treasury future symbol: {symbol}")


def decimal_to_cbots_32nds(price: float, root: str = "ZN") -> str:
    """Convert decimal futures price (e.g. 105.875) to institutional CBOT 32nds format.

    Examples:
    - ZN 105.875 -> 105'280 (105 + 28/32)
    - ZF 104.234375 -> 104'075 (104 + 7.5/32)
    - ZB 106.125 -> 106'04 (106 + 4/32)
    """
    if price is None or price != price:  # NaN check
        return "N/A"
    spec = get_spec(root)
    ticks_total = round(price / spec.tick_size)
    # Express in 1/32nds with tenth-of-32nd suffix for ZN/ZF/ZT
    handle = int(ticks_total * spec.tick_size)
    rem_ticks = ticks_total - handle * round(1.0 / spec.tick_size)
    if rem_ticks < 0:
        handle -= 1
        rem_ticks += round(1.0 / spec.tick_size)

    if spec.subticks_per_32nd == 1:
        return f"{handle}'{rem_ticks:02d}"
    elif spec.subticks_per_32nd == 2:
        whole_32 = rem_ticks // 2
        half = (rem_ticks % 2) * 5
        return f"{handle}'{whole_32:02d}{half}"
    elif spec.subticks_per_32nd == 4:
        whole_32 = rem_ticks // 4
        quarter_map = {0: "0", 1: "2", 2: "5", 3: "7"}
        return f"{handle}'{whole_32:02d}{quarter_map[rem_ticks % 4]}"
    else:  # ZT 1/8 of 32nd
        whole_32 = rem_ticks // 8
        eighth_map = {0: "0", 1: "1", 2: "2", 3: "3", 4: "5", 5: "6", 6: "7", 7: "8"}
        return f"{handle}'{whole_32:02d}{eighth_map[rem_ticks % 8]}"


def format_price_dual(price: float, root: str = "ZN") -> str:
    return f"{price:.4f} ({decimal_to_cbots_32nds(price, root)})"
