"""CME/CBOT US Treasury Futures Contract Specifications & Pricing Helpers.

Note on contract roll timing:
As of Dec 2026, December 2026 (Z26) contracts have passed First Notice Day (Nov 27, 2026).
Active front-month contracts for live trading in Dec 2026 - Jan 2027 are March 2027 (H27):
ZTH27, ZFH27, ZNH27, ZBH27.
"""

from dataclasses import dataclass
from typing import Dict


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
        active_contract="ZTH27",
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
        active_contract="ZFH27",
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
        active_contract="ZNH27",
        name_cn="10年期美债期货",
        multiplier_usd=1000.0,
        tick_size=1.0 / 64.0,
        tick_value_usd=15.625,
        round_trip_cost_usd=19.0,
        approx_duration_yrs=7.0,
        initial_margin_est_usd=2300.0,
        subticks_per_32nd=2,
    ),
    "ZB": FuturesSpec(
        yahoo_ticker="ZB=F",
        root="ZB",
        active_contract="ZBH27",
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
