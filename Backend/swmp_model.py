"""Supply-weighted SWMP snapshot. Current circulating supply only; no supply history dependency."""
from __future__ import annotations
import math
from typing import Any, Sequence

def _f(value: Any) -> float:
    try:
        out=float(value)
        return out if math.isfinite(out) else 0.0
    except (TypeError,ValueError):
        return 0.0

def _parts(row: Sequence[Any] | None) -> dict[str,float]:
    if row is None or len(row)<11:
        return {"volumeBase":0.0,"volumeQuote":0.0,"buyBase":0.0,"buyQuote":0.0,
                "sellBase":0.0,"sellQuote":0.0,"netBuyBase":0.0,"netBuyQuote":0.0}
    base=max(0.0,_f(row[5])); quote=max(0.0,_f(row[7]))
    buy_base=max(0.0,_f(row[9])); buy_quote=max(0.0,_f(row[10]))
    sell_base=max(0.0,base-buy_base); sell_quote=max(0.0,quote-buy_quote)
    return {"volumeBase":base,"volumeQuote":quote,"buyBase":buy_base,"buyQuote":buy_quote,
            "sellBase":sell_base,"sellQuote":sell_quote,"netBuyBase":buy_base-sell_base,
            "netBuyQuote":buy_quote-sell_quote}

def _latest_daily(rows: Sequence[Sequence[Any]] | None, now_ms: int):
    # Binance kline index 6 is close time. A valid last-closed daily candle
    # can have an open timestamp older than 36h depending on local time.
    valid = []
    for row in rows or []:
        if len(row) <= 10:
            continue
        close_time = int(_f(row[6]))
        if 0 < close_time < now_ms:
            valid.append(row)
    return max(valid, key=lambda row: int(_f(row[6]))) if valid else None

def calculate_maximum_pump(*, price: float, circulating_now: float | None,
    spot_klines: Sequence[Sequence[Any]] | None, futures_klines: Sequence[Sequence[Any]] | None,
    now_ms: int) -> dict[str,Any]:
    spot=_parts(_latest_daily(spot_klines,now_ms)); futures=_parts(_latest_daily(futures_klines,now_ms))
    supply=_f(circulating_now)
    result={"spot":spot,"futures":futures,"futuresNetBuyQuote":futures["netBuyQuote"],
        "futuresNetBuyBase":futures["netBuyBase"],
        "futuresNetPressurePctOfSupply":futures["netBuyBase"]/supply*100 if supply>0 else None,
        "spotNetBuyQuote":spot["netBuyQuote"],"spotNetBuyBase":spot["netBuyBase"],
        "spotTurnoverPctOfSupply":spot["volumeBase"]/supply*100 if supply>0 else None,
        "spotDemandPctOfSupply":spot["netBuyBase"]/supply*100 if supply>0 else None,
        "capApplied":False,"futuresTreatment":"Separate derivative pressure; not counted as spot token accumulation."}
    if spot["volumeBase"]<=0:
        return {**result,"status":"DATA_INSUFFICIENT","reason":"Pasangan Spot tidak tersedia atau candle Spot 24 jam tidak ditemukan."}
    if price<=0 or supply<=0:
        return {**result,"status":"DATA_INSUFFICIENT","reason":"Harga atau circulating supply saat ini tidak tersedia/valid."}
    demand=max(0.0,spot["netBuyBase"])/supply
    turnover=spot["volumeBase"]/supply
    ratio=demand*(1.0+turnover)
    return {**result,"status":"CALCULATED","estimatedPumpPct":ratio*100,
        "estimatedMaxPrice":price*(1.0+ratio),"currentPrice":price,"circulatingSupply":supply,
        "marketCap":price*supply,"formula":"100 * max(spot_net_buy_base / circulating_supply, 0) * (1 + spot_volume_base / circulating_supply)",
        "horizon":"Current 24H flow pressure snapshot",
        "warning":"Model tekanan permintaan berbobot supply, bukan jaminan harga. Dampak aktual juga bergantung pada likuiditas dan order book."}
