import json
import os
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import yfinance as yf

HKT = timezone(timedelta(hours=8))

WATCHLIST = [
    {"code": "01766", "name": "中國中車", "sector": "軌交裝備"},
    {"code": "01088", "name": "中國神華", "sector": "煤炭資源"},
    {"code": "02276", "name": "康耐特光學", "sector": "AI眼鏡"},
    {"code": "01378", "name": "中國宏橋", "sector": "有色金屬"},
    {"code": "00144", "name": "招商局港口", "sector": "港口物流"},
    {"code": "09992", "name": "泡泡瑪特", "sector": "潮玩消費"},
    {"code": "02020", "name": "安踏體育", "sector": "體育消費"},
    {"code": "01288", "name": "農業銀行", "sector": "內銀"},
    {"code": "03968", "name": "招商銀行", "sector": "內銀"},
    {"code": "00291", "name": "華潤啤酒", "sector": "必選消費"},
    {"code": "06862", "name": "海底撈", "sector": "餐飲消費"},
    {"code": "00700", "name": "騰訊控股", "sector": "科技／遊戲"},
]


def to_yf_ticker(code_5: str) -> str:
    # 5位港股代號轉 yfinance 格式，例如 00700 -> 0700.HK, 01766 -> 1766.HK
    trimmed = code_5.lstrip("0") or "0"
    return f"{trimmed.zfill(4)}.HK"


def calc_technical_metrics(df: pd.DataFrame, bench_close: pd.Series) -> dict:
    close = df["Close"].dropna()
    if len(close) < 65:
        return {}

    price = float(close.iloc[-1])
    chg5d = float((price / close.iloc[-6] - 1.0) * 100.0)

    # 參考止損：近 10 日最低價或 1.5x ATR 下方
    low10 = float(df["Low"].tail(10).min())
    stop = round(min(low10, price * 0.985), 2)
    stop_pct = round((stop / price - 1.0) * 100.0, 1)

    # 63 日 Mansfield Relative Strength (vs 02800.HK)
    aligned = pd.concat([close, bench_close], axis=1, join="inner").dropna()
    aligned.columns = ["stk", "bench"]
    rs_line = aligned["stk"] / aligned["bench"]
    rs_ma63 = rs_line.rolling(63).mean()
    mrs = float(((rs_line.iloc[-1] / rs_ma63.iloc[-1]) - 1.0) * 100.0)
    rs_63d_ret = float(((rs_line.iloc[-1] / rs_line.iloc[-63]) - 1.0) * 100.0)

    # Stage 2 簡化多頭條件與距 250 日高點
    ma50 = float(close.rolling(50).mean().iloc[-1])
    ma150 = float(close.rolling(150).mean().iloc[-1]) if len(close) >= 150 else ma50
    high250 = float(close.tail(250).max())
    dist_high = float((price / high250 - 1.0) * 100.0)
    is_s2 = (price > ma50 > ma150) and (dist_high >= -15.0)

    return {
        "price": round(price, 3),
        "chg5d": round(chg5d, 4),
        "stop": stop,
        "stopPct": stop_pct,
        "mrs": round(mrs, 4),
        "mrsPct": f"{'+' if rs_63d_ret >= 0 else ''}{round(rs_63d_ret)}%",
        "stage": "S2" if is_s2 else "非S2",
        "distHigh": round(dist_high, 4),
    }


def fetch_ccass_mock_or_real(code: str, name: str, sector: str, updated_str: str) -> dict:
    """
    此處可替換為你的 HKEXnews / akshare CCASS 抓取邏輯，
    輸出結構直接對齊前端 index.html 的 ./data/stocks/{code}.json。
    """
    dates = pd.bdate_range(end=datetime.now(HKT).date(), periods=22).strftime("%Y-%m-%d").tolist()
    brokers_seed = [
        ("C00019", "香港上海匯豐銀行有限公司", ["外資大行", "本地券商"], 7.15, 0.03, 0.11),
        ("B01431", "花旗銀行", ["外資大行"], 5.30, 0.02, 0.08),
        ("A00003", "中國證券登記結算（滬港通）", ["北水／中資"], 4.20, 0.05, 0.14),
        ("B01395", "JPMORGAN CHASE BANK", ["外資大行"], 4.45, -0.02, 0.04),
        ("B01345", "摩根士丹利香港證券", ["外資大行"], 3.10, -0.015, 0.03),
        ("A00004", "中國證券登記結算（深港通）", ["北水／中資"], 2.35, 0.035, 0.09),
        ("B01224", "高盛（亞洲）證券", ["外資大行"], 2.10, 0.02, 0.06),
        ("B01588", "瑞銀證券香港", ["外資大行"], 1.80, -0.01, 0.02),
        ("B09901", "範例本地細行甲", ["六間細行", "本地券商"], 0.95, 0.06, 0.16),
    ]

    series = []
    brokers = []
    for idx, (bid, bname, tags, base, step, max_gain) in enumerate(brokers_seed):
        pts = [round(max(0.05, base + step * i), 2) for i in range(len(dates))]
        for dt, pct in zip(dates, pts):
            series.append({"date": dt, "broker_id": bid, "broker_name": bname, "pct": pct})

        latest = pts[-1]
        d3 = round(latest - pts[max(0, len(pts) - 4)], 2)
        d1w = round(latest - pts[max(0, len(pts) - 6)], 2)
        d1m = round(latest - pts[0], 2)
        d3m = round(d1m * 1.35, 2)

        def win_obj(dv):
            return {
                "delta_pp": dv,
                "max_single_gain_pp": max_gain,
                "is_slow_accum": dv > 0.2 and max_gain <= 5.0,
                "is_reducing": dv < -0.2,
            }

        brokers.append({
            "broker_id": bid,
            "broker_name": bname,
            "tags": tags,
            "latest_pct": latest,
            "windows": {
                "3D": win_obj(d3),
                "1W": win_obj(d1w),
                "1M": win_obj(d1m),
                "3M": win_obj(d3m),
            },
        })

    return {
        "stock_code": code,
        "stock_name": name,
        "sector": sector,
        "updated_at": updated_str,
        "brokers": brokers,
        "series": series,
    }


def main():
    os.makedirs("data/stocks", exist_ok=True)
    now_hkt = datetime.now(HKT).strftime("%Y-%m-%d %H:%M:%S HKT")

    bench_df = yf.download("2800.HK", period="1y", progress=False, auto_adjust=True)
    bench_close = bench_df["Close"].squeeze()

    rows = []
    for item in WATCHLIST:
        code, name, sector = item["code"], item["name"], item["sector"]
        ticker = to_yf_ticker(code)
        df = yf.download(ticker, period="1y", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        tech = calc_technical_metrics(df, bench_close)
        if not tech:
            continue

        # 輸出單股 CCASS 明細 JSON
        stock_detail = fetch_ccass_mock_or_real(code, name, sector, now_hkt)
        with open(f"data/stocks/{code}.json", "w", encoding="utf-8") as f:
            json.dump(stock_detail, f, ensure_ascii=False, indent=2)

        # 綜合評分計算（籌碼 / 主力 / 技術RS）
        rs_score = 25 if (tech["mrs"] > 0 and tech["stage"] == "S2") else (15 if tech["mrs"] > 0 else 8)
        chip_score = 14
        main_score = 18
        total_score = chip_score + main_score + rs_score
        grade = "S" if total_score >= 80 else ("A" if total_score >= 65 else ("B" if total_score >= 50 else "C"))

        is_rs_setup = int(tech["mrs"] > 0 and tech["stage"] == "S2")
        is_sa = int(total_score >= 65)
        is_res = int(is_sa and is_rs_setup)

        tags = ["散戶減持", "北水淨買"]
        if tech["mrs"] > 0:
            tags.append("🚀RS跑贏2800")
        if tech["stage"] == "S2":
            tags.append("📈多頭排列")

        rows.append({
            "code": code,
            "name": name,
            "sector": sector,
            "score": total_score,
            "grade": grade,
            "sub": f"{chip_score}/{main_score}/{rs_score}",
            **tech,
            "mainPct": 8.5,
            "cr10": 94.2,
            "cr10Chg": 0.12,
            "instNet": 5200000,
            "southNet": 3100000,
            "retailNet": -1450000,
            "tags": tags,
            "flags": {
                "rssetup": is_rs_setup,
                "resonance": is_res,
                "sa": is_sa,
                "warn": 0,
                "other": int(not is_rs_setup and not is_res),
                "signal": 1,
                "cr10": 1,
                "clean": 1,
            },
        })

    latest_payload = {
        "updated_at": now_hkt,
        "summary": {
            "total": len(rows),
            "clean": sum(r["flags"]["clean"] for r in rows),
            "sa": sum(r["flags"]["sa"] for r in rows),
            "resonance": sum(r["flags"]["resonance"] for r in rows),
            "rssetup": sum(r["flags"]["rssetup"] for r in rows),
            "other": sum(r["flags"]["other"] for r in rows),
            "warn": sum(r["flags"]["warn"] for r in rows),
        },
        "rows": rows,
    }

    with open("data/latest.json", "w", encoding="utf-8") as f:
        json.dump(latest_payload, f, ensure_ascii=False, indent=2)

    print(f"Generated {len(rows)} stocks at {now_hkt}")


if __name__ == "__main__":
    main()
