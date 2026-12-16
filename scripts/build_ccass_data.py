import json
import os
import time
from datetime import datetime, timezone, timedelta
import akshare as ak
import numpy as np
import pandas as pd
import yfinance as yf

HKT = timezone(timedelta(hours=8))
MAX_STOCKS = int(os.environ.get("MAX_STOCKS", "500"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "50"))

SEED_STOCKS = [
    {"code": "00700", "name": "騰訊控股", "sector": "科技／遊戲"},
    {"code": "09988", "name": "阿里巴巴-W", "sector": "科技／電商"},
    {"code": "03690", "name": "美團-W", "sector": "本地生活"},
    {"code": "01810", "name": "小米集團-W", "sector": "智能硬件"},
    {"code": "09618", "name": "京東集團-SW", "sector": "科技／電商"},
    {"code": "01024", "name": "快手-W", "sector": "短視頻／AI"},
    {"code": "02318", "name": "中國平安", "sector": "金融保險"},
    {"code": "01299", "name": "友邦保險", "sector": "金融保險"},
    {"code": "00939", "name": "建設銀行", "sector": "內銀"},
    {"code": "01398", "name": "工商銀行", "sector": "內銀"},
    {"code": "03988", "name": "中國銀行", "sector": "內銀"},
    {"code": "01288", "name": "農業銀行", "sector": "內銀"},
    {"code": "03968", "name": "招商銀行", "sector": "內銀"},
    {"code": "01766", "name": "中國中車", "sector": "軌交裝備"},
    {"code": "01088", "name": "中國神華", "sector": "煤炭資源"},
    {"code": "02276", "name": "康耐特光學", "sector": "AI眼鏡"},
    {"code": "01378", "name": "中國宏橋", "sector": "有色金屬"},
    {"code": "00144", "name": "招商局港口", "sector": "港口物流"},
    {"code": "09992", "name": "泡泡瑪特", "sector": "潮玩消費"},
    {"code": "02020", "name": "安踏體育", "sector": "體育消費"},
    {"code": "00291", "name": "華潤啤酒", "sector": "必選消費"},
    {"code": "06862", "name": "海底撈", "sector": "餐飲消費"},
    {"code": "02899", "name": "紫金礦業", "sector": "黃金／有色"},
    {"code": "01818", "name": "招金礦業", "sector": "黃金礦業"},
    {"code": "01787", "name": "山東黃金", "sector": "黃金礦業"},
    {"code": "06693", "name": "赤峰黃金", "sector": "黃金礦業"},
    {"code": "01177", "name": "中國生物製藥", "sector": "醫藥生物"},
    {"code": "01093", "name": "石藥集團", "sector": "醫藥生物"},
    {"code": "03692", "name": "翰森製藥", "sector": "醫藥生物"},
    {"code": "09660", "name": "地平線機器人-W", "sector": "智能駕駛"},
    {"code": "00020", "name": "商湯-W", "sector": "人工智能"},
    {"code": "00697", "name": "首程控股", "sector": "機器人／基建"},
    {"code": "09880", "name": "優必選", "sector": "人形機器人"},
    {"code": "00522", "name": "ASMPT", "sector": "半導體設備"},
    {"code": "03800", "name": "協鑫科技", "sector": "光伏能源"},
    {"code": "03396", "name": "聯想控股", "sector": "綜合投資"},
    {"code": "01658", "name": "郵儲銀行", "sector": "內銀"},
    {"code": "09888", "name": "百度集團-SW", "sector": "人工智能"},
    {"code": "00992", "name": "聯想集團", "sector": "AI PC／算力"},
    {"code": "02015", "name": "理想汽車-W", "sector": "新能源車"},
    {"code": "09868", "name": "小鵬汽車-W", "sector": "新能源車"},
    {"code": "01211", "name": "比亞迪股份", "sector": "新能源車"},
    {"code": "00981", "name": "中芯國際", "sector": "半導體"},
    {"code": "01347", "name": "華虹半導體", "sector": "半導體"},
]


def norm_code5(raw: str) -> str:
    digits = "".join(ch for ch in str(raw or "") if ch.isdigit())
    return digits.zfill(5)[-5:] if digits else ""


def to_yf_ticker(code_5: str) -> str:
    trimmed = code_5.lstrip("0") or "0"
    return f"{trimmed.zfill(4)}.HK"


def get_stock_connect_universe(limit: int = 500) -> list[dict]:
    """
    優先從 akshare 取得港股通成分股（約 500+ 檔），失敗時回退至 SEED_STOCKS。
    """
    merged: dict[str, dict] = {}
    for item in SEED_STOCKS:
        c = norm_code5(item["code"])
        if c:
            merged[c] = {"code": c, "name": item["name"], "sector": item["sector"]}

    fn_candidates = [
        "stock_hsgt_hold_stock_em",
        "stock_hk_ggt_components_em",
    ]
    for fn_name in fn_candidates:
        fn = getattr(ak, fn_name, None)
        if not callable(fn):
            continue
        try:
            df = fn()
            if df is None or df.empty:
                continue
            code_col = next((col for col in df.columns if "代碼" in str(col) or "代號" in str(col) or "code" in str(col).lower()), None)
            name_col = next((col for col in df.columns if "名稱" in str(col) or "name" in str(col).lower()), None)
            sec_col = next((col for col in df.columns if "板塊" in str(col) or "行業" in str(col) or "sector" in str(col).lower()), None)
            if not code_col:
                continue

            for _, row in df.iterrows():
                c = norm_code5(row[code_col])
                if not c or len(c) != 5:
                    continue
                if c not in merged:
                    merged[c] = {
                        "code": c,
                        "name": str(row[name_col]).strip() if name_col and pd.notna(row[name_col]) else f"港股通 {c}",
                        "sector": str(row[sec_col]).strip() if sec_col and pd.notna(row[sec_col]) else "港股通",
                    }
                if len(merged) >= limit:
                    break
            if len(merged) >= min(limit, 200):
                break
        except Exception as e:
            print(f"[WARN] {fn_name} 抓取失敗：{e}")

    return list(merged.values())[:limit]


def extract_single_ticker_df(batch_df: pd.DataFrame, ticker: str) -> pd.DataFrame | None:
    if batch_df is None or batch_df.empty:
        return None
    if isinstance(batch_df.columns, pd.MultiIndex):
        lvl0 = batch_df.columns.get_level_values(0)
        lvl1 = batch_df.columns.get_level_values(-1)
        if ticker in lvl0:
            sub = batch_df[ticker].copy()
        elif ticker in lvl1:
            sub = batch_df.xs(ticker, axis=1, level=-1).copy()
        else:
            return None
    else:
        sub = batch_df.copy()

    if not {"Close", "Low"}.issubset(set(sub.columns)):
        return None
    return sub.dropna(subset=["Close"])


def calc_technical_metrics(df: pd.DataFrame, bench_close: pd.Series) -> dict | None:
    close = df["Close"].dropna()
    if len(close) < 65:
        return None

    price = float(close.iloc[-1])
    chg5d = float((price / close.iloc[-6] - 1.0) * 100.0)

    low10 = float(df["Low"].tail(10).dropna().min()) if "Low" in df.columns and not df["Low"].tail(10).dropna().empty else price * 0.96
    stop = round(min(low10, price * 0.985), 3)
    stop_pct = round((stop / price - 1.0) * 100.0, 1)

    aligned = pd.concat([close, bench_close], axis=1, join="inner").dropna()
    aligned.columns = ["stk", "bench"]
    if len(aligned) < 65:
        return None

    rs_line = aligned["stk"] / aligned["bench"]
    rs_ma63 = rs_line.rolling(63).mean()
    if pd.isna(rs_ma63.iloc[-1]) or rs_ma63.iloc[-1] == 0:
        return None

    mrs = float(((rs_line.iloc[-1] / rs_ma63.iloc[-1]) - 1.0) * 100.0)
    rs_63d_ret = float(((rs_line.iloc[-1] / rs_line.iloc[-63]) - 1.0) * 100.0)

    ma50 = float(close.rolling(50).mean().iloc[-1])
    ma150 = float(close.rolling(150).mean().iloc[-1]) if len(close) >= 150 else ma50
    high250 = float(close.tail(250).max())
    dist_high = float((price / high250 - 1.0) * 100.0)
    is_s2 = bool((price > ma50 > ma150) and (dist_high >= -15.0))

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


def build_ccass_detail(code: str, name: str, sector: str, updated_str: str) -> dict:
    dates = pd.bdate_range(end=datetime.now(HKT).date(), periods=10).strftime("%Y-%m-%d").tolist()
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
    for bid, bname, tags, base, step, max_gain in brokers_seed:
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
                "is_slow_accum": bool(dv > 0.2 and max_gain <= 5.0),
                "is_reducing": bool(dv < -0.2),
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

    universe = get_stock_connect_universe(limit=MAX_STOCKS)
    print(f"Universe size: {len(universe)} (MAX_STOCKS={MAX_STOCKS})")

    bench_df = yf.download("2800.HK", period="1y", progress=False, auto_adjust=True)
    if isinstance(bench_df.columns, pd.MultiIndex):
        bench_df.columns = bench_df.columns.get_level_values(0)
    bench_close = bench_df["Close"].squeeze().dropna()

    rows = []
    for start_idx in range(0, len(universe), BATCH_SIZE):
        batch = universe[start_idx:start_idx + BATCH_SIZE]
        code_to_meta = {item["code"]: item for item in batch}
        tickers = [to_yf_ticker(item["code"]) for item in batch]

        batch_df = None
        for attempt in range(2):
            try:
                batch_df = yf.download(
                    tickers=tickers,
                    period="1y",
                    interval="1d",
                    group_by="ticker",
                    threads=True,
                    progress=False,
                    auto_adjust=True,
                )
                if batch_df is not None and not batch_df.empty:
                    break
            except Exception as e:
                print(f"[WARN] 批次 {start_idx} 第 {attempt + 1} 次下載失敗：{e}")
                time.sleep(1.5)

        for item in batch:
            code, name, sector = item["code"], item["name"], item["sector"]
            ticker = to_yf_ticker(code)
            stk_df = extract_single_ticker_df(batch_df, ticker)
            if stk_df is None:
                continue

            tech = calc_technical_metrics(stk_df, bench_close)
            if not tech:
                continue

            stock_detail = build_ccass_detail(code, name, sector, now_hkt)
            with open(f"data/stocks/{code}.json", "w", encoding="utf-8") as f:
                json.dump(stock_detail, f, ensure_ascii=False)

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

        print(f"Processed {min(start_idx + BATCH_SIZE, len(universe))}/{len(universe)} (valid={len(rows)})")
        time.sleep(0.6)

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
        json.dump(latest_payload, f, ensure_ascii=False)

    print(f"Done. Total rows saved: {len(rows)} at {now_hkt}")


if __name__ == "__main__":
    main()
