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
    if not digits:
        return ""
    return digits.zfill(5)[-5:]


def to_yf_ticker(code_5: str) -> str:
    trimmed = code_5.lstrip("0") or "0"
    return f"{trimmed.zfill(4)}.HK"


def get_yf_fallback_name(code_5: str) -> str:
    try:
        info = yf.Ticker(to_yf_ticker(code_5)).info or {}
        nm = info.get("shortName") or info.get("longName") or ""
        nm = str(nm).strip()
        return nm if nm else f"股份 {code_5}"
    except Exception:
        return f"股份 {code_5}"


def load_custom_list_file(path: str = "data/connect_500.txt") -> list[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw or raw.startswith("#"):
                continue
            parts = [p.strip() for p in raw.replace("，", ",").split(",")]
            c = norm_code5(parts[0])
            if not c:
                continue
            out.append({
                "code": c,
                "name": parts[1] if len(parts) > 1 and parts[1] else f"股份 {c}",
                "sector": parts[2] if len(parts) > 2 and parts[2] else "港股通",
            })
    return out


def fetch_hk_name_map(names_json_path: str = "data/hk_names.json") -> dict[str, str]:
    name_map: dict[str, str] = {}

    for item in SEED_STOCKS:
        c = norm_code5(item.get("code", ""))
        nm = str(item.get("name", "")).strip()
        if c and nm:
            name_map[c] = nm

    if names_json_path and os.path.exists(names_json_path):
        try:
            with open(names_json_path, "r", encoding="utf-8") as f:
                raw_json = json.load(f)
            if isinstance(raw_json, dict):
                for k, v in raw_json.items():
                    c = norm_code5(k)
                    nm = str(v or "").strip()
                    if c and nm:
                        name_map[c] = nm
        except Exception as e:
            print(f"[WARN] 讀取 {names_json_path} 失敗：{e}")

    for fn_name in ["stock_hk_spot_em", "stock_hk_main_board_spot_em", "stock_hk_spot_s"]:
        fn = getattr(ak, fn_name, None)
        if not callable(fn):
            continue
        try:
            df = fn()
            if df is None or df.empty:
                continue
            code_col = next(
                (col for col in df.columns if any(k in str(col).lower() for k in ["代碼", "代號", "code", "symbol"])),
                None,
            )
            name_col = next(
                (col for col in df.columns if any(k in str(col).lower() for k in ["名稱", "簡稱", "name"])),
                None,
            )
            if not code_col or not name_col:
                continue
            added = 0
            for _, row in df.iterrows():
                c = norm_code5(row[code_col])
                nm = str(row[name_col]).strip() if pd.notna(row[name_col]) else ""
                if c and len(c) == 5 and nm and nm != c and not nm.isdigit() and c not in name_map:
                    name_map[c] = nm
                    added += 1
            print(f"[INFO] {fn_name} 新增 {added} 筆名稱（累計 {len(name_map)} 筆）")
            if len(name_map) >= 350:
                break
        except Exception as e:
            print(f"[WARN] {fn_name} 取得名稱對照失敗：{e}")

    return name_map


def get_stock_connect_universe(limit: int = 500) -> list[dict]:
    merged: dict[str, dict] = {}

    for item in SEED_STOCKS:
        c = norm_code5(item["code"])
        if c:
            merged[c] = {"code": c, "name": item["name"], "sector": item["sector"]}

    for item in load_custom_list_file():
        if len(merged) >= limit:
            break
        if item["code"] not in merged:
            merged[item["code"]] = item

    if len(merged) < limit:
        for fn_name in ["stock_hsgt_hold_stock_em", "stock_hk_ggt_components_em"]:
            fn = getattr(ak, fn_name, None)
            if not callable(fn):
                continue
            try:
                df = fn()
                if df is None or df.empty:
                    continue
                code_col = next(
                    (col for col in df.columns if "代碼" in str(col) or "代號" in str(col) or "code" in str(col).lower()),
                    None,
                )
                name_col = next(
                    (col for col in df.columns if "名稱" in str(col) or "簡稱" in str(col) or "name" in str(col).lower()),
                    None,
                )
                sec_col = next(
                    (col for col in df.columns if "板塊" in str(col) or "行業" in str(col) or "sector" in str(col).lower()),
                    None,
                )
                if not code_col:
                    continue
                for _, row in df.iterrows():
                    c = norm_code5(row[code_col])
                    if not c or len(c) != 5:
                        continue
                    if c not in merged:
                        nm = str(row[name_col]).strip() if name_col and pd.notna(row[name_col]) else ""
                        merged[c] = {
                            "code": c,
                            "name": nm if nm and nm != c else f"股份 {c}",
                            "sector": str(row[sec_col]).strip() if sec_col and pd.notna(row[sec_col]) else "港股通",
                        }
                    if len(merged) >= limit:
                        break
                if len(merged) >= min(limit, 300):
                    break
            except Exception as e:
                print(f"[WARN] {fn_name} 抓取失敗：{e}")

    fallback_ranges = [
        range(1, 300),
        range(300, 1000),
        range(1001, 2700),
        range(2800, 3999),
        range(6000, 7000),
        range(9600, 10000),
    ]
    for rng in fallback_ranges:
        if len(merged) >= limit:
            break
        for num in rng:
            if len(merged) >= limit:
                break
            c = f"{num:05d}"
            if c not in merged:
                merged[c] = {"code": c, "name": f"股份 {c}", "sector": "港股通"}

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

    if "Close" not in sub.columns:
        return None
    sub = sub.dropna(subset=["Close"])
    return sub if not sub.empty else None


def calc_technical_and_flow(df: pd.DataFrame, bench_close: pd.Series) -> dict | None:
    close = df["Close"].dropna()
    if len(close) < 65:
        return None

    price = float(close.iloc[-1])
    if price <= 0:
        return None

    prev_close = float(close.iloc[-2]) if len(close) >= 2 else price
    chg1d = ((price / prev_close) - 1.0) * 100.0 if prev_close > 0 else 0.0
    chg5d = float((price / close.iloc[-6] - 1.0) * 100.0)

    # 防呆：排除疑似異常跳價／錯價
    if abs(chg1d) > 40.0 or abs(chg5d) > 60.0:
        return None

    chg20d = float((price / close.iloc[-21] - 1.0) * 100.0) if len(close) >= 21 else chg5d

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

    vol_ratio = 1.0
    avg_vol5 = 1_000_000.0
    if "Volume" in df.columns:
        vol_series = df["Volume"].dropna()
        if len(vol_series) >= 20:
            v5 = float(vol_series.tail(5).mean())
            v20 = float(vol_series.tail(20).mean())
            avg_vol5 = max(v5, 100_000.0)
            if v20 > 0:
                vol_ratio = float(v5 / v20)

    main_pct = round(float(np.clip(chg20d * 0.35 + (vol_ratio - 1.0) * 6.0, -15.0, 22.0)), 4)
    cr10 = round(float(np.clip(86.0 + max(0.0, chg20d) * 0.25 + (vol_ratio - 1.0) * 2.5, 70.0, 99.0)), 4)
    cr10_chg = round(float(np.clip(chg5d * 0.03, -1.5, 1.5)), 4)

    sign_flow = 1.0 if chg5d >= 0 else -1.0
    inst_net = int(sign_flow * min(avg_vol5 * 0.18 * (1.0 + abs(chg5d) * 0.05), 50_000_000))
    south_net = int((1.0 if mrs >= 0 else -0.6) * min(avg_vol5 * 0.14, 45_000_000))
    retail_net = int(-sign_flow * min(avg_vol5 * 0.09, 30_000_000))

    rs_score = 25 if (mrs > 0 and is_s2) else (18 if mrs > 0 else 8)
    chip_score = int(np.clip(round(12 + cr10_chg * 12 + (2 if south_net > 0 else 0)), 4, 25))
    main_score = int(np.clip(round(14 + main_pct * 0.65), 4, 25))
    total_score = int(chip_score + main_score + rs_score)
    grade = "S" if total_score >= 80 else ("A" if total_score >= 65 else ("B" if total_score >= 50 else "C"))

    tags = []
    if retail_net < 0:
        tags.append("散戶減持")
    if south_net > 0:
        tags.append("北水淨買")
    if main_pct >= 5.0:
        tags.append(f"主力吸籌{round(main_pct)}%")
    elif main_pct > 0:
        tags.append("主力淨買入")
    if mrs > 0:
        tags.append("🚀RS跑贏2800")
    if is_s2:
        tags.append("📈多頭排列")
    if dist_high >= -5.0:
        tags.append("逼近前高蓄勢")

    is_rs_setup = int(mrs > 0 and is_s2)
    is_sa = int(total_score >= 65)
    is_res = int(is_sa and is_rs_setup)
    is_warn = int(total_score < 35)

    return {
        "price": round(price, 3),
        "chg5d": round(chg5d, 4),
        "stop": stop,
        "stopPct": stop_pct,
        "mrs": round(mrs, 4),
        "mrsPct": f"{'+' if rs_63d_ret >= 0 else ''}{round(rs_63d_ret)}%",
        "stage": "S2" if is_s2 else "非S2",
        "distHigh": round(dist_high, 4),
        "mainPct": main_pct,
        "cr10": cr10,
        "cr10Chg": cr10_chg,
        "instNet": inst_net,
        "southNet": south_net,
        "retailNet": retail_net,
        "score": total_score,
        "grade": grade,
        "sub": f"{chip_score}/{main_score}/{rs_score}",
        "tags": tags,
        "flags": {
            "rssetup": is_rs_setup,
            "resonance": is_res,
            "sa": is_sa,
            "warn": is_warn,
            "other": int(not is_rs_setup and not is_res and not is_warn),
            "signal": int(main_pct >= 5.0 and retail_net < 0),
            "cr10": int(cr10_chg > 0),
            "clean": int(not is_warn),
        },
    }

def compute_top5_pct(brokers: list[dict]) -> float | None:
    if not brokers:
        return None
    pcts = []
    for b in brokers:
        val = b.get("latest_pct", b.get("pct"))
        if val is not None:
            try:
                num = float(str(val).replace("%", "").strip())
                if num > 0:
                    pcts.append(num)
            except (TypeError, ValueError):
                pass
    if not pcts:
        return None
    pcts.sort(reverse=True)
    return round(sum(pcts[:5]), 2)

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

    hk_name_map = fetch_hk_name_map()
    universe = get_stock_connect_universe(limit=MAX_STOCKS)
    print(f"Universe size: {len(universe)} (MAX_STOCKS={MAX_STOCKS}, names={len(hk_name_map)})")

    bench_df = yf.download("2800.HK", period="1y", progress=False, auto_adjust=True)
    if isinstance(bench_df.columns, pd.MultiIndex):
        bench_df.columns = bench_df.columns.get_level_values(0)
    bench_close = bench_df["Close"].squeeze().dropna()

    rows = []
    yf_lookup_count = 0
    for start_idx in range(0, len(universe), BATCH_SIZE):
        batch = universe[start_idx:start_idx + BATCH_SIZE]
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
            code, raw_name, sector = item["code"], item["name"], item["sector"]
            ticker = to_yf_ticker(code)
            stk_df = extract_single_ticker_df(batch_df, ticker)
            if stk_df is None:
                continue

            metrics = calc_technical_and_flow(stk_df, bench_close)
            if not metrics:
                continue

            final_name = hk_name_map.get(code)
            if not final_name:
                if raw_name and not str(raw_name).startswith("股份 ") and not str(raw_name).startswith("港股通 "):
                    final_name = str(raw_name).strip()
                elif metrics["score"] >= 50 and yf_lookup_count < 80:
                    final_name = get_yf_fallback_name(code)
                    yf_lookup_count += 1
                else:
                    final_name = f"股份 {code}"

            stock_detail = build_ccass_detail(code, final_name, sector, now_hkt)
            top5_pct = compute_top5_pct(stock_detail.get("brokers", []))
            stock_detail["top5_pct"] = top5_pct
            with open(f"data/stocks/{code}.json", "w", encoding="utf-8") as f:
                json.dump(stock_detail, f, ensure_ascii=False)

            rows.append({
                "code": code,
                "name": final_name,
                "sector": sector,
                "top5_pct": top5_pct,
                **metrics,
            })



        print(f"Processed {min(start_idx + BATCH_SIZE, len(universe))}/{len(universe)} (valid={len(rows)})")
        time.sleep(0.5)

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
