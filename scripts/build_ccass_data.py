def fetch_hk_name_map() -> dict[str, str]:
    """
    從 akshare 港股現貨列表建立 {5位代號: 股票名稱} 對照表，避免港股通介面缺名稱。
    """
    name_map: dict[str, str] = {}
    for item in SEED_STOCKS:
        c = norm_code5(item["code"])
        if c and item.get("name"):
            name_map[c] = item["name"]

    for fn_name in ["stock_hk_spot_em", "stock_hk_main_board_spot_em"]:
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
            if not code_col or not name_col:
                continue
            for _, row in df.iterrows():
                c = norm_code5(row[code_col])
                nm = str(row[name_col]).strip() if pd.notna(row[name_col]) else ""
                if c and nm and c not in name_map:
                    name_map[c] = nm
            if len(name_map) > 100:
                break
        except Exception as e:
            print(f"[WARN] {fn_name} 取得名稱對照失敗：{e}")

    return name_map
