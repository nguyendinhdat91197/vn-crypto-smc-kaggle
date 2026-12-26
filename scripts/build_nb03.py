"""Generate Notebook 03: SMC Points of Interest (POI) — FVG, Order Block & Premium/Discount."""
from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.12.0",
    },
}

cells = []

cells.append(nbf.v4.new_markdown_cell(
r"""# Bước 3: Vùng Cung/Cầu SMC (POI) — Fair Value Gap (FVG), Order Block (OB) & Premium/Discount

> **Mục tiêu học tập:**
> Ở Bước 2, dữ liệu 5 năm đã chứng minh: **mua đuổi ngay khi `BOS + Displacement` dễ dính nhịp hồi ngắn hạn**. Vậy trong SMC, ta **chờ giá hồi về đâu** để vào lệnh có lợi thế nhất?
>
> Trong Notebook 03 này, ta xây dựng và kiểm chứng định lượng 3 công cụ **POI (Point of Interest)** cốt lõi của SMC — **hoàn toàn nhân quả (Zero Look-Ahead Bias)**:
> 1. **Fair Value Gap (FVG — Khoảng trống Mất cân bằng 3 nến):** Lọc nhiễu theo `ATR(14)`, **tách riêng `Intraday FVG` vs `ATO Gap FVG`** (đặc sản chứng khoán VN), đo tỷ lệ giá quay lại lấp (*Mitigation/Fill Rate*) và hiệu suất bật lại.
> 2. **Order Block (OB — Khối lệnh Tổ chức):** Xác định cây nến ngược màu cuối cùng khởi phát cú `BOS/CHoCH`, đánh dấu thêm hợp lưu `OB + FVG`, và **so sánh trực diện: Chờ hồi về OB vs Mua đuổi tại nến BOS**!
> 3. **Vùng Premium / Discount (Fib 50% của con sóng cấu trúc):** Kiểm chứng định lượng xem lọc **chỉ mua ở vùng Discount (< 50%)** có thực sự vượt trội hơn mua ở vùng Premium (> 50%) không.
"""
))

cells.append(nbf.v4.new_code_cell(
"""import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 135)

KAGGLE_INPUT = Path("/kaggle/input")
LOCAL_DATA = Path("../data")
OUTPUT_DIR = Path("../outputs") if not KAGGLE_INPUT.exists() else Path("/kaggle/working/outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def resolve_data_file(kaggle_rel: str, local_rel: str) -> Path:
    k_path = KAGGLE_INPUT / kaggle_rel
    if k_path.exists():
        return k_path
    if KAGGLE_INPUT.exists():
        fname = Path(kaggle_rel).name
        matches = list(KAGGLE_INPUT.rglob(fname))
        if matches:
            return matches[0]
    l_path = LOCAL_DATA / local_rel
    if l_path.exists():
        return l_path
    raise FileNotFoundError(f"Không tìm thấy dữ liệu ở {k_path} hoặc {l_path}")

def load_clean_data(start_date="2020-08-03", end_date="2025-08-01") -> dict[str, pd.DataFrame]:
    def _clean(path: Path, stype: str) -> pd.DataFrame:
        raw = pd.read_csv(path)
        if stype == "vn30":
            df = raw.rename(columns={
                "time": "Date", "open": "Open", "high": "High",
                "low": "Low", "close": "Close", "volume": "Volume",
            })[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        elif stype == "vnindex":
            df = raw.rename(columns={
                "time": "Date", "open": "Open", "high": "High",
                "low": "Low", "close": "Close", "Volume": "Volume",
            })[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
            df["Date"] = pd.to_datetime(df["Date"], unit="s", errors="coerce").dt.normalize()
        elif stype == "btc":
            df = raw[["Open time", "Open", "High", "Low", "Close", "Volume"]].rename(
                columns={"Open time": "Date"}
            ).copy()
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True).dt.tz_localize(None)
        df = df.dropna(subset=["Date", "Open", "High", "Low", "Close"])
        df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").set_index("Date")
        for c in ["Open", "High", "Low", "Close", "Volume"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["Volume"] = df["Volume"].fillna(0.0)
        return df

    vni = _clean(resolve_data_file("vnstockdata/HOSE_DLY_VNINDEX1D.csv", "vnstock/HOSE_DLY_VNINDEX1D.csv"), "vnindex")
    fpt = _clean(resolve_data_file("stock-prices-vn30-index-vietnam-82025/vn30_dataset/FPT.csv", "vn30/vn30_dataset/FPT.csv"), "vn30")
    hpg = _clean(resolve_data_file("stock-prices-vn30-index-vietnam-82025/vn30_dataset/HPG.csv", "vn30/vn30_dataset/HPG.csv"), "vn30")
    btc4h = _clean(resolve_data_file("bitcoin-historical-datasets-2018-2024/btc_4h_data_2018_to_2025.csv", "btc/btc_4h_data_2018_to_2025.csv"), "btc")

    cnt = btc4h["Close"].resample("1D").count()
    btc1d = btc4h.resample("1D").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    btc1d = btc1d[cnt == 6].dropna()

    return {
        "VNINDEX_1D": vni.loc[start_date:end_date].copy(),
        "FPT_1D": fpt.loc[start_date:end_date].copy(),
        "HPG_1D": hpg.loc[start_date:end_date].copy(),
        "BTC_1D": btc1d.loc[start_date:end_date].copy(),
        "BTC_4H": btc4h.loc[start_date:end_date].copy(),
    }

data = load_clean_data()
for k, v in data.items():
    print(f"{k:12s}: {len(v):5d} nến")
"""
))

cells.append(nbf.v4.new_markdown_cell(
r"""## 1. Xây dựng Engine SMC đầy đủ (Cấu trúc + FVG + Order Block + Premium/Discount)

### Các quy tắc nhân quả (Zero Look-Ahead Bias):
1. **ATR(14):** Dùng để lọc các FVG có ý nghĩa (`gap_size >= 0.25 × ATR(14)`), giúp ngưỡng lọc tự thích ứng với từng thị trường (VNINDEX ~1.1% vs BTC ~3.9%).
2. **Tách `Intraday FVG` vs `ATO Gap FVG`:**
   - Nếu tại nến `i-1` hoặc nến `i` có `|Open - prev_Close| / prev_Close >= 0.5%` → phân loại là **`ATO_GAP_FVG`**.
   - Ngược lại → **`INTRADAY_FVG`** (mất cân bằng thuần do lực đẩy khớp lệnh liên tục).
3. **Order Block (OB):**
   - Chỉ được tạo **tại thời điểm nến `t_break` đóng cửa xác nhận `BOS` hoặc `CHoCH`** (không bao giờ đánh dấu OB trước khi phá vỡ xảy ra!).
   - **Bullish OB:** Cây nến đỏ (`Close < Open`) gần nhất nằm trong đoạn sóng đẩy trước `t_break` (tìm ngược tối đa 15 nến về tới đáy sóng gần nhất).
   - **Bearish OB:** Cây nến xanh (`Close > Open`) gần nhất nằm trong đoạn sóng giảm trước `t_break`.
   - **Hợp lưu `OB + FVG`:** Ghi nhận `has_fvg = True` nếu trong đoạn đẩy từ OB đến `t_break` có xuất hiện FVG cùng chiều.
4. **Premium / Discount (Fib 50% nhân quả):**
   - Tính từ cặp `(confirmed_swing_high, confirmed_swing_low)` mới nhất đang hiệu lực tại nến `t`:
     $$\text{pos\_in\_range}_t = \frac{\text{Price}_t - \text{SwingLow}}{\text{SwingHigh} - \text{SwingLow}}$$
   - `< 0.50` → **Discount (Vùng giá rẻ)**; `>= 0.50` → **Premium (Vùng giá đắt)**.
"""
))

cells.append(nbf.v4.new_code_cell(
"""def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_c = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_c).abs(),
        (df["Low"] - prev_c).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=5).mean()


def detect_smc_poi(df: pd.DataFrame, left: int = 5, right: int = 5, fvg_atr_mult: float = 0.25, max_wait_bars: int = 35):
    \"\"\"
    Phát hiện đồng bộ Cấu trúc SMC (Swing, BOS/CHoCH), FVG, Order Block và Premium/Discount.
    Hoàn toàn nhân quả (Zero Look-Ahead Bias).
    \"\"\"
    out = df.copy()
    n = len(out)
    out["atr14"] = compute_atr(out, 14)
    out["gap_pct"] = (out["Open"] - out["Close"].shift(1)).abs() / out["Close"].shift(1) * 100.0

    for h in (5, 10, 20):
        out[f"fwd_ret_{h}"] = (out["Close"].shift(-h) / out["Close"] - 1.0) * 100.0

    opens = out["Open"].to_numpy()
    highs = out["High"].to_numpy()
    lows = out["Low"].to_numpy()
    closes = out["Close"].to_numpy()
    atrs = out["atr14"].to_numpy()
    gaps = out["gap_pct"].fillna(0.0).to_numpy()
    dates = out.index

    # --- A. Swing High / Low nhân quả ---
    is_sh = np.zeros(n, dtype=bool)
    is_sl = np.zeros(n, dtype=bool)
    for i in range(left, n - right):
        win_h = highs[i - left : i + right + 1]
        win_l = lows[i - left : i + right + 1]
        if highs[i] == win_h.max() and highs[i] > highs[i + 1 : i + right + 1].max() and highs[i] >= highs[i - left : i].max():
            is_sh[i] = True
        if lows[i] == win_l.min() and lows[i] < lows[i + 1 : i + right + 1].min() and lows[i] <= lows[i - left : i].min():
            is_sl[i] = True

    out["is_swing_high"] = is_sh
    out["is_swing_low"] = is_sl

    confirm_sh = {i + right: i for i in range(n) if is_sh[i] and i + right < n}
    confirm_sl = {i + right: i for i in range(n) if is_sl[i] and i + right < n}

    # --- B. State machine Cấu trúc + Premium/Discount + Order Blocks ---
    trend = 0
    active_sh = None
    active_sl = None
    last_sh_lvl = np.nan
    last_sl_lvl = np.nan

    trend_arr = np.zeros(n, dtype=int)
    eq_arr = np.full(n, np.nan)
    range_high_arr = np.full(n, np.nan)
    range_low_arr = np.full(n, np.nan)
    pd_pos_arr = np.full(n, np.nan)  # < 0.5 = Discount, >= 0.5 = Premium

    bos_events = []
    order_blocks = []

    # Cờ FVG nhanh tại mỗi bar i (xác nhận khi bar i đóng cửa)
    bull_fvg_bar = np.zeros(n, dtype=bool)
    bear_fvg_bar = np.zeros(n, dtype=bool)
    fvgs = []

    for t in range(n):
        # 1. Ghi nhận FVG xác nhận tại cuối nến t (bộ 3 nến t-2, t-1, t)
        if t >= 2 and not np.isnan(atrs[t]) and atrs[t] > 0:
            # Bullish FVG: Low[t] > High[t-2]
            if lows[t] > highs[t - 2]:
                width = lows[t] - highs[t - 2]
                if width >= fvg_atr_mult * atrs[t]:
                    bull_fvg_bar[t] = True
                    is_ato = (gaps[t - 1] >= 0.5) or (gaps[t] >= 0.5)
                    fvgs.append({
                        "direction": "BULL",
                        "created_idx": t,
                        "mid_idx": t - 1,
                        "created_date": dates[t],
                        "bottom": float(highs[t - 2]),
                        "top": float(lows[t]),
                        "mid": float((highs[t - 2] + lows[t]) / 2.0),
                        "width_atr": round(float(width / atrs[t]), 2),
                        "fvg_source": "ATO_GAP" if is_ato else "INTRADAY",
                        "trend_at_creation": trend,
                        "aligned_with_trend": (trend == 1),
                    })
            # Bearish FVG: High[t] < Low[t-2]
            if highs[t] < lows[t - 2]:
                width = lows[t - 2] - highs[t]
                if width >= fvg_atr_mult * atrs[t]:
                    bear_fvg_bar[t] = True
                    is_ato = (gaps[t - 1] >= 0.5) or (gaps[t] >= 0.5)
                    fvgs.append({
                        "direction": "BEAR",
                        "created_idx": t,
                        "mid_idx": t - 1,
                        "created_date": dates[t],
                        "bottom": float(highs[t]),
                        "top": float(lows[t - 2]),
                        "mid": float((highs[t] + lows[t - 2]) / 2.0),
                        "width_atr": round(float(width / atrs[t]), 2),
                        "fvg_source": "ATO_GAP" if is_ato else "INTRADAY",
                        "trend_at_creation": trend,
                        "aligned_with_trend": (trend == -1),
                    })

        # 2. Kiểm tra BOS / CHoCH -> Sinh Order Block nhân quả tại t
        if active_sh is not None and not active_sh["broken"] and closes[t] > active_sh["level"]:
            etype = "BULL_CHOCH" if trend == -1 else "BULL_BOS"
            active_sh["broken"] = True
            trend = 1
            bos_events.append({
                "event_idx": t, "event_date": dates[t], "event_type": etype,
                "level": active_sh["level"], "close": closes[t],
                "fwd_ret_5": out["fwd_ret_5"].iloc[t],
                "fwd_ret_10": out["fwd_ret_10"].iloc[t],
                "fwd_ret_20": out["fwd_ret_20"].iloc[t],
            })
            # Tìm Bullish OB: nến đỏ cuối cùng trước nhịp tăng phá đỉnh (trong vòng 15 nến trước t)
            search_start = max(active_sh["pivot_idx"], t - 15)
            ob_idx = None
            for j in range(t - 1, search_start - 1, -1):
                if closes[j] < opens[j]:
                    ob_idx = j
                    break
            if ob_idx is not None:
                has_fvg_conf = bool(bull_fvg_bar[ob_idx : min(n, t + 2)].any())
                order_blocks.append({
                    "direction": "BULL",
                    "break_type": etype,
                    "ob_idx": ob_idx,
                    "ob_date": dates[ob_idx],
                    "confirmed_idx": t,
                    "confirmed_date": dates[t],
                    "bottom": float(lows[ob_idx]),
                    "top": float(highs[ob_idx]),
                    "mid": float((lows[ob_idx] + highs[ob_idx]) / 2.0),
                    "has_fvg_confluence": has_fvg_conf,
                })

        if active_sl is not None and not active_sl["broken"] and closes[t] < active_sl["level"]:
            etype = "BEAR_CHOCH" if trend == 1 else "BEAR_BOS"
            active_sl["broken"] = True
            trend = -1
            bos_events.append({
                "event_idx": t, "event_date": dates[t], "event_type": etype,
                "level": active_sl["level"], "close": closes[t],
                "fwd_ret_5": out["fwd_ret_5"].iloc[t],
                "fwd_ret_10": out["fwd_ret_10"].iloc[t],
                "fwd_ret_20": out["fwd_ret_20"].iloc[t],
            })
            search_start = max(active_sl["pivot_idx"], t - 15)
            ob_idx = None
            for j in range(t - 1, search_start - 1, -1):
                if closes[j] > opens[j]:
                    ob_idx = j
                    break
            if ob_idx is not None:
                has_fvg_conf = bool(bear_fvg_bar[ob_idx : min(n, t + 2)].any())
                order_blocks.append({
                    "direction": "BEAR",
                    "break_type": etype,
                    "ob_idx": ob_idx,
                    "ob_date": dates[ob_idx],
                    "confirmed_idx": t,
                    "confirmed_date": dates[t],
                    "bottom": float(lows[ob_idx]),
                    "top": float(highs[ob_idx]),
                    "mid": float((lows[ob_idx] + highs[ob_idx]) / 2.0),
                    "has_fvg_confluence": has_fvg_conf,
                })

        # 3. Cập nhật Swing xác nhận sau đóng nến t -> cập nhật Premium/Discount
        if t in confirm_sh:
            p_idx = confirm_sh[t]
            active_sh = {"pivot_idx": p_idx, "level": float(highs[p_idx]), "broken": False}
            last_sh_lvl = float(highs[p_idx])
        if t in confirm_sl:
            p_idx = confirm_sl[t]
            active_sl = {"pivot_idx": p_idx, "level": float(lows[p_idx]), "broken": False}
            last_sl_lvl = float(lows[p_idx])

        trend_arr[t] = trend
        if not np.isnan(last_sh_lvl) and not np.isnan(last_sl_lvl) and last_sh_lvl > last_sl_lvl:
            range_high_arr[t] = last_sh_lvl
            range_low_arr[t] = last_sl_lvl
            eq_arr[t] = (last_sh_lvl + last_sl_lvl) / 2.0
            pd_pos_arr[t] = (closes[t] - last_sl_lvl) / (last_sh_lvl - last_sl_lvl)

    out["smc_trend"] = trend_arr
    out["range_high"] = range_high_arr
    out["range_low"] = range_low_arr
    out["eq_50"] = eq_arr
    out["pd_pos"] = pd_pos_arr

    # --- C. Theo dõi vòng đời Retest / Mitigation cho FVG & Order Block (Causal!) ---
    def _track_zones(zones: list[dict], start_col: str, max_wait: int) -> pd.DataFrame:
        enriched = []
        for z in zones:
            s_idx = z[start_col]
            is_bull = z["direction"] == "BULL"
            top, bot = z["top"], z["bottom"]
            touch_idx = None
            invalid_idx = None
            held_5 = np.nan
            zone_zone_pd = np.nan

            limit_end = min(n, s_idx + 1 + max_wait)
            for k in range(s_idx + 1, limit_end):
                if touch_idx is None:
                    touched = (lows[k] <= top) if is_bull else (highs[k] >= bot)
                    if touched:
                        touch_idx = k
                        # Xác định vùng giá tại thời điểm chạm là Discount (<0.5) hay Premium (>=0.5)
                        if not np.isnan(range_high_arr[k]) and not np.isnan(range_low_arr[k]) and range_high_arr[k] > range_low_arr[k]:
                            zone_zone_pd = (z["mid"] - range_low_arr[k]) / (range_high_arr[k] - range_low_arr[k])
                        # Kiểm tra xem có giữ được biên ngoài OB/FVG trong 5 nến kể từ lúc chạm không
                        end_h = min(n, k + 5)
                        if is_bull:
                            held_5 = bool((closes[k:end_h] >= bot).all())
                        else:
                            held_5 = bool((closes[k:end_h] <= top).all())
                # Kiểm tra khi nào bị đóng cửa xuyên thủng (Invalidated)
                if invalid_idx is None:
                    broken = (closes[k] < bot) if is_bull else (closes[k] > top)
                    if broken:
                        invalid_idx = k
                if touch_idx is not None and invalid_idx is not None:
                    break

            rec = dict(z)
            rec["touched"] = touch_idx is not None
            rec["touch_idx"] = touch_idx
            rec["touch_date"] = dates[touch_idx] if touch_idx is not None else pd.NaT
            rec["bars_to_touch"] = (touch_idx - s_idx) if touch_idx is not None else np.nan
            rec["invalid_idx"] = invalid_idx
            rec["held_5bars"] = held_5
            rec["zone_pd_pos"] = round(float(zone_zone_pd), 3) if not np.isnan(zone_zone_pd) else np.nan
            rec["in_discount"] = (zone_zone_pd < 0.5) if not np.isnan(zone_zone_pd) else np.nan
            if touch_idx is not None:
                rec["ret_5_after_touch"] = out["fwd_ret_5"].iloc[touch_idx]
                rec["ret_10_after_touch"] = out["fwd_ret_10"].iloc[touch_idx]
                rec["ret_20_after_touch"] = out["fwd_ret_20"].iloc[touch_idx]
            else:
                rec["ret_5_after_touch"] = np.nan
                rec["ret_10_after_touch"] = np.nan
                rec["ret_20_after_touch"] = np.nan
            enriched.append(rec)
        return pd.DataFrame(enriched)

    fvg_df = _track_zones(fvgs, start_col="created_idx", max_wait=max_wait_bars)
    ob_df = _track_zones(order_blocks, start_col="confirmed_idx", max_wait=max_wait_bars + 10)
    bos_df = pd.DataFrame(bos_events)
    return out, fvg_df, ob_df, bos_df

# Chạy cho cả 5 tài sản (dùng k=5 cho 1D, và k=3 cho BTC_4H Internal để đúng khung giao dịch thực tế)
poi_results = {}
for name, df in data.items():
    k = 3 if name.endswith("4H") else 5
    poi_results[name] = detect_smc_poi(df, left=k, right=k)

print("=== TỔNG QUAN FVG & ORDER BLOCK (2020–2025) ===")
ov_rows = []
for name, (edf, fvg_df, ob_df, bos_df) in poi_results.items():
    ato_share = (fvg_df["fvg_source"] == "ATO_GAP").mean() * 100 if len(fvg_df) else 0
    fvg_fill = fvg_df["touched"].mean() * 100 if len(fvg_df) else 0
    ob_retest = ob_df["touched"].mean() * 100 if len(ob_df) else 0
    ob_fvg_conf = ob_df["has_fvg_confluence"].mean() * 100 if len(ob_df) else 0
    ov_rows.append({
        "Asset": name,
        "Total FVGs": len(fvg_df),
        "ATO Gap FVG (%)": round(ato_share, 1),
        "FVG Fill Rate 35b (%)": round(fvg_fill, 1),
        "Median Bars to Fill": round(fvg_df["bars_to_touch"].median(), 1) if len(fvg_df) else np.nan,
        "Total OBs": len(ob_df),
        "OB Retest Rate (%)": round(ob_retest, 1),
        "OB + FVG Conf (%)": round(ob_fvg_conf, 1),
    })

ov_df = pd.DataFrame(ov_rows)
print(ov_df.to_string(index=False))
ov_df.to_csv(OUTPUT_DIR / "step3_poi_overview.csv", index=False)
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 2. Kiểm chứng Định lượng 3 Giả thuyết Cốt lõi của SMC

Ta dùng đúng dữ liệu 5 năm (`2020–2025`) để trả lời 3 câu hỏi thực chiến bằng con số:
1. **Chờ hồi về `Bullish OB` hoặc `Bullish FVG (thuận trend)`** có tốt hơn **mua đuổi ngay tại nến `BULL_BOS`** không?
2. Trên **Chứng khoán VN (`FPT`, `HPG`, `VNINDEX`)**, `Intraday FVG` (mất cân bằng trong phiên) khác gì `ATO Gap FVG` (khoảng trống nhảy giá mở cửa)?
3. **Bộ lọc `Discount (< 50%)` vs `Premium (> 50%)`:** Vào lệnh Long tại POI nằm ở vùng **Discount** có thực sự thắng cao hơn và lời tốt hơn vùng **Premium** không?
"""
))

cells.append(nbf.v4.new_code_cell(
"""# --- Kiểm chứng 1: So sánh trực diện Mua đuổi BULL_BOS vs Chờ Retest Bullish OB vs Retest Bullish FVG (thuận trend) ---
comp_rows = []
for name, (_, fvg_df, ob_df, bos_df) in poi_results.items():
    # 1. Mua đuổi BULL_BOS
    b_bos = bos_df[bos_df["event_type"] == "BULL_BOS"].dropna(subset=["fwd_ret_10"])
    if len(b_bos):
        comp_rows.append({
            "Asset": name, "EntryType": "1. Chase BULL_BOS",
            "Count": len(b_bos),
            "Avg +5 (%)": round(b_bos["fwd_ret_5"].mean(), 2),
            "Avg +10 (%)": round(b_bos["fwd_ret_10"].mean(), 2),
            "Avg +20 (%)": round(b_bos["fwd_ret_20"].mean(), 2),
            "WinRate +10 (%)": round((b_bos["fwd_ret_10"] > 0).mean() * 100, 1),
        })
    # 2. Chờ hồi về Bullish OB
    b_ob = ob_df[(ob_df["direction"] == "BULL") & (ob_df["touched"])].dropna(subset=["ret_10_after_touch"])
    if len(b_ob):
        comp_rows.append({
            "Asset": name, "EntryType": "2. Retest Bullish OB",
            "Count": len(b_ob),
            "Avg +5 (%)": round(b_ob["ret_5_after_touch"].mean(), 2),
            "Avg +10 (%)": round(b_ob["ret_10_after_touch"].mean(), 2),
            "Avg +20 (%)": round(b_ob["ret_20_after_touch"].mean(), 2),
            "WinRate +10 (%)": round((b_ob["ret_10_after_touch"] > 0).mean() * 100, 1),
        })
    # 3. Chờ hồi về Bullish FVG thuận trend
    b_fvg = fvg_df[(fvg_df["direction"] == "BULL") & (fvg_df["aligned_with_trend"]) & (fvg_df["touched"])].dropna(subset=["ret_10_after_touch"])
    if len(b_fvg):
        comp_rows.append({
            "Asset": name, "EntryType": "3. Retest Bull FVG (Trend)",
            "Count": len(b_fvg),
            "Avg +5 (%)": round(b_fvg["ret_5_after_touch"].mean(), 2),
            "Avg +10 (%)": round(b_fvg["ret_10_after_touch"].mean(), 2),
            "Avg +20 (%)": round(b_fvg["ret_20_after_touch"].mean(), 2),
            "WinRate +10 (%)": round((b_fvg["ret_10_after_touch"] > 0).mean() * 100, 1),
        })

comp_df = pd.DataFrame(comp_rows)
print("=== KIỂM CHỨNG 1: MUA ĐUỔI BULL_BOS vs CHỜ HỒI VỀ OB vs BULLISH FVG (THUẬN TREND) ===")
print(comp_df.to_string(index=False))
comp_df.to_csv(OUTPUT_DIR / "step3_bos_vs_poi_comparison.csv", index=False)

# --- Kiểm chứng 2: Chứng khoán VN — Intraday FVG vs ATO Gap FVG (gộp VNINDEX + FPT + HPG) ---
vn_fvgs = pd.concat([poi_results[a][1].assign(Asset=a) for a in ["VNINDEX_1D", "FPT_1D", "HPG_1D"]], ignore_index=True)
ato_rows = []
for src in ["INTRADAY", "ATO_GAP"]:
    sub = vn_fvgs[(vn_fvgs["fvg_source"] == src) & (vn_fvgs["direction"] == "BULL")]
    touched = sub[sub["touched"]].dropna(subset=["ret_10_after_touch"])
    ato_rows.append({
        "VN Bull FVG Source": src,
        "Total": len(sub),
        "Fill Rate (%)": round(sub["touched"].mean() * 100, 1),
        "Hold 5-bar (%)": round(touched["held_5bars"].mean() * 100, 1) if len(touched) else np.nan,
        "Avg +5 (%)": round(touched["ret_5_after_touch"].mean(), 2) if len(touched) else np.nan,
        "Avg +10 (%)": round(touched["ret_10_after_touch"].mean(), 2) if len(touched) else np.nan,
        "WinRate +10 (%)": round((touched["ret_10_after_touch"] > 0).mean() * 100, 1) if len(touched) else np.nan,
    })
ato_df = pd.DataFrame(ato_rows)
print("\\n=== KIỂM CHỨNG 2: CHỨNG KHOÁN VN — BULLISH INTRADAY FVG vs ATO GAP FVG ===")
print(ato_df.to_string(index=False))

# --- Kiểm chứng 3: Premium (>50%) vs Discount (<50%) khi mua hồi về Bullish FVG / OB ---
pd_rows = []
for group_name, asset_list in [("VN Stocks (1D)", ["VNINDEX_1D", "FPT_1D", "HPG_1D"]), ("BTC (1D)", ["BTC_1D"]), ("BTC (4H)", ["BTC_4H"])]:
    fvg_cat = pd.concat([poi_results[a][1] for a in asset_list], ignore_index=True)
    ob_cat = pd.concat([poi_results[a][2] for a in asset_list], ignore_index=True)
    # Gộp tất cả Bullish POI (FVG thuận trend + Bullish OB) đã được chạm
    bull_fvg_t = fvg_cat[(fvg_cat["direction"] == "BULL") & (fvg_cat["aligned_with_trend"]) & (fvg_cat["touched"])][["in_discount", "held_5bars", "ret_5_after_touch", "ret_10_after_touch", "ret_20_after_touch"]]
    bull_ob_t = ob_cat[(ob_cat["direction"] == "BULL") & (ob_cat["touched"])][["in_discount", "held_5bars", "ret_5_after_touch", "ret_10_after_touch", "ret_20_after_touch"]]
    both = pd.concat([bull_fvg_t, bull_ob_t], ignore_index=True).dropna(subset=["in_discount", "ret_10_after_touch"])

    for is_disc, lbl in [(True, "Discount (<50%)"), (False, "Premium (>=50%)")]:
        sub = both[both["in_discount"] == is_disc]
        if len(sub) == 0:
            continue
        pd_rows.append({
            "Market": group_name,
            "Zone": lbl,
            "Count": len(sub),
            "Hold 5b (%)": round(sub["held_5bars"].mean() * 100, 1),
            "Avg +5 (%)": round(sub["ret_5_after_touch"].mean(), 2),
            "Avg +10 (%)": round(sub["ret_10_after_touch"].mean(), 2),
            "Avg +20 (%)": round(sub["ret_20_after_touch"].mean(), 2),
            "WinRate +10 (%)": round((sub["ret_10_after_touch"] > 0).mean() * 100, 1),
        })

pd_df = pd.DataFrame(pd_rows)
print("\\n=== KIỂM CHỨNG 3: HIỆU ỨNG VÙNG DISCOUNT (<50%) vs PREMIUM (>=50%) KHI MUA TẠI POI ===")
print(pd_df.to_string(index=False))
pd_df.to_csv(OUTPUT_DIR / "step3_premium_discount_stats.csv", index=False)
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 3. Vẽ Biểu đồ Vùng POI SMC (`Order Block`, `FVG`, `Equilibrium 50%` & Điểm `Retest`)

Cách đọc biểu đồ dưới đây:
- **Hộp viền đậm (`OB+` xanh lá / `OB-` đỏ):** **Order Block** sinh ra từ cú phá vỡ cấu trúc (`BOS/CHoCH`), kéo dài đến khi bị đóng xuyên thủng (hoặc tới hiện tại nếu chưa bị xuyên thủng).
- **Hộp mờ không viền đậm (`FVG` xanh dương / hồng):** **Fair Value Gap** hợp lệ (`>= 0.25 ATR`) chưa bị phá hủy.
- **Đường nét đứt tím (`EQ 50%`):** Mức cân bằng **Premium / Discount** của con sóng cấu trúc nhân quả tại từng thời điểm (dưới đường này là **Discount** — vùng ưu tiên canh mua!).
- **Chấm kim cương (`◆` xanh đậm / cam):** Điểm **Retest** khi giá quay về chạm vào `Bullish OB` / `Bearish OB`!
"""
))

cells.append(nbf.v4.new_code_cell(
"""def plot_smc_poi_chart(
    df_en: pd.DataFrame,
    fvg_df: pd.DataFrame,
    ob_df: pd.DataFrame,
    title: str,
    save_path: Path,
    n_bars: int = 135,
):
    total_n = len(df_en)
    start_idx = max(0, total_n - n_bars)
    sub = df_en.iloc[start_idx:].copy()
    sub_len = len(sub)

    fig, (ax, ax_vol) = plt.subplots(
        2, 1, figsize=(16, 8.8), sharex=True,
        gridspec_kw={"height_ratios": [4.2, 1.0], "hspace": 0.04}
    )

    opens = sub["Open"].to_numpy()
    highs = sub["High"].to_numpy()
    lows = sub["Low"].to_numpy()
    closes = sub["Close"].to_numpy()
    vols = sub["Volume"].to_numpy()
    xs = np.arange(sub_len)
    up = closes >= opens
    bar_colors = np.where(up, "#10B981", "#EF4444")

    # 1. Vẽ FVG (lọc hiển thị các FVG rõ nhất >= 0.45 ATR trong cửa sổ để biểu đồ thoáng đẹp)
    fvg_win = fvg_df[(fvg_df["created_idx"] >= start_idx) & (fvg_df["width_atr"] >= 0.45)].copy()
    for _, row in fvg_win.iterrows():
        x0 = int(row["mid_idx"] - start_idx)
        # Kéo dài tối đa 25 nến hoặc đến khi bị xuyên thủng
        if pd.notna(row["invalid_idx"]):
            x1 = min(sub_len - 1, int(row["invalid_idx"] - start_idx))
        else:
            x1 = min(sub_len - 1, x0 + 28)
        if x1 <= x0:
            x1 = min(sub_len - 1, x0 + 3)
        is_bull = row["direction"] == "BULL"
        fc = "#3B82F6" if is_bull else "#EC4899"
        rect = mpatches.Rectangle(
            (x0, row["bottom"]), x1 - x0, row["top"] - row["bottom"],
            facecolor=fc, edgecolor="none", alpha=0.18, zorder=1
        )
        ax.add_patch(rect)

    # 2. Vẽ Order Blocks (tất cả OB hình thành trong cửa sổ)
    ob_win = ob_df[ob_df["confirmed_idx"] >= start_idx].copy()
    for _, row in ob_win.iterrows():
        x0 = max(0, int(row["ob_idx"] - start_idx))
        if pd.notna(row["invalid_idx"]):
            x1 = min(sub_len - 1, int(row["invalid_idx"] - start_idx))
        else:
            x1 = sub_len - 1
        x1 = max(x1, min(sub_len - 1, x0 + 6))
        is_bull = row["direction"] == "BULL"
        fc = "#059669" if is_bull else "#DC2626"
        rect = mpatches.Rectangle(
            (x0, row["bottom"]), x1 - x0, row["top"] - row["bottom"],
            facecolor=fc, edgecolor=fc, alpha=0.22, linewidth=1.3, zorder=2
        )
        ax.add_patch(rect)
        tag = ("OB+★" if row["has_fvg_confluence"] else "OB+") if is_bull else ("OB-★" if row["has_fvg_confluence"] else "OB-")
        ax.text(
            x0 + 0.4, row["top"] if not is_bull else row["bottom"],
            tag, color=fc, fontsize=8, fontweight="bold",
            va="bottom" if not is_bull else "top", zorder=5
        )
        # Đánh dấu điểm Retest OB
        if row["touched"] and pd.notna(row["touch_idx"]):
            tx = int(row["touch_idx"] - start_idx)
            if 0 <= tx < sub_len:
                ty = lows[tx] if is_bull else highs[tx]
                ax.scatter([tx], [ty], marker="D", s=62, color="#047857" if is_bull else "#B91C1C",
                           edgecolors="white", linewidths=1.0, zorder=7)

    # 3. Vẽ đường Equilibrium 50% (Premium / Discount động)
    eq_vals = sub["eq_50"].to_numpy()
    ax.plot(xs, eq_vals, color="#7C3AED", linestyle="--", linewidth=1.3, alpha=0.8, label="Equilibrium 50% (Trên=Premium / Dưới=Discount)", zorder=4)

    # 4. Vẽ nến OHLC & Volume
    ax.vlines(xs, lows, highs, color=bar_colors, linewidth=1.0, zorder=3)
    body_bottom = np.minimum(opens, closes)
    body_height = np.maximum(np.abs(closes - opens), (highs.max() - lows.min()) * 0.0012)
    ax.bar(xs, body_height, bottom=body_bottom, width=0.62, color=bar_colors, edgecolor=bar_colors, linewidth=0.5, zorder=4)
    ax_vol.bar(xs, vols, width=0.62, color=np.where(up, "#6EE7B7", "#FCA5A5"), edgecolor="none", zorder=2)

    # 5. Trục X & Chú giải
    tick_step = max(1, sub_len // 10)
    tick_pos = np.arange(0, sub_len, tick_step)
    is_intraday = (sub.index[1] - sub.index[0]) < pd.Timedelta(hours=12)
    fmt = "%m-%d %Hh" if is_intraday else "%Y-%m-%d"
    ax_vol.set_xticks(tick_pos)
    ax_vol.set_xticklabels([sub.index[i].strftime(fmt) for i in tick_pos], rotation=20, ha="right", fontsize=9)

    price_span = highs.max() - lows.min()
    ax.set_ylim(lows.min() - price_span * 0.06, highs.max() + price_span * 0.08)
    ax.set_xlim(-1.5, sub_len + 1.5)
    ax.set_ylabel("Giá", fontsize=11)
    ax_vol.set_ylabel("Volume", fontsize=10)
    ax.grid(True, linestyle=":", color="#D1D5DB", alpha=0.8)
    ax_vol.grid(True, linestyle=":", color="#D1D5DB", alpha=0.8)

    legend_handles = [
        mpatches.Patch(facecolor="#059669", edgecolor="#059669", alpha=0.35, label="Bullish Order Block (★ = có FVG hợp lưu)"),
        mpatches.Patch(facecolor="#DC2626", edgecolor="#DC2626", alpha=0.35, label="Bearish Order Block"),
        mpatches.Patch(facecolor="#3B82F6", alpha=0.25, label="Bullish FVG (>= 0.45 ATR)"),
        mpatches.Patch(facecolor="#EC4899", alpha=0.25, label="Bearish FVG (>= 0.45 ATR)"),
        Line2D([0], [0], color="#7C3AED", lw=1.5, ls="--", label="Equilibrium 50% (Dưới=Discount / Trên=Premium)"),
        Line2D([0], [0], color="#047857", marker="D", lw=0, markersize=7, label="Điểm Retest Bullish OB"),
        Line2D([0], [0], color="#B91C1C", marker="D", lw=0, markersize=7, label="Điểm Retest Bearish OB"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", ncol=2, fontsize=8.3, framealpha=0.92)
    ax.set_title(title, fontsize=13.5, fontweight="bold", pad=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved: {save_path} | OBs in window={len(ob_win)}, FVGs shown={len(fvg_win)}")

plot_smc_poi_chart(
    poi_results["FPT_1D"][0], poi_results["FPT_1D"][1], poi_results["FPT_1D"][2],
    "FPT (HOSE - 1D) — Bản đồ POI SMC: Order Block, FVG & Equilibrium 50% (135 phiên gần nhất)",
    OUTPUT_DIR / "08_smc_poi_fpt_1d.png",
    n_bars=135,
)

plot_smc_poi_chart(
    poi_results["BTC_1D"][0], poi_results["BTC_1D"][1], poi_results["BTC_1D"][2],
    "BTC/USDT (Binance - 1D) — Bản đồ POI SMC: Order Block, FVG & Equilibrium 50% (135 phiên gần nhất)",
    OUTPUT_DIR / "09_smc_poi_btc_1d.png",
    n_bars=135,
)

plot_smc_poi_chart(
    poi_results["BTC_4H"][0], poi_results["BTC_4H"][1], poi_results["BTC_4H"][2],
    "BTC/USDT (Binance - 4H) — Bản đồ POI SMC Nội bộ (k=3): OB, FVG & Retest (140 nến gần nhất)",
    OUTPUT_DIR / "10_smc_poi_btc_4h.png",
    n_bars=140,
)
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 4. Dashboard Định lượng Bước 3: Tỷ lệ lấp FVG, Chờ Retest POI vs Mua đuổi BOS, và Bộ lọc Discount/Premium"""
))

cells.append(nbf.v4.new_code_cell(
"""plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6))
fig.suptitle("Bước 3: Kiểm chứng Định lượng POI SMC (FVG, Order Block & Premium/Discount) — 2020–2025",
             fontsize=14, fontweight="bold", y=1.02)

assets = ["VNINDEX_1D", "FPT_1D", "HPG_1D", "BTC_1D", "BTC_4H"]
x = np.arange(len(assets))

# Panel 1: Tỷ lệ FVG được giá quay lại chạm/lấp (Fill Rate %) & tỷ trọng ATO Gap FVG
ax = axes[0]
w = 0.36
fill_rates = ov_df.set_index("Asset").loc[assets, "FVG Fill Rate 35b (%)"].to_numpy()
ato_rates = ov_df.set_index("Asset").loc[assets, "ATO Gap FVG (%)"].to_numpy()
ax.bar(x - w/2, fill_rates, width=w, color="#3B82F6", label="Tỷ lệ FVG được lấp (35 nến)")
ax.bar(x + w/2, ato_rates, width=w, color="#F59E0B", label="% FVG có nguồn gốc Gap ATO")
for i, (v1, v2) in enumerate(zip(fill_rates, ato_rates)):
    ax.text(i - w/2, v1 + 1.2, f"{v1:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.text(i + w/2, v2 + 1.2, f"{v2:.0f}%", ha="center", fontsize=8.5)
ax.set_xticks(x)
ax.set_xticklabels(assets, rotation=14)
ax.set_ylim(0, 108)
ax.set_title("1. Tỷ lệ lấp FVG (Fill Rate) & Nguồn gốc Gap ATO")
ax.set_ylabel("%")
ax.legend(fontsize=8.5)

# Panel 2: So sánh Lợi suất TB +10 nến: Mua đuổi BULL_BOS vs Chờ Retest OB vs Bullish FVG (Trend)
ax = axes[1]
piv_c = comp_df.pivot(index="Asset", columns="EntryType", values="Avg +10 (%)").reindex(assets)
w = 0.26
c1 = piv_c.get("1. Chase BULL_BOS", pd.Series(0, index=assets)).fillna(0).to_numpy()
c2 = piv_c.get("2. Retest Bullish OB", pd.Series(0, index=assets)).fillna(0).to_numpy()
c3 = piv_c.get("3. Retest Bull FVG (Trend)", pd.Series(0, index=assets)).fillna(0).to_numpy()
ax.bar(x - w, c1, width=w, color="#9CA3AF", label="Mua đuổi BULL_BOS")
ax.bar(x, c2, width=w, color="#059669", label="Chờ Retest Bullish OB")
ax.bar(x + w, c3, width=w, color="#2563EB", label="Chờ Retest Bull FVG")
ax.axhline(0, color="#374151", lw=1.0)
for i, (a, b, c) in enumerate(zip(c1, c2, c3)):
    ax.text(i - w, a + (0.12 if a >= 0 else -0.32), f"{a:+.1f}%", ha="center", fontsize=7.5)
    ax.text(i, b + (0.12 if b >= 0 else -0.32), f"{b:+.1f}%", ha="center", fontsize=7.5, fontweight="bold")
    ax.text(i + w, c + (0.12 if c >= 0 else -0.32), f"{c:+.1f}%", ha="center", fontsize=7.5)
ax.set_xticks(x)
ax.set_xticklabels(assets, rotation=14)
ax.set_title("2. Avg Return +10 nến: Mua đuổi BOS vs Chờ Retest POI")
ax.set_ylabel("Avg Forward Return +10 (%)")
ax.legend(fontsize=8.3)

# Panel 3: Hiệu ứng Discount (<50%) vs Premium (>=50%)
ax = axes[2]
mkts = ["VN Stocks (1D)", "BTC (1D)", "BTC (4H)"]
xm = np.arange(len(mkts))
piv_pd = pd_df.pivot(index="Market", columns="Zone", values="Avg +10 (%)").reindex(mkts)
piv_wr = pd_df.pivot(index="Market", columns="Zone", values="WinRate +10 (%)").reindex(mkts)
d_vals = piv_pd.get("Discount (<50%)", pd.Series(0, index=mkts)).fillna(0).to_numpy()
p_vals = piv_pd.get("Premium (>=50%)", pd.Series(0, index=mkts)).fillna(0).to_numpy()
d_wr = piv_wr.get("Discount (<50%)", pd.Series(0, index=mkts)).fillna(0).to_numpy()
p_wr = piv_wr.get("Premium (>=50%)", pd.Series(0, index=mkts)).fillna(0).to_numpy()
w = 0.35
ax.bar(xm - w/2, d_vals, width=w, color="#10B981", label="Discount (< 50%)")
ax.bar(xm + w/2, p_vals, width=w, color="#EF4444", label="Premium (>= 50%)")
ax.axhline(0, color="#374151", lw=1.0)
for i, (dv, pv, dw, pw) in enumerate(zip(d_vals, p_vals, d_wr, p_wr)):
    ax.text(i - w/2, dv + (0.1 if dv >= 0 else -0.38), f"{dv:+.2f}%\\n({dw:.0f}%)", ha="center", fontsize=8, fontweight="bold")
    ax.text(i + w/2, pv + (0.1 if pv >= 0 else -0.38), f"{pv:+.2f}%\\n({pw:.0f}%)", ha="center", fontsize=8)
ax.set_xticks(xm)
ax.set_xticklabels(mkts)
ax.set_title("3. Mua tại POI: Discount (<50%) vs Premium (>=50%)\\n(Số trong ngoặc = WinRate +10 nến)")
ax.set_ylabel("Avg Forward Return +10 (%)")
ax.legend(fontsize=8.5)

plt.tight_layout()
chart4_path = OUTPUT_DIR / "11_smc_poi_quant_stats.png"
plt.savefig(chart4_path, dpi=150, bbox_inches="tight")
plt.show()
print("Saved:", chart4_path)
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 5. Cầu nối sang Bước 4 — Phân tích Đa khung thời gian (MTF: 1D + 4H/1H) & Bộ lọc Thanh khoản

Sau 3 bước, bạn đã có trọn bộ 3 trụ cột cốt lõi của SMC:
- **Bước 1:** Giải phẫu nến (`Displacement`, `Pin Bar`, đặc thù Gap ATO vs Crypto 24/7).
- **Bước 2:** Cấu trúc thị trường (`Swing`, `BOS`, `CHoCH`, `BSL/SSL Sweep`).
- **Bước 3:** Vùng Cung/Cầu (`FVG`, `Order Block`, `Premium/Discount 50%`).

👉 **Bước 4 tiếp theo:** Ghép tất cả thành **Hợp lưu Đa khung thời gian (Multi-Timeframe Confluence)** — dùng **Khung lớn (`1D`)** khóa hướng cấu trúc & POI chính, rồi xuống **Khung nhỏ (`4H` / `1H`)** chờ **Quét thanh khoản (`Sweep`) + `CHoCH` xác nhận vào lệnh** (trên `VNINDEX 1D + 4H/1H` và `BTC 1D + 4H/1H`), trước khi bước vào **Bước 5: Backtest chiến lược SMC hoàn chỉnh có SL/TP, phí giao dịch và quản trị vốn!**
"""
))

nb["cells"] = cells

out_nb = Path(__file__).resolve().parent.parent / "notebooks" / "03_smc_poi_fvg_ob_premium_discount.ipynb"
out_nb.parent.mkdir(parents=True, exist_ok=True)
with open(out_nb, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Generated notebook:", out_nb)
