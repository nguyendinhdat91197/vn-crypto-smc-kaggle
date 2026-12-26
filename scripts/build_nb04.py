"""Generate Notebook 04: Top-Down Multi-Timeframe (MTF) SMC — 1D Bias & POI -> 4H/1H Entry Confirmation."""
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
r"""# Bước 4: Hợp lưu Đa khung thời gian (Top-Down MTF SMC) — Khung lớn `1D` Khóa hướng & POI → Khung nhỏ `4H/1H` Xác nhận Vào lệnh

> **Mục tiêu học tập:**
> Ở Bước 3, ta phát hiện: đánh POI trên `BTC 4H` đứng một mình chỉ đạt lợi suất trung bình `+0.12%` vì nhiều lệnh chạy ngược cấu trúc khung lớn `1D`.
>
> Trong Notebook 04 này, ta xây dựng quy trình **Top-Down SMC chuẩn mực (hoàn toàn nhân quả — Zero Look-Ahead Bias)**:
> 1. **Đồng bộ Đa khung Nhân quả:** Mọi nến `4H` / `1H` trong ngày $D$ **CHỈ được phép nhìn** trạng thái cấu trúc và các vùng `OB/FVG` của khung `1D` đã đóng cửa từ ngày $D - 1$ trở về trước.
> 2. **Kiểm chứng từng lớp hợp lưu (Ablation Study) trên 5 năm dữ liệu thật:**
>    - **Cấp 0:** Tín hiệu `LTF` đơn lẻ (không nhìn `1D`).
>    - **Cấp 1:** Lọc thuận **Cấu trúc khung lớn (`HTF Trend 1D`)** vs đi ngược `HTF`.
>    - **Cấp 2:** Setup SMC kinh điển — **Giá chạm `HTF POI (OB/FVG 1D)` + Xác nhận `LTF (CHoCH / BOS / Sweep)`**.
> 3. **Đo sức mạnh thu hẹp Stop-Loss (SL Compression):** So sánh độ rộng SL cần thiết khi vào trực tiếp ở `1D` vs tinh chỉnh điểm vào ở `4H` và `1H` trên cả **VNINDEX** (`1D → 4H / 1H`) và **BTC/USDT** (`1D → 4H / 1H`).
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
pd.set_option("display.width", 140)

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

def load_unix_csv(path: Path, normalize_day: bool = False) -> pd.DataFrame:
    raw = pd.read_csv(path)
    vol_col = "Volume" if "Volume" in raw.columns else None
    cols = ["time", "open", "high", "low", "close"] + ([vol_col] if vol_col else [])
    df = raw[cols].rename(columns={
        "time": "Date", "open": "Open", "high": "High", "low": "Low", "close": "Close",
    }).copy()
    if vol_col is None:
        df["Volume"] = 0.0
    df["Date"] = pd.to_datetime(df["Date"], unit="s", errors="coerce")
    if normalize_day:
        df["Date"] = df["Date"].dt.normalize()
    df = df.dropna(subset=["Date", "Open", "High", "Low", "Close"])
    df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").set_index("Date")
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return df

def load_btc_csv(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    df = raw[["Open time", "Open", "High", "Low", "Close", "Volume"]].rename(columns={"Open time": "Date"}).copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True).dt.tz_localize(None)
    df = df.dropna(subset=["Date", "Open", "High", "Low", "Close"])
    df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").set_index("Date")
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return df

# --- Nạp dữ liệu đa khung ---
# 1. VNINDEX (5 năm giao nhau đầy đủ 1D + 4H + 1H: 2019-12-09 -> 2024-12-09)
vni_1d_all = load_unix_csv(resolve_data_file("vnstockdata/HOSE_DLY_VNINDEX1D.csv", "vnstock/HOSE_DLY_VNINDEX1D.csv"), normalize_day=True)
vni_4h_all = load_unix_csv(resolve_data_file("vnstockdata/HOSEVNINDEXH4.csv", "vnstock/HOSEVNINDEXH4.csv"), normalize_day=False)
vni_1h_all = load_unix_csv(resolve_data_file("vnstockdata/HOSEVNINDEXH1.csv", "vnstock/HOSEVNINDEXH1.csv"), normalize_day=False)

VNI_START, VNI_END = "2019-12-09", "2024-12-09"
vni_1d = vni_1d_all.loc["2019-06-01":VNI_END].copy()  # lấy dư 6 tháng đầu làm warm-up cho cấu trúc 1D
vni_4h = vni_4h_all.loc[VNI_START:VNI_END].copy()
vni_1h = vni_1h_all.loc[VNI_START:VNI_END].copy()

# 2. BTC/USDT (5 năm chuẩn 2020-08-03 -> 2025-08-01, BTC 1D resample sạch từ BTC 4H)
btc_4h_all = load_btc_csv(resolve_data_file("bitcoin-historical-datasets-2018-2024/btc_4h_data_2018_to_2025.csv", "btc/btc_4h_data_2018_to_2025.csv"))
btc_1h_all = load_btc_csv(resolve_data_file("bitcoin-historical-datasets-2018-2024/btc_1h_data_2018_to_2025.csv", "btc/btc_1h_data_2018_to_2025.csv"))

cnt_day = btc_4h_all["Close"].resample("1D").count()
btc_1d_all = btc_4h_all.resample("1D").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
btc_1d_all = btc_1d_all[cnt_day == 6].dropna()

BTC_START, BTC_END = "2020-08-03", "2025-08-01"
btc_1d = btc_1d_all.loc["2020-02-01":BTC_END].copy()  # warm-up 6 tháng
btc_4h = btc_4h_all.loc[BTC_START:BTC_END].copy()
btc_1h = btc_1h_all.loc[BTC_START:BTC_END].copy()

for label, d in [("VNINDEX 1D", vni_1d), ("VNINDEX 4H", vni_4h), ("VNINDEX 1H", vni_1h),
                 ("BTC 1D", btc_1d), ("BTC 4H", btc_4h), ("BTC 1H", btc_1h)]:
    print(f"{label:12s}: {len(d):6d} nến | {d.index.min()} -> {d.index.max()}")
"""
))

cells.append(nbf.v4.new_markdown_cell(
r"""## 1. Engine Phân tích Đa khung Nhân quả (`HTF 1D` → `LTF 4H/1H`)

### Cách chống Look-Ahead Bias khi ghép 2 khung thời gian:
- Khung lớn **`1D`** chạy engine SMC để tạo ra tại cuối mỗi ngày $D$:
  - `htf_trend[D]` (`+1` Tăng / `-1` Giảm), `htf_pd_pos[D]` (Premium/Discount), `htf_atr[D]`.
  - Danh sách **các vùng `Bullish POI` & `Bearish POI` (OB + FVG ≥ 0.35 ATR)** đang còn hiệu lực (được tạo `<= D`, chưa bị giá đóng cửa 1D xuyên thủng, và còn tươi trong vòng `45` ngày giao dịch).
- Khi ánh xạ xuống bất kỳ cây nến khung nhỏ **`4H` hoặc `1H`** diễn ra trong ngày $D$:
  - Ta **CHỈ lấy trạng thái của ngày giao dịch gần nhất `< D` (`prev_trading_day`)**!
  - Tuyệt đối không dùng thông tin `High/Low/Close` của ngày $D$ chưa kết thúc.
- Trên **khung nhỏ (`LTF`)**, ta chạy engine phát hiện **`LTF Swing (k=3)`**, **`LTF BOS`**, **`LTF CHoCH`** và **`LTF BSL/SSL Sweep`**, đồng thời kiểm tra:
  - Liệu trong cửa sổ `touch_lookback` nến LTF gần nhất (ví dụ 8 nến 4H hoặc 15 nến 1H), giá LTF có vừa chạm vào **một vùng `HTF Bullish POI 1D`** (cho kèo Long) hoặc **`HTF Bearish POI 1D`** (cho kèo Short) hay không!
  - Đo **Độ rộng SL kỹ thuật (`sl_dist_pct`)** đặt ngay dưới đáy `LTF Swing Low` gần nhất (với Long) hoặc trên đỉnh `LTF Swing High` (với Short), để so sánh trực tiếp với SL khung `1D`!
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


def run_htf_smc(df_1d: pd.DataFrame, k: int = 5, fvg_atr_mult: float = 0.35, max_poi_age: int = 45):
    \"\"\"Chạy SMC khung lớn 1D, trả về trạng thái từng ngày & danh sách vùng POI 1D (OB + FVG) kèm ngày bắt đầu/kết thúc.\"\"\"
    out = df_1d.copy()
    n = len(out)
    out["atr14"] = compute_atr(out, 14)

    opens = out["Open"].to_numpy()
    highs = out["High"].to_numpy()
    lows = out["Low"].to_numpy()
    closes = out["Close"].to_numpy()
    atrs = out["atr14"].to_numpy()
    dates = out.index

    is_sh = np.zeros(n, dtype=bool)
    is_sl = np.zeros(n, dtype=bool)
    for i in range(k, n - k):
        wh = highs[i - k : i + k + 1]
        wl = lows[i - k : i + k + 1]
        if highs[i] == wh.max() and highs[i] > highs[i + 1 : i + k + 1].max() and highs[i] >= highs[i - k : i].max():
            is_sh[i] = True
        if lows[i] == wl.min() and lows[i] < lows[i + 1 : i + k + 1].min() and lows[i] <= lows[i - k : i].min():
            is_sl[i] = True

    confirm_sh = {i + k: i for i in range(n) if is_sh[i] and i + k < n}
    confirm_sl = {i + k: i for i in range(n) if is_sl[i] and i + k < n}

    trend = 0
    active_sh = None
    active_sl = None
    last_sh_lvl = np.nan
    last_sl_lvl = np.nan

    trend_arr = np.zeros(n, dtype=int)
    pd_pos_arr = np.full(n, np.nan)
    sl_dist_1d = np.full(n, np.nan)  # Khoảng cách từ Close tới Swing Low gần nhất (%) -> đại diện SL khung 1D

    pois = []  # Mỗi POI: {direction, kind, created_idx, created_date, bottom, top, invalid_idx}

    for t in range(n):
        # 1. FVG 1D
        if t >= 2 and not np.isnan(atrs[t]) and atrs[t] > 0:
            if lows[t] > highs[t - 2] and (lows[t] - highs[t - 2]) >= fvg_atr_mult * atrs[t]:
                pois.append({
                    "direction": "BULL", "kind": "FVG_1D", "created_idx": t,
                    "created_date": dates[t], "bottom": float(highs[t - 2]), "top": float(lows[t]),
                    "invalid_idx": None,
                })
            if highs[t] < lows[t - 2] and (lows[t - 2] - highs[t]) >= fvg_atr_mult * atrs[t]:
                pois.append({
                    "direction": "BEAR", "kind": "FVG_1D", "created_idx": t,
                    "created_date": dates[t], "bottom": float(highs[t]), "top": float(lows[t - 2]),
                    "invalid_idx": None,
                })

        # 2. BOS / CHoCH -> OB 1D
        if active_sh is not None and not active_sh["broken"] and closes[t] > active_sh["level"]:
            active_sh["broken"] = True
            trend = 1
            for j in range(t - 1, max(active_sh["pivot_idx"], t - 15) - 1, -1):
                if closes[j] < opens[j]:
                    pois.append({
                        "direction": "BULL", "kind": "OB_1D", "created_idx": t,
                        "created_date": dates[t], "bottom": float(lows[j]), "top": float(highs[j]),
                        "invalid_idx": None,
                    })
                    break

        if active_sl is not None and not active_sl["broken"] and closes[t] < active_sl["level"]:
            active_sl["broken"] = True
            trend = -1
            for j in range(t - 1, max(active_sl["pivot_idx"], t - 15) - 1, -1):
                if closes[j] > opens[j]:
                    pois.append({
                        "direction": "BEAR", "kind": "OB_1D", "created_idx": t,
                        "created_date": dates[t], "bottom": float(lows[j]), "top": float(highs[j]),
                        "invalid_idx": None,
                    })
                    break

        # 3. Kiểm tra vô hiệu hóa các POI cũ khi đóng cửa ngày t
        for p in pois:
            if p["invalid_idx"] is None and p["created_idx"] < t:
                if t - p["created_idx"] > max_poi_age:
                    p["invalid_idx"] = t
                elif p["direction"] == "BULL" and closes[t] < p["bottom"]:
                    p["invalid_idx"] = t
                elif p["direction"] == "BEAR" and closes[t] > p["top"]:
                    p["invalid_idx"] = t

        # 4. Cập nhật Swing xác nhận
        if t in confirm_sh:
            pi = confirm_sh[t]
            active_sh = {"pivot_idx": pi, "level": float(highs[pi]), "broken": False}
            last_sh_lvl = float(highs[pi])
        if t in confirm_sl:
            pi = confirm_sl[t]
            active_sl = {"pivot_idx": pi, "level": float(lows[pi]), "broken": False}
            last_sl_lvl = float(lows[pi])

        trend_arr[t] = trend
        if not np.isnan(last_sh_lvl) and not np.isnan(last_sl_lvl) and last_sh_lvl > last_sl_lvl:
            pd_pos_arr[t] = (closes[t] - last_sl_lvl) / (last_sh_lvl - last_sl_lvl)
        if not np.isnan(last_sl_lvl) and closes[t] > last_sl_lvl:
            sl_dist_1d[t] = (closes[t] - last_sl_lvl) / closes[t] * 100.0

    out["htf_trend"] = trend_arr
    out["htf_pd_pos"] = pd_pos_arr
    out["htf_sl_dist_pct"] = sl_dist_1d
    out["is_swing_high"] = is_sh
    out["is_swing_low"] = is_sl

    for p in pois:
        inv_i = p["invalid_idx"]
        p["invalid_date"] = dates[inv_i] if inv_i is not None else dates[-1] + pd.Timedelta(days=10)
    pois_df = pd.DataFrame(pois)
    return out, pois_df


def run_mtf_analysis(
    df_1d: pd.DataFrame,
    df_ltf: pd.DataFrame,
    k_htf: int = 5,
    k_ltf: int = 3,
    poi_touch_lookback: int = 10,
    fwd_bars: tuple[int, int, int] = (6, 12, 24),
):
    \"\"\"
    Ánh xạ trạng thái 1D nhân quả (chỉ lấy ngày D-1 đã đóng cửa) xuống khung nhỏ LTF,
    phát hiện tín hiệu LTF (BOS, CHoCH, Sweep) và đánh giá 3 cấp độ hợp lưu MTF.
    \"\"\"
    htf_df, htf_pois = run_htf_smc(df_1d, k=k_htf)

    # Tạo bảng tra cứu trạng thái 1D đã hoàn tất: dùng merge_asof theo ngày giao dịch NGHIÊM NGẶT NHỎ HƠN (< ngày của LTF)
    htf_state = htf_df[["htf_trend", "htf_pd_pos", "htf_sl_dist_pct", "atr14"]].copy()
    htf_state["htf_day"] = htf_state.index.normalize()
    htf_state = htf_state.reset_index(drop=True)

    ltf = df_ltf.copy()
    ltf["ltf_day"] = ltf.index.normalize()
    # allow_exact_matches=False -> LTF ngày D CHỈ thấy 1D của ngày giao dịch gần nhất < D (Zero Look-Ahead Bias!)
    merged = pd.merge_asof(
        ltf.reset_index().sort_values("Date"),
        htf_state.sort_values("htf_day"),
        left_on="ltf_day",
        right_on="htf_day",
        direction="backward",
        allow_exact_matches=False,
    ).set_index("Date")

    n = len(merged)
    highs = merged["High"].to_numpy()
    lows = merged["Low"].to_numpy()
    closes = merged["Close"].to_numpy()
    ltf_days = merged["ltf_day"].to_numpy()
    htf_days = merged["htf_day"].to_numpy()
    htf_trends = merged["htf_trend"].fillna(0).astype(int).to_numpy()
    htf_pds = merged["htf_pd_pos"].to_numpy()
    dates = merged.index

    # Kiểm tra mỗi nến LTF có chạm vào HTF Bullish POI hoặc HTF Bearish POI (đã xác nhận <= htf_day và chưa bị invalid <= htf_day)
    in_bull_poi = np.zeros(n, dtype=bool)
    in_bear_poi = np.zeros(n, dtype=bool)

    if len(htf_pois) > 0:
        b_pois = htf_pois[htf_pois["direction"] == "BULL"]
        s_pois = htf_pois[htf_pois["direction"] == "BEAR"]

        # Vector hóa theo từng POI để chạy siêu nhanh cả với 44,000 nến 1H!
        for _, p in b_pois.iterrows():
            c_d = np.datetime64(p["created_date"])
            inv_d = np.datetime64(p["invalid_date"])
            mask = (htf_days >= c_d) & (htf_days < inv_d) & (lows <= p["top"]) & (highs >= p["bottom"])
            in_bull_poi |= mask
        for _, p in s_pois.iterrows():
            c_d = np.datetime64(p["created_date"])
            inv_d = np.datetime64(p["invalid_date"])
            mask = (htf_days >= c_d) & (htf_days < inv_d) & (highs >= p["bottom"]) & (lows <= p["top"])
            in_bear_poi |= mask

    merged["in_htf_bull_poi"] = in_bull_poi
    merged["in_htf_bear_poi"] = in_bear_poi
    # "Vừa chạm HTF POI trong vòng poi_touch_lookback nến LTF gần nhất"
    merged["recent_htf_bull_poi"] = pd.Series(in_bull_poi, index=dates).rolling(poi_touch_lookback, min_periods=1).max().astype(bool)
    merged["recent_htf_bear_poi"] = pd.Series(in_bear_poi, index=dates).rolling(poi_touch_lookback, min_periods=1).max().astype(bool)

    for h in fwd_bars:
        merged[f"fwd_ret_{h}"] = (merged["Close"].shift(-h) / merged["Close"] - 1.0) * 100.0

    # Chạy SMC trên LTF (k_ltf = 3)
    is_sh = np.zeros(n, dtype=bool)
    is_sl = np.zeros(n, dtype=bool)
    for i in range(k_ltf, n - k_ltf):
        wh = highs[i - k_ltf : i + k_ltf + 1]
        wl = lows[i - k_ltf : i + k_ltf + 1]
        if highs[i] == wh.max() and highs[i] > highs[i + 1 : i + k_ltf + 1].max() and highs[i] >= highs[i - k_ltf : i].max():
            is_sh[i] = True
        if lows[i] == wl.min() and lows[i] < lows[i + 1 : i + k_ltf + 1].min() and lows[i] <= lows[i - k_ltf : i].min():
            is_sl[i] = True

    confirm_sh = {i + k_ltf: i for i in range(n) if is_sh[i] and i + k_ltf < n}
    confirm_sl = {i + k_ltf: i for i in range(n) if is_sl[i] and i + k_ltf < n}

    ltf_trend = 0
    active_sh = None
    active_sl = None
    last_ltf_sl = np.nan
    last_ltf_sh = np.nan

    rec_bull_poi = merged["recent_htf_bull_poi"].to_numpy()
    rec_bear_poi = merged["recent_htf_bear_poi"].to_numpy()
    h1, h2, h3 = fwd_bars
    f1 = merged[f"fwd_ret_{h1}"].to_numpy()
    f2 = merged[f"fwd_ret_{h2}"].to_numpy()
    f3 = merged[f"fwd_ret_{h3}"].to_numpy()

    signals = []
    for t in range(n):
        evs = []
        if active_sh is not None and not active_sh["broken"]:
            lvl = active_sh["level"]
            if closes[t] > lvl:
                evs.append(("BULL_CHOCH" if ltf_trend == -1 else "BULL_BOS", "LONG", active_sh["pivot_idx"], lvl))
                active_sh["broken"] = True
                ltf_trend = 1
            elif highs[t] > lvl and closes[t] <= lvl and not active_sh["swept"]:
                evs.append(("BSL_SWEEP", "SHORT", active_sh["pivot_idx"], lvl))
                active_sh["swept"] = True

        if active_sl is not None and not active_sl["broken"]:
            lvl = active_sl["level"]
            if closes[t] < lvl:
                evs.append(("BEAR_CHOCH" if ltf_trend == 1 else "BEAR_BOS", "SHORT", active_sl["pivot_idx"], lvl))
                active_sl["broken"] = True
                ltf_trend = -1
            elif lows[t] < lvl and closes[t] >= lvl and not active_sl["swept"]:
                evs.append(("SSL_SWEEP", "LONG", active_sl["pivot_idx"], lvl))
                active_sl["swept"] = True

        for etype, side, p_idx, lvl in evs:
            ht = htf_trends[t]
            aligned = (side == "LONG" and ht == 1) or (side == "SHORT" and ht == -1)
            counter = (side == "LONG" and ht == -1) or (side == "SHORT" and ht == 1)
            in_poi = bool(rec_bull_poi[t]) if side == "LONG" else bool(rec_bear_poi[t])

            # Tính khoảng cách SL kỹ thuật trên khung nhỏ (đến Swing Low/High gần nhất, tối thiểu 0.15%)
            if side == "LONG":
                ref_low = min(last_ltf_sl, lows[max(0, t - k_ltf) : t + 1].min()) if not np.isnan(last_ltf_sl) else lows[max(0, t - k_ltf) : t + 1].min()
                ltf_sl_pct = max((closes[t] - ref_low) / closes[t] * 100.0, 0.15)
            else:
                ref_high = max(last_ltf_sh, highs[max(0, t - k_ltf) : t + 1].max()) if not np.isnan(last_ltf_sh) else highs[max(0, t - k_ltf) : t + 1].max()
                ltf_sl_pct = max((ref_high - closes[t]) / closes[t] * 100.0, 0.15)

            # Lợi suất theo hướng lệnh (LONG = +ret, SHORT = -ret)
            sign = 1.0 if side == "LONG" else -1.0
            signals.append({
                "idx": t, "date": dates[t], "event": etype, "side": side,
                "pivot_idx": p_idx, "level": lvl, "close": closes[t],
                "htf_trend": ht, "htf_aligned": aligned, "counter_htf": counter,
                "in_htf_poi": in_poi, "htf_pd_pos": htf_pds[t],
                "ltf_sl_pct": ltf_sl_pct,
                "dir_ret_1": sign * f1[t],
                "dir_ret_2": sign * f2[t],
                "dir_ret_3": sign * f3[t],
            })

        if t in confirm_sh:
            pi = confirm_sh[t]
            active_sh = {"pivot_idx": pi, "level": float(highs[pi]), "broken": False, "swept": False}
            last_ltf_sh = float(highs[pi])
        if t in confirm_sl:
            pi = confirm_sl[t]
            active_sl = {"pivot_idx": pi, "level": float(lows[pi]), "broken": False, "swept": False}
            last_ltf_sl = float(lows[pi])

    sig_df = pd.DataFrame(signals)
    return htf_df, htf_pois, merged, sig_df

# Chạy 4 cặp đa khung chuẩn thực chiến!
pairs = {
    "VNINDEX (1D -> 4H)": (vni_1d, vni_4h, 8, (5, 10, 20)),     # 10 nến 4H VN = ~5 ngày giao dịch
    "VNINDEX (1D -> 1H)": (vni_1d, vni_1h, 15, (10, 25, 50)),   # 25 nến 1H VN = ~5 ngày giao dịch
    "BTC (1D -> 4H)":     (btc_1d, btc_4h, 8, (6, 18, 36)),     # 18 nến 4H BTC = 3 ngày, 36 nến = 6 ngày
    "BTC (1D -> 1H)":     (btc_1d, btc_1h, 18, (12, 36, 72)),   # 36 nến 1H BTC = 1.5 ngày, 72 nến = 3 ngày
}

mtf_results = {}
for name, (d1, dltf, lb, fwd) in pairs.items():
    mtf_results[name] = run_mtf_analysis(d1, dltf, k_htf=5, k_ltf=3, poi_touch_lookback=lb, fwd_bars=fwd)
    _, _, _, sdf = mtf_results[name]
    print(f"{name:20s}: {len(sdf):5d} tín hiệu LTF | HTF Aligned={sdf['htf_aligned'].sum():4d} | In HTF POI={sdf['in_htf_poi'].sum():4d}")
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 2. Thí nghiệm Kiểm chứng Đa khung (Ablation Study) — 5 Năm Dữ liệu Thật

Ta đo trực tiếp hiệu quả trên **chiều Long** (áp dụng được cho cả Chứng khoán VN lẫn Crypto Spot) và **cả 2 chiều Long + Short** (cho Crypto / Phái sinh VN30F):
- **Cấp 0 (`LTF Only`):** Tất cả tín hiệu cấu trúc khung nhỏ (`CHoCH` / `BOS` / `Sweep`) không lọc `1D`.
- **Cấp 1 (`Counter-HTF` — Đánh ngược 1D):** Tín hiệu khung nhỏ đi **ngược** xu hướng `1D`.
- **Cấp 2 (`HTF Aligned` — Đánh thuận 1D):** Tín hiệu khung nhỏ đi **cùng hướng** xu hướng `1D`.
- **Cấp 3 (`HTF Aligned + In HTF POI`):** Tín hiệu khung nhỏ thuận `1D` **VÀ xảy ra ngay khi giá vừa chạm vùng `OB/FVG 1D`**!
- **So sánh độ rộng SL trung vị (`SL Compression`):** SL trên `1D` vs SL tinh chỉnh trên `4H` và `1H`.
"""
))

cells.append(nbf.v4.new_code_cell(
"""ablation_rows = []
sl_rows = []

for name, (htf_df, _, ltf_df, sdf) in mtf_results.items():
    # Với VNINDEX tập trung kiểm chứng chiều LONG (phù hợp chứng khoán cơ sở); với BTC kiểm chứng cả LONG lẫn ALL (Long+Short)
    subsets_to_eval = [("LONG", sdf[sdf["side"] == "LONG"])]
    if name.startswith("BTC"):
        subsets_to_eval.append(("LONG+SHORT", sdf))

    for mode, base in subsets_to_eval:
        base_clean = base.dropna(subset=["dir_ret_2", "dir_ret_3"])
        tiers = [
            ("0. LTF Only (No 1D filter)", base_clean),
            ("1. Counter-HTF (Ngược 1D)", base_clean[base_clean["counter_htf"]]),
            ("2. HTF Aligned (Thuận 1D)", base_clean[base_clean["htf_aligned"]]),
            ("3. HTF Aligned + In HTF POI", base_clean[base_clean["htf_aligned"] & base_clean["in_htf_poi"]]),
        ]
        for tname, sub in tiers:
            if len(sub) == 0:
                continue
            ablation_rows.append({
                "Pair": name,
                "Mode": mode,
                "Tier": tname,
                "Count": len(sub),
                "Avg Mid (%)": round(sub["dir_ret_2"].mean(), 2),
                "Avg Far (%)": round(sub["dir_ret_3"].mean(), 2),
                "WinRate Mid (%)": round((sub["dir_ret_2"] > 0).mean() * 100, 1),
                "WinRate Far (%)": round((sub["dir_ret_3"] > 0).mean() * 100, 1),
                "Med LTF SL (%)": round(sub["ltf_sl_pct"].median(), 2),
            })

    # Tính SL Compression: Median SL 1D vs Median SL LTF
    med_1d_sl = htf_df["htf_sl_dist_pct"].dropna().median()
    med_ltf_sl = sdf[sdf["htf_aligned"] & sdf["in_htf_poi"]]["ltf_sl_pct"].median()
    sl_rows.append({
        "Pair": name,
        "Median 1D SL (%)": round(float(med_1d_sl), 2),
        "Median LTF SL (%)": round(float(med_ltf_sl), 2),
        "SL Compression (x)": round(float(med_1d_sl / max(med_ltf_sl, 0.05)), 2),
    })

ablation_df = pd.DataFrame(ablation_rows)
sl_df = pd.DataFrame(sl_rows)

print("=== BẢNG KIỂM CHỨNG ĐA KHUNG (MTF ABLATION STUDY — 5 NĂM) ===")
print(ablation_df.to_string(index=False))
print("\\n=== HIỆU ỨNG THU HẸP STOP-LOSS (SL COMPRESSION: 1D vs LTF ENTRY) ===")
print(sl_df.to_string(index=False))

ablation_df.to_csv(OUTPUT_DIR / "step4_mtf_ablation.csv", index=False)
sl_df.to_csv(OUTPUT_DIR / "step4_sl_compression.csv", index=False)
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 3. Trực quan hóa Top-Down SMC (`1D POI` phóng chiếu xuống `4H / 1H`)

Dưới đây là 3 biểu đồ trực quan "nhìn xuyên 2 khung thời gian" giúp bạn luyện mắt đọc kèo đa khung đúng như các trader SMC chuyên nghiệp:
1. **`VNINDEX (1D → 1H)`:** Tầng trên là cấu trúc & POI khung `1D`, tầng dưới là khung `1H` có phóng chiếu trực tiếp vùng `Bullish/Bearish POI 1D` và đánh dấu các điểm xác nhận `LTF CHoCH / BOS / Sweep` ngay trong vùng POI 1D.
2. **`BTC/USDT (1D → 4H)`:** Cùng cấu trúc 2 tầng Top-Down trên Bitcoin.
3. **`BTC/USDT (1D POI → 1H Entry Zoom)`:** Phóng to 1 nhịp giá thật trên `BTC 1H` chạm vùng `Bullish POI 1D` rồi xuất hiện `1H CHoCH` — so sánh trực tiếp **khoảng cách SL khung 1H** với **SL khung 1D**!
"""
))

cells.append(nbf.v4.new_code_cell(
"""def plot_topdown_mtf(
    htf_df: pd.DataFrame,
    htf_pois: pd.DataFrame,
    ltf_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    title: str,
    save_path: Path,
    n_ltf_bars: int = 160,
):
    sub_ltf = ltf_df.iloc[-n_ltf_bars:].copy()
    t_start = sub_ltf.index[0]
    t_end = sub_ltf.index[-1]

    # Khung 1D bao trùm thêm 35 ngày trước cửa sổ LTF để thấy rõ nguồn gốc các POI 1D
    sub_htf = htf_df.loc[t_start - pd.Timedelta(days=40) : t_end].copy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10.2), gridspec_kw={"height_ratios": [1.0, 1.35], "hspace": 0.24})

    # --- PANEL TRÊN: KHUNG LỚN 1D (HTF) ---
    xs1 = np.arange(len(sub_htf))
    o1, h1, l1, c1 = sub_htf["Open"].to_numpy(), sub_htf["High"].to_numpy(), sub_htf["Low"].to_numpy(), sub_htf["Close"].to_numpy()
    up1 = c1 >= o1
    col1 = np.where(up1, "#10B981", "#EF4444")

    # Đánh dấu vùng thời gian đang phóng to ở khung nhỏ bên dưới
    zoom_start_x = int(np.searchsorted(sub_htf.index, t_start.normalize()))
    ax1.axvspan(zoom_start_x - 0.5, len(sub_htf) - 0.5, color="#FEF08A", alpha=0.28, zorder=0, label="Vùng thời gian phóng to ở khung nhỏ bên dưới")

    # Vẽ POI 1D có hiệu lực trong cửa sổ
    htf_dates = sub_htf.index
    vis_pois = htf_pois[(htf_pois["invalid_date"] >= htf_dates[0]) & (htf_pois["created_date"] <= htf_dates[-1])].copy()
    # Chỉ giữ POI OB_1D hoặc FVG lớn để biểu đồ sạch
    for _, p in vis_pois.iterrows():
        x0 = int(np.searchsorted(htf_dates, p["created_date"]))
        x1 = min(len(sub_htf) - 1, int(np.searchsorted(htf_dates, p["invalid_date"])))
        if x1 <= x0:
            x1 = min(len(sub_htf) - 1, x0 + 3)
        fc = "#059669" if p["direction"] == "BULL" else "#DC2626"
        alpha = 0.24 if p["kind"] == "OB_1D" else 0.14
        rect = mpatches.Rectangle((x0, p["bottom"]), x1 - x0, p["top"] - p["bottom"],
                                  facecolor=fc, edgecolor=fc if p["kind"] == "OB_1D" else "none", alpha=alpha, lw=1.0, zorder=1)
        ax1.add_patch(rect)

    ax1.vlines(xs1, l1, h1, color=col1, lw=1.1, zorder=2)
    bh1 = np.maximum(np.abs(c1 - o1), (h1.max() - l1.min()) * 0.002)
    ax1.bar(xs1, bh1, bottom=np.minimum(o1, c1), width=0.62, color=col1, zorder=3)
    ts1 = max(1, len(sub_htf) // 10)
    ax1.set_xticks(np.arange(0, len(sub_htf), ts1))
    ax1.set_xticklabels([sub_htf.index[i].strftime("%Y-%m-%d") for i in range(0, len(sub_htf), ts1)], fontsize=8.5)
    ax1.set_title(f"{title} — Tầng 1: Khung lớn 1D (HTF Bias & Vùng OB/FVG 1D)", fontsize=12.5, fontweight="bold")
    ax1.set_ylabel("Giá (1D)")
    ax1.grid(True, ls=":", color="#D1D5DB")
    ax1.legend(loc="upper left", fontsize=8.5)

    # --- PANEL DƯỚI: KHUNG NHỎ LTF (4H / 1H) CÓ PHÓNG CHIẾU VÙNG POI 1D ---
    xs2 = np.arange(len(sub_ltf))
    o2, h2, l2, c2 = sub_ltf["Open"].to_numpy(), sub_ltf["High"].to_numpy(), sub_ltf["Low"].to_numpy(), sub_ltf["Close"].to_numpy()
    up2 = c2 >= o2
    col2 = np.where(up2, "#10B981", "#EF4444")

    # Tô nền xu hướng 1D nhân quả chiếu xuống LTF
    ht_arr = sub_ltf["htf_trend"].fillna(0).to_numpy()
    s0 = 0
    for i in range(1, len(sub_ltf) + 1):
        if i == len(sub_ltf) or ht_arr[i] != ht_arr[s0]:
            if ht_arr[s0] == 1:
                ax2.axvspan(s0 - 0.5, i - 0.5, color="#10B981", alpha=0.05, zorder=0)
            elif ht_arr[s0] == -1:
                ax2.axvspan(s0 - 0.5, i - 0.5, color="#EF4444", alpha=0.05, zorder=0)
            s0 = i

    # Phóng chiếu các vùng POI 1D đang hoạt động thẳng lên biểu đồ LTF!
    ltf_htf_days = sub_ltf["htf_day"].to_numpy()
    ltf_pmin, ltf_pmax = l2.min(), h2.max()
    for _, p in vis_pois.iterrows():
        # Chỉ vẽ POI nằm gần vùng giá đang xem trên LTF
        if p["top"] < ltf_pmin * 0.96 or p["bottom"] > ltf_pmax * 1.04:
            continue
        c_d = np.datetime64(p["created_date"])
        inv_d = np.datetime64(p["invalid_date"])
        active_idx = np.where((ltf_htf_days >= c_d) & (ltf_htf_days < inv_d))[0]
        if len(active_idx) == 0:
            continue
        x0, x1 = int(active_idx[0]), int(active_idx[-1])
        fc = "#059669" if p["direction"] == "BULL" else "#DC2626"
        rect = mpatches.Rectangle((x0, p["bottom"]), max(1, x1 - x0), p["top"] - p["bottom"],
                                  facecolor=fc, edgecolor=fc, alpha=0.16, lw=1.0, ls="--", zorder=1)
        ax2.add_patch(rect)
        ax2.text(x0 + 0.5, p["top"], p["kind"], color=fc, fontsize=7.5, fontweight="bold", va="bottom", alpha=0.9, zorder=5)

    ax2.vlines(xs2, l2, h2, color=col2, lw=1.0, zorder=2)
    bh2 = np.maximum(np.abs(c2 - o2), (ltf_pmax - ltf_pmin) * 0.0018)
    ax2.bar(xs2, bh2, bottom=np.minimum(o2, c2), width=0.62, color=col2, zorder=3)

    # Đánh dấu các điểm vào lệnh MTF Confirmed (Thuận HTF + Trong vùng HTF POI)
    start_global_idx = len(ltf_df) - n_ltf_bars
    sig_win = sig_df[(sig_df["idx"] >= start_global_idx) & (sig_df["htf_aligned"]) & (sig_df["in_htf_poi"])].copy()
    pad2 = (ltf_pmax - ltf_pmin) * 0.025
    for _, r in sig_win.iterrows():
        lx = int(r["idx"] - start_global_idx)
        if r["side"] == "LONG":
            ax2.scatter([lx], [l2[lx] - pad2], marker="^", s=95, color="#047857", edgecolors="white", lw=1.0, zorder=7)
            lbl = r["event"].replace("BULL_", "").replace("_SWEEP", "")
            ax2.text(lx, l2[lx] - pad2 * 2.1, f"L:{lbl}", color="#047857", fontsize=7.5, fontweight="bold", ha="center", va="top", zorder=7)
        else:
            ax2.scatter([lx], [h2[lx] + pad2], marker="v", s=95, color="#B91C1C", edgecolors="white", lw=1.0, zorder=7)
            lbl = r["event"].replace("BEAR_", "").replace("_SWEEP", "")
            ax2.text(lx, h2[lx] + pad2 * 2.1, f"S:{lbl}", color="#B91C1C", fontsize=7.5, fontweight="bold", ha="center", va="bottom", zorder=7)

    ts2 = max(1, len(sub_ltf) // 10)
    ax2.set_xticks(np.arange(0, len(sub_ltf), ts2))
    ax2.set_xticklabels([sub_ltf.index[i].strftime("%m-%d %Hh") for i in range(0, len(sub_ltf), ts2)], rotation=18, ha="right", fontsize=8.5)
    ax2.set_ylim(ltf_pmin - pad2 * 4.5, ltf_pmax + pad2 * 4.5)
    ax2.set_title("Tầng 2: Khung nhỏ (LTF) — Phóng chiếu vùng POI 1D & Điểm Xác nhận MTF (▲ Long / ▼ Short)", fontsize=12.5, fontweight="bold")
    ax2.set_ylabel("Giá (LTF)")
    ax2.grid(True, ls=":", color="#D1D5DB")

    handles = [
        mpatches.Patch(facecolor="#059669", edgecolor="#059669", alpha=0.25, label="HTF Bullish OB/FVG 1D chiếu xuống"),
        mpatches.Patch(facecolor="#DC2626", edgecolor="#DC2626", alpha=0.25, label="HTF Bearish OB/FVG 1D chiếu xuống"),
        Line2D([0], [0], color="#047857", marker="^", lw=0, markersize=9, label="MTF Long Entry (Thuận 1D + Chạm POI 1D)"),
        Line2D([0], [0], color="#B91C1C", marker="v", lw=0, markersize=9, label="MTF Short Entry (Thuận 1D + Chạm POI 1D)"),
    ]
    ax2.legend(handles=handles, loc="upper left", ncol=2, fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved: {save_path} | MTF Confirmed entries in window: {len(sig_win)}")

# Biểu đồ 1: VNINDEX 1D -> 1H
plot_topdown_mtf(
    *mtf_results["VNINDEX (1D -> 1H)"],
    title="VNINDEX Top-Down SMC (1D -> 1H)",
    save_path=OUTPUT_DIR / "12_mtf_vnindex_1d_to_1h.png",
    n_ltf_bars=180,
)

# Biểu đồ 2: BTC 1D -> 4H
plot_topdown_mtf(
    *mtf_results["BTC (1D -> 4H)"],
    title="BTC/USDT Top-Down SMC (1D -> 4H)",
    save_path=OUTPUT_DIR / "13_mtf_btc_1d_to_4h.png",
    n_ltf_bars=170,
)
"""
))

cells.append(nbf.v4.new_code_cell(
"""# Biểu đồ 3: Phóng to 1 kèo điển hình BTC (1D POI -> 1H CHoCH/BOS) minh họa thu hẹp Stop-Loss!
htf_b, pois_b, ltf_b1h, sig_b1h = mtf_results["BTC (1D -> 1H)"]
# Chọn 1 lệnh Long MTF Confirmed đẹp có lợi suất tốt gần nhất (trong năm 2025) để minh họa cơ chế vào lệnh + SL
cand = sig_b1h[
    (sig_b1h["date"] >= "2025-04-01") &
    (sig_b1h["side"] == "LONG") &
    (sig_b1h["htf_aligned"]) &
    (sig_b1h["in_htf_poi"]) &
    (sig_b1h["event"].isin(["BULL_CHOCH", "BULL_BOS"])) &
    (sig_b1h["dir_ret_3"] > 2.5)
].tail(5)

chosen = cand.iloc[-1] if len(cand) > 0 else sig_b1h[(sig_b1h["side"] == "LONG") & (sig_b1h["htf_aligned"]) & (sig_b1h["in_htf_poi"])].iloc[-1]
c_idx = int(chosen["idx"])
w_start = max(0, c_idx - 35)
w_end = min(len(ltf_b1h), c_idx + 65)
sub = ltf_b1h.iloc[w_start:w_end].copy()
rel_entry = c_idx - w_start

fig, ax = plt.subplots(figsize=(15, 7.2))
xs = np.arange(len(sub))
o, h, l, c = sub["Open"].to_numpy(), sub["High"].to_numpy(), sub["Low"].to_numpy(), sub["Close"].to_numpy()
up = c >= o
col = np.where(up, "#10B981", "#EF4444")

# Vẽ các HTF Bullish POI 1D đang hoạt động tại ngày entry
entry_htf_day = np.datetime64(sub["htf_day"].iloc[rel_entry])
active_bpois = pois_b[(pois_b["direction"] == "BULL") & (pois_b["created_date"] <= entry_htf_day) & (pois_b["invalid_date"] > entry_htf_day)]
for _, p in active_bpois.iterrows():
    if p["top"] >= l.min() * 0.97 and p["bottom"] <= h.max() * 1.03:
        ax.axhspan(p["bottom"], p["top"], color="#10B981", alpha=0.14, zorder=1)
        ax.text(1, p["top"], f"HTF {p['kind']} ({p['created_date'].strftime('%Y-%m-%d')})",
                color="#047857", fontsize=8.5, fontweight="bold", va="bottom", zorder=5)

ax.vlines(xs, l, h, color=col, lw=1.1, zorder=2)
bh = np.maximum(np.abs(c - o), (h.max() - l.min()) * 0.002)
ax.bar(xs, bh, bottom=np.minimum(o, c), width=0.62, color=col, zorder=3)

# Vẽ Entry, SL 1H và TP 3R
entry_p = float(chosen["close"])
sl_1h_p = entry_p * (1.0 - float(chosen["ltf_sl_pct"]) / 100.0)
risk = entry_p - sl_1h_p
tp_3r_p = entry_p + 3.0 * risk

ax.scatter([rel_entry], [entry_p], marker="^", s=140, color="#1D4ED8", edgecolors="white", lw=1.3, zorder=8)
ax.hlines(entry_p, rel_entry, len(sub) - 1, colors="#1D4ED8", linestyles="-", lw=1.5, label=f"Entry 1H ({chosen['event']}): {entry_p:,.0f}")
ax.hlines(sl_1h_p, rel_entry, len(sub) - 1, colors="#DC2626", linestyles="--", lw=1.5, label=f"SL 1H (dưới đáy LTF): {sl_1h_p:,.0f} (-{chosen['ltf_sl_pct']:.2f}%)")
ax.hlines(tp_3r_p, rel_entry, len(sub) - 1, colors="#059669", linestyles="--", lw=1.5, label=f"Mục tiêu 3R: {tp_3r_p:,.0f} (+{3*chosen['ltf_sl_pct']:.2f}%)")

# Tô vùng Risk (đỏ nhạt) và Reward 3R (xanh nhạt)
ax.fill_between([rel_entry, len(sub) - 1], sl_1h_p, entry_p, color="#EF4444", alpha=0.10, zorder=1)
ax.fill_between([rel_entry, len(sub) - 1], entry_p, tp_3r_p, color="#10B981", alpha=0.09, zorder=1)

ts = max(1, len(sub) // 10)
ax.set_xticks(np.arange(0, len(sub), ts))
ax.set_xticklabels([sub.index[i].strftime("%m-%d %Hh") for i in range(0, len(sub), ts)], rotation=18, ha="right", fontsize=8.5)
ax.set_title(
    f"Phóng to Kèo Mẫu Top-Down SMC: BTC 1D POI → 1H {chosen['event']} ({chosen['date'].strftime('%Y-%m-%d %H:%M')})\\n"
    f"Vào khung 1H thu hẹp SL còn {chosen['ltf_sl_pct']:.2f}% (so với SL 1D trung vị ~{sl_df.loc[sl_df['Pair']=='BTC (1D -> 1H)', 'Median 1D SL (%)'].values[0]:.1f}%)",
    fontsize=12.5, fontweight="bold", pad=12,
)
ax.set_ylabel("Giá BTC/USDT")
ax.grid(True, ls=":", color="#D1D5DB")
ax.legend(loc="upper left", fontsize=9, framealpha=0.94)

plt.tight_layout()
chart3_path = OUTPUT_DIR / "14_mtf_btc_1d_to_1h_zoom.png"
plt.savefig(chart3_path, dpi=150, bbox_inches="tight")
plt.show()
print("Saved:", chart3_path)
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 4. Dashboard Định lượng Bước 4: Đánh thuận `1D` vs Ngược `1D`, Ablation 3 cấp & Hiệu ứng Thu hẹp SL"""
))

cells.append(nbf.v4.new_code_cell(
"""plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(18, 5.8))
fig.suptitle("Bước 4: Kiểm chứng Định lượng Hợp lưu Đa khung SMC (Top-Down 1D → 4H / 1H) — 5 Năm Dữ liệu",
             fontsize=14, fontweight="bold", y=1.02)

pair_order = ["VNINDEX (1D -> 4H)", "VNINDEX (1D -> 1H)", "BTC (1D -> 4H)", "BTC (1D -> 1H)"]
short_lbls = ["VNI 1D→4H", "VNI 1D→1H", "BTC 1D→4H", "BTC 1D→1H"]
x = np.arange(len(pair_order))

# Lọc chế độ LONG cho đồng nhất giữa VN Stock và BTC
long_ab = ablation_df[ablation_df["Mode"] == "LONG"]
piv_far = long_ab.pivot(index="Pair", columns="Tier", values="Avg Far (%)").reindex(pair_order)
piv_wr = long_ab.pivot(index="Pair", columns="Tier", values="WinRate Far (%)").reindex(pair_order)

# Panel 1: Thuận khung 1D vs Ngược khung 1D (Avg Far Return %)
ax = axes[0]
w = 0.36
v_aligned = piv_far["2. HTF Aligned (Thuận 1D)"].fillna(0).to_numpy()
v_counter = piv_far["1. Counter-HTF (Ngược 1D)"].fillna(0).to_numpy()
ax.bar(x - w/2, v_aligned, width=w, color="#10B981", label="Thuận cấu trúc 1D (HTF Aligned)")
ax.bar(x + w/2, v_counter, width=w, color="#EF4444", label="Ngược cấu trúc 1D (Counter-HTF)")
ax.axhline(0, color="#374151", lw=1.0)
for i, (a, b) in enumerate(zip(v_aligned, v_counter)):
    ax.text(i - w/2, a + (0.04 if a >= 0 else -0.11), f"{a:+.2f}%", ha="center", fontsize=8.3, fontweight="bold")
    ax.text(i + w/2, b + (0.04 if b >= 0 else -0.11), f"{b:+.2f}%", ha="center", fontsize=8.3)
ax.set_xticks(x)
ax.set_xticklabels(short_lbls, rotation=10)
ax.set_title("1. Chiều LONG: Thuận 1D vs Ngược 1D\\n(Lợi suất TB sau 20–72 nến LTF)")
ax.set_ylabel("Avg Forward Return (%)")
ax.legend(fontsize=8.5)

# Panel 2: Ablation 3 cấp độ lọc (WinRate %)
ax = axes[1]
w = 0.25
w0 = piv_wr["0. LTF Only (No 1D filter)"].fillna(0).to_numpy()
w2 = piv_wr["2. HTF Aligned (Thuận 1D)"].fillna(0).to_numpy()
w3 = piv_wr["3. HTF Aligned + In HTF POI"].fillna(0).to_numpy()
ax.bar(x - w, w0, width=w, color="#9CA3AF", label="Cấp 0: LTF đơn lẻ")
ax.bar(x, w2, width=w, color="#2563EB", label="Cấp 1: + Thuận HTF 1D")
ax.bar(x + w, w3, width=w, color="#059669", label="Cấp 2: + Chạm HTF POI 1D")
ax.axhline(50, color="#DC2626", ls="--", lw=1.0, alpha=0.7)
for i, (a, b, c) in enumerate(zip(w0, w2, w3)):
    ax.text(i - w, a + 0.8, f"{a:.0f}%", ha="center", fontsize=7.8)
    ax.text(i, b + 0.8, f"{b:.0f}%", ha="center", fontsize=7.8)
    ax.text(i + w, c + 0.8, f"{c:.0f}%", ha="center", fontsize=7.8, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(short_lbls, rotation=10)
ax.set_ylim(35, 75)
ax.set_title("2. Ablation WinRate (%): Nâng cấp từng lớp Hợp lưu MTF")
ax.set_ylabel("WinRate (%)")
ax.legend(fontsize=8.2)

# Panel 3: Thu hẹp Stop-Loss (SL Compression: 1D SL vs LTF SL)
ax = axes[2]
sl_ord = sl_df.set_index("Pair").reindex(pair_order)
s1d = sl_ord["Median 1D SL (%)"].to_numpy()
sltf = sl_ord["Median LTF SL (%)"].to_numpy()
comp_x = sl_ord["SL Compression (x)"].to_numpy()
w = 0.36
ax.bar(x - w/2, s1d, width=w, color="#F59E0B", label="SL khung lớn 1D (%)")
ax.bar(x + w/2, sltf, width=w, color="#7C3AED", label="SL tinh chỉnh LTF (%)")
for i, (a, b, cx) in enumerate(zip(s1d, sltf, comp_x)):
    ax.text(i - w/2, a + 0.15, f"{a:.1f}%", ha="center", fontsize=8.3)
    ax.text(i + w/2, b + 0.15, f"{b:.1f}%\\n({cx:.1f}x)", ha="center", fontsize=8.2, fontweight="bold", color="#5B21B6")
ax.set_xticks(x)
ax.set_xticklabels(short_lbls, rotation=10)
ax.set_ylim(0, max(s1d) * 1.28)
ax.set_title("3. Thu hẹp Stop-Loss khi tinh chỉnh xuống LTF\\n(Số trong ngoặc = hệ số thu hẹp SL / nhân R:R)")
ax.set_ylabel("Độ rộng SL trung vị (%)")
ax.legend(fontsize=8.5)

plt.tight_layout()
chart4_path = OUTPUT_DIR / "15_mtf_ablation_dashboard.png"
plt.savefig(chart4_path, dpi=150, bbox_inches="tight")
plt.show()
print("Saved:", chart4_path)
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 5. Cầu nối sang Bước 5 — Backtest Chiến lược SMC Hoàn chỉnh (SL/TP, Phí giao dịch, Quản trị vốn & Out-of-Sample)

Chúng ta đã có trọn vẹn 4 mảnh ghép khoa học của hệ thống SMC:
1. **Bước 1:** Vệ sinh dữ liệu + Giải phẫu nến (`Displacement`, `Pin Bar`, đặc thù `±7% HOSE` & `Gap ATO` vs Crypto 24/7).
2. **Bước 2:** Cấu trúc thị trường nhân quả (`Swing`, `BOS`, `CHoCH`, `BSL/SSL Sweep`).
3. **Bước 3:** Vùng cung cầu (`FVG`, `Order Block`, `Premium/Discount`).
4. **Bước 4:** Hợp lưu Đa khung (`1D Bias & POI` → `4H/1H Confirmation`) giúp lọc nhiễu và thu hẹp Stop-Loss mạnh mẽ.

👉 **Bước 5 (Bước cuối cùng — Tổng kết Thực chiến):** Ta sẽ viết **Backtest Engine chuẩn Quant (không look-ahead bias)** kiểm nghiệm chiến lược giao dịch SMC trọn vẹn trên cả **Chứng khoán VN** (`FPT`, `HPG`, `VN30`, tính **phí + thuế 0.25%/vòng & quy tắc T+2.5**) và **Crypto** (`BTC/USDT 4H/1D`, tính **phí + trượt giá 0.10%/vòng**), áp dụng **quản trị rủi ro 1% vốn/lệnh**, xuất **Equity Curve, Drawdown, Winrate, Profit Factor, Sharpe Ratio**, so sánh với **Buy & Hold**, và kiểm tra **In-Sample vs Out-of-Sample**!
"""
))

nb["cells"] = cells

out_nb = Path(__file__).resolve().parent.parent / "notebooks" / "04_smc_multi_timeframe_confluence.ipynb"
out_nb.parent.mkdir(parents=True, exist_ok=True)
with open(out_nb, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Generated notebook:", out_nb)
