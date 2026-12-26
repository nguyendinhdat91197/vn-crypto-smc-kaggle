"""Generate Notebook 02: SMC Market Structure — Causal Swings, BOS, CHoCH & Liquidity Sweeps."""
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
r"""# Bước 2: Cấu trúc Thị trường theo SMC — Swing High/Low, BOS, CHoCH & Quét Thanh khoản (Wick Sweep)

> **Mục tiêu học tập:**
> Ở Bước 1, ta đã giải phẫu từng cây nến đơn lẻ. Sang **Bước 2**, ta ghép các cây nến thành **bản đồ cấu trúc thị trường (Market Structure)** — xương sống của **Smart Money Concepts (SMC)**:
> 1. **Swing High / Swing Low (Đỉnh/Đáy cấu trúc) không bị Look-Ahead Bias:** Phân biệt thời điểm *đỉnh/đáy hình thành* (`pivot_idx`) vs thời điểm *ta thực sự biết nó tồn tại* (`confirmed_idx = pivot_idx + R`).
> 2. **BOS (Break of Structure) vs CHoCH (Change of Character):** Xây máy trạng thái xu hướng (`Bullish` / `Bearish`) dựa trên **giá đóng cửa thân nến (`Close`)** phá vỡ Swing xác nhận.
> 3. **Body Break vs Wick Sweep (Phá vỡ thật vs Quét thanh khoản râu nến):** Phân biệt rõ trường hợp *thân nến đóng vượt mức cản* (`BOS/CHoCH`) với trường hợp *chỉ thò râu quét qua rồi rút ngược lại* (`BSL Sweep` / `SSL Sweep`).
> 4. **Kiểm chứng định lượng 5 năm (`2020–2025`):** Đo lợi suất kỳ vọng sau `+5`, `+10`, `+20` nến của `BOS`, `CHoCH`, `Wick Sweep` và `BOS + Displacement` trên cả **Chứng khoán VN** (`VNINDEX`, `FPT`, `HPG`) và **Crypto** (`BTC 1D`, `BTC 4H`).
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
pd.set_option("display.width", 130)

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

    # Resample BTC_1D sạch từ BTC_4H (tránh lỗi nến ngày chưa đóng từ 07/2025)
    cnt = btc4h["Close"].resample("1D").count()
    btc1d = btc4h.resample("1D").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    btc1d = btc1d[cnt == 6].dropna()

    data = {
        "VNINDEX_1D": vni.loc[start_date:end_date].copy(),
        "FPT_1D": fpt.loc[start_date:end_date].copy(),
        "HPG_1D": hpg.loc[start_date:end_date].copy(),
        "BTC_1D": btc1d.loc[start_date:end_date].copy(),
        "BTC_4H": btc4h.loc[start_date:end_date].copy(),
    }
    return data

data = load_clean_data()
for k, v in data.items():
    print(f"{k:12s}: {len(v):5d} nến ({v.index.min().strftime('%Y-%m-%d')} -> {v.index.max().strftime('%Y-%m-%d')})")
"""
))

cells.append(nbf.v4.new_markdown_cell(
r"""## 1. Thuật toán Cấu trúc Thị trường SMC (Zero Look-Ahead Bias)

### Nguyên tắc tránh "nhìn trộm tương lai" (Look-Ahead Bias)
Một lỗi cực kỳ phổ biến khi code PTKT/SMC là dùng hàm tìm cực trị trên toàn bộ chuỗi rồi giả định ta biết đỉnh/đáy ngay tại cây nến tạo đỉnh đó.
- Thực tế, với cửa sổ $L$ nến bên trái và $R$ nến bên phải, tại nến $i$ ta **chưa thể biết** $H_i$ là đỉnh Swing.
- Ta chỉ **chính thức xác nhận** đỉnh Swing $H_i$ tại thời điểm đóng cửa của nến $i + R$.
- Do đó, mọi sự kiện `BOS`, `CHoCH` hay `Wick Sweep` tại nến $t$ **chỉ được phép so sánh với các mức Swing đã được xác nhận trước hoặc tại $t-1$** (`confirmed_idx < t`).

### Định nghĩa các sự kiện SMC tại nến $t$:
- **Bullish BOS:** `trend >= 0` và `Close[t] > active_swing_high` (tiếp diễn cấu trúc tăng).
- **Bullish CHoCH:** `trend == -1` và `Close[t] > active_swing_high` (đảo chiều cấu trúc giảm → tăng).
- **Bearish BOS:** `trend <= 0` và `Close[t] < active_swing_low` (tiếp diễn cấu trúc giảm).
- **Bearish CHoCH:** `trend == +1` và `Close[t] < active_swing_low` (đảo chiều cấu trúc tăng → giảm).
- **BSL Wick Sweep (Quét thanh khoản đỉnh / Phá vỡ giả tăng):** `High[t] > active_swing_high` **NHƯNG** `Close[t] <= active_swing_high`.
- **SSL Wick Sweep (Quét thanh khoản đáy / Phá vỡ giả giảm):** `Low[t] < active_swing_low` **NHƯNG** `Close[t] >= active_swing_low`.
- **Displacement Flag (kế thừa Bước 1):** `body_ratio >= 0.70` và `range >= 1.3 × median_range_20` — dùng để kiểm chứng xem *BOS có Displacement* có mạnh hơn *BOS thường* không!
"""
))

cells.append(nbf.v4.new_code_cell(
"""def detect_swings(df: pd.DataFrame, left: int = 5, right: int = 5) -> pd.DataFrame:
    \"\"\"Phát hiện Swing High / Swing Low chuẩn nhân quả (ghi nhận cả pivot_idx và confirmed_idx).\"\"\"
    highs = df["High"].to_numpy()
    lows = df["Low"].to_numpy()
    n = len(df)

    is_sh = np.zeros(n, dtype=bool)
    is_sl = np.zeros(n, dtype=bool)

    for i in range(left, n - right):
        win_h = highs[i - left : i + right + 1]
        win_l = lows[i - left : i + right + 1]
        # Đỉnh cao nhất trong cửa sổ (chặt với bên phải để tránh đánh dấu trùng 2 đỉnh bằng nhau liên tiếp)
        if highs[i] == win_h.max() and highs[i] > highs[i + 1 : i + right + 1].max() and highs[i] >= highs[i - left : i].max():
            is_sh[i] = True
        if lows[i] == win_l.min() and lows[i] < lows[i + 1 : i + right + 1].min() and lows[i] <= lows[i - left : i].min():
            is_sl[i] = True

    out = df.copy()
    out["is_swing_high"] = is_sh
    out["is_swing_low"] = is_sl
    out["swing_high_price"] = np.where(is_sh, highs, np.nan)
    out["swing_low_price"] = np.where(is_sl, lows, np.nan)
    return out


def analyze_smc_structure(df: pd.DataFrame, left: int = 5, right: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    \"\"\"
    Chạy máy trạng thái cấu trúc SMC không look-ahead bias.
    Trả về:
      - enriched_df: DataFrame gắn nhãn trend, swing, displacement và forward returns (+5, +10, +20)
      - events_df: Danh sách đầy đủ các sự kiện BOS, CHoCH, BSL_SWEEP, SSL_SWEEP (kèm tọa độ vẽ đường ngang)
    \"\"\"
    out = detect_swings(df, left=left, right=right)
    n = len(out)

    # Tính cờ Displacement kế thừa Bước 1
    rng = out["High"] - out["Low"]
    body = (out["Close"] - out["Open"]).abs()
    body_ratio = (body / rng.replace(0, np.nan)).fillna(0.0)
    med_rng = rng.rolling(20, min_periods=10).median()
    out["is_displacement"] = (body_ratio >= 0.70) & (rng >= 1.3 * med_rng)

    # Forward returns để kiểm chứng thống kê
    for h in (5, 10, 20):
        out[f"fwd_ret_{h}"] = (out["Close"].shift(-h) / out["Close"] - 1.0) * 100.0

    highs = out["High"].to_numpy()
    lows = out["Low"].to_numpy()
    closes = out["Close"].to_numpy()
    is_sh = out["is_swing_high"].to_numpy()
    is_sl = out["is_swing_low"].to_numpy()
    is_disp = out["is_displacement"].to_numpy()
    dates = out.index

    # Map confirmed_bar -> pivot_bar (chỉ biết sự tồn tại của pivot i khi kết thúc nến i + right)
    confirm_sh = {}
    confirm_sl = {}
    for i in range(n):
        c_idx = i + right
        if c_idx < n:
            if is_sh[i]:
                confirm_sh[c_idx] = i
            if is_sl[i]:
                confirm_sl[c_idx] = i

    trend = 0  # +1 Bullish, -1 Bearish, 0 Neutral
    active_sh = None  # dict: {pivot_idx, level, broken, swept}
    active_sl = None

    trend_arr = np.zeros(n, dtype=int)
    events = []

    for t in range(n):
        # 1. Kiểm tra phá vỡ / quét thanh khoản đối với các Swing ĐÃ XÁC NHẬN trước nến t
        bull_event = None
        bear_event = None

        if active_sh is not None and not active_sh["broken"]:
            lvl = active_sh["level"]
            if closes[t] > lvl:
                etype = "BULL_CHOCH" if trend == -1 else "BULL_BOS"
                bull_event = (etype, active_sh["pivot_idx"], lvl)
                active_sh["broken"] = True
                trend = 1
            elif highs[t] > lvl and closes[t] <= lvl and not active_sh["swept"]:
                bull_event = ("BSL_SWEEP", active_sh["pivot_idx"], lvl)
                active_sh["swept"] = True

        if active_sl is not None and not active_sl["broken"]:
            lvl = active_sl["level"]
            if closes[t] < lvl:
                etype = "BEAR_CHOCH" if trend == 1 else "BEAR_BOS"
                bear_event = (etype, active_sl["pivot_idx"], lvl)
                active_sl["broken"] = True
                trend = -1
            elif lows[t] < lvl and closes[t] >= lvl and not active_sl["swept"]:
                bear_event = ("SSL_SWEEP", active_sl["pivot_idx"], lvl)
                active_sl["swept"] = True

        for ev in (bull_event, bear_event):
            if ev is not None:
                etype, p_idx, lvl = ev
                events.append({
                    "event_idx": t,
                    "event_date": dates[t],
                    "pivot_idx": p_idx,
                    "pivot_date": dates[p_idx],
                    "event_type": etype,
                    "level": lvl,
                    "close": closes[t],
                    "with_displacement": bool(is_disp[t]),
                    "fwd_ret_5": out["fwd_ret_5"].iloc[t],
                    "fwd_ret_10": out["fwd_ret_10"].iloc[t],
                    "fwd_ret_20": out["fwd_ret_20"].iloc[t],
                })

        # 2. Sau khi nến t đóng cửa, cập nhật Swing mới được xác nhận tại t (cho các nến t+1 trở đi)
        if t in confirm_sh:
            p_idx = confirm_sh[t]
            active_sh = {"pivot_idx": p_idx, "level": highs[p_idx], "broken": False, "swept": False}
        if t in confirm_sl:
            p_idx = confirm_sl[t]
            active_sl = {"pivot_idx": p_idx, "level": lows[p_idx], "broken": False, "swept": False}

        trend_arr[t] = trend

    out["smc_trend"] = trend_arr
    events_df = pd.DataFrame(events)
    return out, events_df

# Chạy phân tích trên cả 2 thang cấu trúc: External (k=5) cho 1D và Internal (k=3) cho 4H (và so sánh k=3 vs k=5)
results_ext = {}
results_int = {}

for name, df in data.items():
    results_ext[name] = analyze_smc_structure(df, left=5, right=5)
    results_int[name] = analyze_smc_structure(df, left=3, right=3)

print("=== TỔNG QUAN SỐ LƯỢNG SỰ KIỆN SMC (2020–2025) — EXTERNAL SWING (k=5) ===")
count_rows = []
for name, (edf, ev) in results_ext.items():
    vc = ev["event_type"].value_counts() if len(ev) else pd.Series(dtype=int)
    total_breaks = int(vc.get("BULL_BOS", 0) + vc.get("BEAR_BOS", 0) + vc.get("BULL_CHOCH", 0) + vc.get("BEAR_CHOCH", 0))
    total_sweeps = int(vc.get("BSL_SWEEP", 0) + vc.get("SSL_SWEEP", 0))
    sweep_ratio = total_sweeps / max(total_breaks + total_sweeps, 1) * 100
    count_rows.append({
        "Asset": name,
        "SwingHighs": int(edf["is_swing_high"].sum()),
        "SwingLows": int(edf["is_swing_low"].sum()),
        "BULL_BOS": int(vc.get("BULL_BOS", 0)),
        "BEAR_BOS": int(vc.get("BEAR_BOS", 0)),
        "BULL_CHOCH": int(vc.get("BULL_CHOCH", 0)),
        "BEAR_CHOCH": int(vc.get("BEAR_CHOCH", 0)),
        "BSL_SWEEP": int(vc.get("BSL_SWEEP", 0)),
        "SSL_SWEEP": int(vc.get("SSL_SWEEP", 0)),
        "Sweep Share (%)": round(sweep_ratio, 1),
    })

counts_df = pd.DataFrame(count_rows)
print(counts_df.to_string(index=False))
counts_df.to_csv(OUTPUT_DIR / "step2_smc_event_counts.csv", index=False)
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 2. Kiểm chứng Định lượng SMC: Body Break (`BOS/CHoCH`) vs Wick Sweep (`Quét râu`)

Đây là câu hỏi thực chiến quan trọng nhất với bất kỳ trader nào theo Price Action/SMC:
- **Khi giá đóng cửa vượt đỉnh (`BULL_BOS`)**, liệu xác suất tăng tiếp sau 10 phiên có cao hơn khi **chỉ thò râu quét qua đỉnh rồi đóng ngược lại (`BSL_SWEEP`)** không?
- **Khi giá chỉ quét râu dưới đáy cũ rồi rút chân lên (`SSL_SWEEP`)**, nó có thực sự là tín hiệu **mua ngược (Liquidity Grab)** tốt hơn so với khi **thân nến đóng thủng đáy (`BEAR_BOS`)** không?
- **Cờ `Displacement` (từ Bước 1)** khi đi kèm `BOS` có làm tăng chất lượng tín hiệu không?
"""
))

cells.append(nbf.v4.new_code_cell(
"""def build_event_performance_table(results_dict: dict) -> pd.DataFrame:
    rows = []
    for asset, (_, ev) in results_dict.items():
        if len(ev) == 0:
            continue
        for etype in ["BULL_BOS", "BULL_CHOCH", "BSL_SWEEP", "BEAR_BOS", "BEAR_CHOCH", "SSL_SWEEP"]:
            sub = ev[ev["event_type"] == etype].dropna(subset=["fwd_ret_10"])
            if len(sub) == 0:
                continue
            # Với tín hiệu tăng (BULL_BOS, BULL_CHOCH, SSL_SWEEP -> kỳ vọng hồi/tăng), tính % phiên có fwd_ret_10 > 0
            # Với tín hiệu giảm (BEAR_BOS, BEAR_CHOCH, BSL_SWEEP -> kỳ vọng chỉnh/giảm), tính % phiên có fwd_ret_10 < 0
            expect_up = etype in ("BULL_BOS", "BULL_CHOCH", "SSL_SWEEP")
            hit_rate = (sub["fwd_ret_10"] > 0).mean() * 100 if expect_up else (sub["fwd_ret_10"] < 0).mean() * 100
            rows.append({
                "Asset": asset,
                "Event": etype,
                "ExpectedDir": "UP" if expect_up else "DOWN",
                "Count": len(sub),
                "Avg +5 (%)": round(sub["fwd_ret_5"].mean(), 2),
                "Avg +10 (%)": round(sub["fwd_ret_10"].mean(), 2),
                "Avg +20 (%)": round(sub["fwd_ret_20"].mean(), 2),
                "HitRate +10 (%)": round(hit_rate, 1),
            })
    return pd.DataFrame(rows)

perf_df = build_event_performance_table(results_ext)
print("=== HIỆU SUẤT KỲ VỌNG SAU CÁC SỰ KIỆN SMC (EXTERNAL SWING k=5, 2020–2025) ===")
print(perf_df.to_string(index=False))
perf_df.to_csv(OUTPUT_DIR / "step2_smc_event_performance.csv", index=False)

# Kiểm chứng bổ sung: BOS kèm Displacement vs BOS không kèm Displacement (gộp toàn bộ 1D assets)
print("\\n=== KIỂM CHỨNG KẾT HỢP BƯỚC 1 + BƯỚC 2: BOS CÓ DISPLACEMENT vs BOS THƯỜNG (KHUNG 1D) ===")
all_1d_ev = pd.concat(
    [ev.assign(Asset=a) for a, (_, ev) in results_ext.items() if a.endswith("1D")],
    ignore_index=True,
)
disp_rows = []
for etype in ["BULL_BOS", "BEAR_BOS", "BULL_CHOCH", "BEAR_CHOCH"]:
    for has_d in [True, False]:
        sub = all_1d_ev[(all_1d_ev["event_type"] == etype) & (all_1d_ev["with_displacement"] == has_d)].dropna(subset=["fwd_ret_10"])
        if len(sub) == 0:
            continue
        is_up = etype.startswith("BULL")
        hr = (sub["fwd_ret_10"] > 0).mean() * 100 if is_up else (sub["fwd_ret_10"] < 0).mean() * 100
        disp_rows.append({
            "Event": etype,
            "With Displacement": "Có" if has_d else "Không",
            "Count": len(sub),
            "Avg +5 (%)": round(sub["fwd_ret_5"].mean(), 2),
            "Avg +10 (%)": round(sub["fwd_ret_10"].mean(), 2),
            "Avg +20 (%)": round(sub["fwd_ret_20"].mean(), 2),
            "HitRate +10 (%)": round(hr, 1),
        })
disp_df = pd.DataFrame(disp_rows)
print(disp_df.to_string(index=False))

# So sánh độ nhạy Internal (k=3) vs External (k=5)
print("\\n=== SO SÁNH ĐỘ NHẠY CẤU TRÚC: INTERNAL (k=3) vs EXTERNAL (k=5) ===")
scale_rows = []
for asset in ["VNINDEX_1D", "FPT_1D", "BTC_1D", "BTC_4H"]:
    for label, res in [("Internal (k=3)", results_int[asset]), ("External (k=5)", results_ext[asset])]:
        _, ev = res
        n_bos = int(ev["event_type"].isin(["BULL_BOS", "BEAR_BOS"]).sum())
        n_choch = int(ev["event_type"].isin(["BULL_CHOCH", "BEAR_CHOCH"]).sum())
        n_sweep = int(ev["event_type"].isin(["BSL_SWEEP", "SSL_SWEEP"]).sum())
        scale_rows.append({
            "Asset": asset,
            "Scale": label,
            "BOS": n_bos,
            "CHoCH": n_choch,
            "Sweeps": n_sweep,
            "CHoCH/BOS Ratio": round(n_choch / max(n_bos, 1), 2),
        })
print(pd.DataFrame(scale_rows).to_string(index=False))
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 3. Vẽ Bản đồ Cấu trúc SMC (`Swing`, `BOS`, `CHoCH`, `Sweep`) trên Biểu đồ Nến

Ta tự viết hàm vẽ biểu đồ nến SMC sắc nét bằng `matplotlib` để kiểm soát chính xác từng đường ngang cấu trúc:
- **Chấm tam giác nhỏ trên đỉnh / dưới đáy:** `Swing High` / `Swing Low` xác nhận.
- **Đường ngang nét liền + nhãn `BOS`:** Xanh đậm (`Bullish BOS`), Đỏ đậm (`Bearish BOS`).
- **Đường ngang nét dày + nhãn `CHoCH`:** Tím (`Bullish CHoCH` — đảo chiều lên), Cam cháy (`Bearish CHoCH` — đảo chiều xuống).
- **Đường chấm bi + ký hiệu `×` (`Sweep`):** Cú quét râu qua thanh khoản đỉnh/đáy nhưng đóng cửa tụt lại bên trong!
- **Nền mờ phía sau:** Xanh nhạt khi `smc_trend == +1` (Cấu trúc Tăng), Hồng nhạt khi `smc_trend == -1` (Cấu trúc Giảm).
"""
))

cells.append(nbf.v4.new_code_cell(
"""def plot_smc_structure(
    df_enriched: pd.DataFrame,
    events_df: pd.DataFrame,
    title: str,
    save_path: Path,
    n_bars: int = 140,
):
    total_n = len(df_enriched)
    start_idx = max(0, total_n - n_bars)
    sub = df_enriched.iloc[start_idx:].copy()
    sub_len = len(sub)

    fig, (ax, ax_vol) = plt.subplots(
        2, 1, figsize=(16, 8.8), sharex=True,
        gridspec_kw={"height_ratios": [4.2, 1.0], "hspace": 0.04}
    )

    # 1. Tô nền trạng thái cấu trúc SMC (Bullish = xanh nhạt, Bearish = đỏ nhạt)
    trends = sub["smc_trend"].to_numpy()
    seg_start = 0
    for i in range(1, sub_len + 1):
        if i == sub_len or trends[i] != trends[seg_start]:
            tr = trends[seg_start]
            if tr == 1:
                ax.axvspan(seg_start - 0.5, i - 0.5, color="#10B981", alpha=0.06, zorder=0)
            elif tr == -1:
                ax.axvspan(seg_start - 0.5, i - 0.5, color="#EF4444", alpha=0.06, zorder=0)
            seg_start = i

    # 2. Vẽ nến OHLC & Volume
    opens = sub["Open"].to_numpy()
    highs = sub["High"].to_numpy()
    lows = sub["Low"].to_numpy()
    closes = sub["Close"].to_numpy()
    vols = sub["Volume"].to_numpy()

    xs = np.arange(sub_len)
    up = closes >= opens
    bar_colors = np.where(up, "#10B981", "#EF4444")

    # Râu nến
    ax.vlines(xs, lows, highs, color=bar_colors, linewidth=1.0, zorder=2)
    # Thân nến
    body_bottom = np.minimum(opens, closes)
    body_height = np.maximum(np.abs(closes - opens), (highs.max() - lows.min()) * 0.0012)
    ax.bar(xs, body_height, bottom=body_bottom, width=0.62, color=bar_colors, edgecolor=bar_colors, linewidth=0.5, zorder=3)

    # Volume
    ax_vol.bar(xs, vols, width=0.62, color=np.where(up, "#6EE7B7", "#FCA5A5"), edgecolor="none", zorder=2)

    # 3. Đánh dấu Swing High / Swing Low
    price_span = highs.max() - lows.min()
    pad = price_span * 0.018

    sh_x = np.where(sub["is_swing_high"].to_numpy())[0]
    sl_x = np.where(sub["is_swing_low"].to_numpy())[0]
    ax.scatter(sh_x, highs[sh_x] + pad * 0.6, marker="v", s=26, color="#6B7280", alpha=0.8, zorder=4)
    ax.scatter(sl_x, lows[sl_x] - pad * 0.6, marker="^", s=26, color="#6B7280", alpha=0.8, zorder=4)

    # 4. Vẽ các sự kiện BOS, CHoCH và Wick Sweep trong cửa sổ
    style_map = {
        "BULL_BOS":   ("#047857", "-",  1.6, "BOS",   "bottom"),
        "BEAR_BOS":   ("#B91C1C", "-",  1.6, "BOS",   "top"),
        "BULL_CHOCH": ("#7C3AED", "-",  2.3, "CHoCH", "bottom"),
        "BEAR_CHOCH": ("#EA580C", "-",  2.3, "CHoCH", "top"),
        "BSL_SWEEP":  ("#D97706", ":",  1.3, "x BSL", "bottom"),
        "SSL_SWEEP":  ("#2563EB", ":",  1.3, "x SSL", "top"),
    }

    ev_win = events_df[events_df["event_idx"] >= start_idx].copy()
    for _, row in ev_win.iterrows():
        x_end = int(row["event_idx"] - start_idx)
        x_start = max(0, int(row["pivot_idx"] - start_idx))
        lvl = float(row["level"])
        etype = row["event_type"]
        color, ls, lw, tag, va = style_map[etype]

        ax.hlines(lvl, x_start, x_end, colors=color, linestyles=ls, linewidths=lw, zorder=5)

        if etype in ("BSL_SWEEP", "SSL_SWEEP"):
            marker_y = highs[x_end] + pad * 0.8 if etype == "BSL_SWEEP" else lows[x_end] - pad * 0.8
            ax.scatter([x_end], [marker_y], marker="x", s=55, linewidths=2.0, color=color, zorder=6)
            ax.text(
                (x_start + x_end) / 2,
                lvl + (pad * 0.35 if va == "bottom" else -pad * 0.35),
                tag, color=color, fontsize=7.5, fontweight="bold", ha="center", va=va, zorder=6,
            )
        else:
            disp_star = "★" if row["with_displacement"] else ""
            ax.text(
                (x_start + x_end) / 2,
                lvl + (pad * 0.35 if va == "bottom" else -pad * 0.35),
                f"{tag}{disp_star}",
                color=color, fontsize=8.2, fontweight="bold", ha="center", va=va,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=color, alpha=0.82, lw=0.8),
                zorder=6,
            )

    # 5. Trục X (ngày) & Chú giải
    tick_step = max(1, sub_len // 10)
    tick_pos = np.arange(0, sub_len, tick_step)
    is_intraday = (sub.index[1] - sub.index[0]) < pd.Timedelta(hours=12)
    fmt = "%m-%d %Hh" if is_intraday else "%Y-%m-%d"
    ax_vol.set_xticks(tick_pos)
    ax_vol.set_xticklabels([sub.index[i].strftime(fmt) for i in tick_pos], rotation=20, ha="right", fontsize=9)

    ax.set_ylabel("Giá", fontsize=11)
    ax_vol.set_ylabel("Volume", fontsize=10)
    ax.grid(True, linestyle=":", color="#D1D5DB", alpha=0.8)
    ax_vol.grid(True, linestyle=":", color="#D1D5DB", alpha=0.8)
    ax.set_xlim(-1.5, sub_len + 1.5)
    ax.set_ylim(lows.min() - pad * 3.0, highs.max() + pad * 3.5)

    legend_handles = [
        Line2D([0], [0], color="#047857", lw=2, label="Bullish BOS (★ = kèm Displacement)"),
        Line2D([0], [0], color="#B91C1C", lw=2, label="Bearish BOS"),
        Line2D([0], [0], color="#7C3AED", lw=2.5, label="Bullish CHoCH (Đảo chiều lên)"),
        Line2D([0], [0], color="#EA580C", lw=2.5, label="Bearish CHoCH (Đảo chiều xuống)"),
        Line2D([0], [0], color="#D97706", lw=1.5, ls=":", marker="x", label="BSL Sweep (Quét râu đỉnh)"),
        Line2D([0], [0], color="#2563EB", lw=1.5, ls=":", marker="x", label="SSL Sweep (Quét râu đáy)"),
        mpatches.Patch(color="#10B981", alpha=0.15, label="Vùng cấu trúc Tăng"),
        mpatches.Patch(color="#EF4444", alpha=0.15, label="Vùng cấu trúc Giảm"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", ncol=2, fontsize=8.5, framealpha=0.92)
    ax.set_title(title, fontsize=13.5, fontweight="bold", pad=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved: {save_path} | Events in window: {len(ev_win)}")

# Biểu đồ 1: FPT 1D (External Structure k=5)
plot_smc_structure(
    *results_ext["FPT_1D"],
    title="FPT (HOSE - 1D) — Bản đồ Cấu trúc SMC (External Swing k=5, 140 phiên gần nhất)",
    save_path=OUTPUT_DIR / "04_smc_structure_fpt_1d.png",
    n_bars=140,
)

# Biểu đồ 2: BTC 1D (External Structure k=5)
plot_smc_structure(
    *results_ext["BTC_1D"],
    title="BTC/USDT (Binance - 1D) — Bản đồ Cấu trúc SMC (External Swing k=5, 140 phiên gần nhất)",
    save_path=OUTPUT_DIR / "05_smc_structure_btc_1d.png",
    n_bars=140,
)

# Biểu đồ 3: BTC 4H (Internal Structure k=3)
plot_smc_structure(
    *results_int["BTC_4H"],
    title="BTC/USDT (Binance - 4H) — Bản đồ Cấu trúc Nội bộ SMC (Internal Swing k=3, 150 nến gần nhất)",
    save_path=OUTPUT_DIR / "06_smc_structure_btc_4h.png",
    n_bars=150,
)
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 4. Dashboard Định lượng: So sánh Phá vỡ Thật (`BOS/CHoCH`) vs Quét Râu (`Wick Sweep`) trên 2 Thị trường"""
))

cells.append(nbf.v4.new_code_cell(
"""plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
fig.suptitle("Bước 2: Kiểm chứng Định lượng Cấu trúc SMC — Chứng khoán VN vs BTC (2020–2025, Swing k=5)",
             fontsize=14, fontweight="bold", y=1.02)

assets = ["VNINDEX_1D", "FPT_1D", "HPG_1D", "BTC_1D", "BTC_4H"]
x = np.arange(len(assets))

# Panel 1: Tỷ trọng Quét râu (Wick Sweep %) trong tổng số lần chạm phá Swing
ax = axes[0]
sweep_shares = counts_df.set_index("Asset").loc[assets, "Sweep Share (%)"].to_numpy()
bar_cols = ["#2563EB", "#059669", "#D97706", "#7C3AED", "#EC4899"]
bars = ax.bar(x, sweep_shares, color=bar_cols, alpha=0.85, width=0.58)
for i, v in enumerate(sweep_shares):
    ax.text(i, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(assets, rotation=15)
ax.set_ylim(0, max(sweep_shares) * 1.2)
ax.set_title("1. Tỷ trọng Quét râu (Wick Sweep) / Tổng số lần phá Swing")
ax.set_ylabel("% là Quét râu (không đóng cửa vượt)")

# Panel 2: Lợi suất trung bình +10 nến: Bullish BOS vs BSL Sweep (Phá đỉnh thật vs Quét râu đỉnh)
ax = axes[1]
pivot_ret = perf_df.pivot(index="Asset", columns="Event", values="Avg +10 (%)").reindex(assets)
w = 0.36
v_bos = pivot_ret.get("BULL_BOS", pd.Series(0, index=assets)).fillna(0).to_numpy()
v_bsl = pivot_ret.get("BSL_SWEEP", pd.Series(0, index=assets)).fillna(0).to_numpy()
ax.bar(x - w/2, v_bos, width=w, color="#10B981", label="BULL_BOS (Đóng trên đỉnh)")
ax.bar(x + w/2, v_bsl, width=w, color="#F59E0B", label="BSL_SWEEP (Quét râu đỉnh)")
ax.axhline(0, color="#374151", linewidth=1.0)
for i, (a, b) in enumerate(zip(v_bos, v_bsl)):
    ax.text(i - w/2, a + (0.15 if a >= 0 else -0.45), f"{a:+.1f}%", ha="center", fontsize=8)
    ax.text(i + w/2, b + (0.15 if b >= 0 else -0.45), f"{b:+.1f}%", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(assets, rotation=15)
ax.set_title("2. Lợi suất TB sau +10 nến: Phá Đỉnh (BOS) vs Quét Đỉnh (BSL)")
ax.set_ylabel("Avg Forward Return +10 (%)")
ax.legend(fontsize=8.5)

# Panel 3: Lợi suất trung bình +10 nến: Bearish BOS vs SSL Sweep (Thủng đáy thật vs Quét râu đáy)
ax = axes[2]
v_bbos = pivot_ret.get("BEAR_BOS", pd.Series(0, index=assets)).fillna(0).to_numpy()
v_ssl = pivot_ret.get("SSL_SWEEP", pd.Series(0, index=assets)).fillna(0).to_numpy()
ax.bar(x - w/2, v_bbos, width=w, color="#EF4444", label="BEAR_BOS (Đóng dưới đáy)")
ax.bar(x + w/2, v_ssl, width=w, color="#3B82F6", label="SSL_SWEEP (Quét râu đáy)")
ax.axhline(0, color="#374151", linewidth=1.0)
for i, (a, b) in enumerate(zip(v_bbos, v_ssl)):
    ax.text(i - w/2, a + (0.15 if a >= 0 else -0.45), f"{a:+.1f}%", ha="center", fontsize=8)
    ax.text(i + w/2, b + (0.15 if b >= 0 else -0.45), f"{b:+.1f}%", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(assets, rotation=15)
ax.set_title("3. Lợi suất TB sau +10 nến: Thủng Đáy (BOS) vs Quét Đáy (SSL)")
ax.set_ylabel("Avg Forward Return +10 (%)")
ax.legend(fontsize=8.5)

plt.tight_layout()
chart4_path = OUTPUT_DIR / "07_smc_bos_vs_sweep_stats.png"
plt.savefig(chart4_path, dpi=150, bbox_inches="tight")
plt.show()
print("Saved:", chart4_path)
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 5. Cầu nối sang Bước 3 — Vùng Cung/Cầu SMC: Order Block (OB), Fair Value Gap (FVG) & Liquidity

Sau Bước 2, bạn đã có **bản đồ xu hướng cấu trúc (Market Structure)** sạch sẽ, không look-ahead bias:
- Biết **xu hướng chính** đang là Tăng hay Giảm (`BOS` / `CHoCH`).
- Phân biệt được **phá vỡ đóng cửa** vs **quét râu thanh khoản (`BSL/SSL Sweep`)**.

Tuy nhiên, trong SMC ta **KHÔNG đuổi giá ngay lúc BOS xảy ra** — mà sẽ **chờ giá hồi về (Pullback)** các vùng dấu chân dòng tiền lớn (POI — *Point of Interest*) vừa tạo ra cú BOS/CHoCH đó:
👉 **Bước 3 tiếp theo:** Ta sẽ code nhận diện & kiểm chứng:
1. **Fair Value Gap (FVG)** — tách riêng *Intraday FVG* và *Opening Gap (ATO)* của chứng khoán VN, đo tỷ lệ giá quay lại lấp FVG (*Mitigation Rate*).
2. **Order Block (OB)** — cây nến ngược màu cuối cùng trước cú **Displacement + BOS/CHoCH**.
3. **Vùng Premium / Discount (Fib 50% của con sóng cấu trúc)** — lọc chỉ mua ở vùng *Discount* (dưới 50%) trong cấu trúc tăng và bán ở *Premium* (trên 50%) trong cấu trúc giảm.
"""
))

nb["cells"] = cells

out_nb = Path(__file__).resolve().parent.parent / "notebooks" / "02_smc_market_structure_bos_choch.ipynb"
out_nb.parent.mkdir(parents=True, exist_ok=True)
with open(out_nb, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Generated notebook:", out_nb)
