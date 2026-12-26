"""Generate Notebook 01: OHLCV Data Hygiene & Price Action Candle Anatomy (VN Stock vs Crypto)."""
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
"""# Bước 1: Dữ liệu OHLCV, Giải phẫu Nến (Price Action) & "Tính cách" Chứng khoán VN vs Crypto

> **Mục tiêu học tập (Hướng Price Action & SMC):**
> Mọi khái niệm trong **Smart Money Concepts (SMC)** — như *BOS/CHoCH, Liquidity Sweep (Quét thanh khoản), Fair Value Gap (FVG), Order Block (OB)* — đều được xây dựng trực tiếp từ **4 mức giá OHLC (`Open, High, Low, Close`) và Khối lượng (`Volume`)**.
>
> Trong Notebook 01 này, chúng ta sẽ:
> 1. **Nạp & Vệ sinh dữ liệu thực tế từ Kaggle** (`VNINDEX`, `FPT`, `HPG` và `BTC/USDT`) — phát hiện các bẫy dữ liệu thực chiến (dòng trùng lặp, timestamp bị thiếu).
> 2. **Giải phẫu từng cây nến** thành các chỉ số hình học Price Action: `Body Ratio`, `Upper/Lower Wick Ratio`, `Range %`, `Opening Gap`.
> 3. **Định nghĩa định lượng** 3 viên gạch nền tảng của SMC: **Displacement (Nến xung lực)**, **Pin Bar / Rejection (Rút râu từ chối)** và **FVG sơ bộ (Khoảng trống 3 nến)**.
> 4. **So sánh định lượng & trực quan** "tính cách" giữa Chứng khoán Việt Nam và Crypto trong cùng giai đoạn 5 năm (`2020-08` đến `2025-08`).
"""
))

cells.append(nbf.v4.new_code_cell(
"""import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
try:
    import mplfinance as mpf
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'mplfinance'])
    import mplfinance as mpf

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 120)

# Tương thích tự động giữa môi trường Kaggle (/kaggle/input) và local (../data)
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

PATHS = {
    "VNINDEX_1D": resolve_data_file(
        "vnstockdata/HOSE_DLY_VNINDEX1D.csv",
        "vnstock/HOSE_DLY_VNINDEX1D.csv",
    ),
    "FPT_1D": resolve_data_file(
        "stock-prices-vn30-index-vietnam-82025/vn30_dataset/FPT.csv",
        "vn30/vn30_dataset/FPT.csv",
    ),
    "HPG_1D": resolve_data_file(
        "stock-prices-vn30-index-vietnam-82025/vn30_dataset/HPG.csv",
        "vn30/vn30_dataset/HPG.csv",
    ),
    "BTC_1D": resolve_data_file(
        "bitcoin-historical-datasets-2018-2024/btc_1d_data_2018_to_2025.csv",
        "btc/btc_1d_data_2018_to_2025.csv",
    ),
    "BTC_4H": resolve_data_file(
        "bitcoin-historical-datasets-2018-2024/btc_4h_data_2018_to_2025.csv",
        "btc/btc_4h_data_2018_to_2025.csv",
    ),
}

for k, v in PATHS.items():
    print(f"{k:12s} -> {v}")
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 1. Nạp & Vệ sinh Dữ liệu (Data Hygiene Audit)

Trước khi vẽ nến hay chạy bất kỳ thuật toán SMC nào, ta **bắt buộc** phải kiểm tra 4 lỗi phổ biến trên dữ liệu thật:
- **Dòng trùng lặp thời gian (Duplicate timestamps):** Làm hỏng hoàn toàn cấu trúc 3 nến (FVG) và phát hiện đỉnh/đáy (Swing).
- **Timestamp bị `NaN`:** Gây lỗi khi sắp xếp chuỗi thời gian.
- **Bất thường OHLC:** Ví dụ `High < max(Open, Close)` hoặc `Low > min(Open, Close)`.
- **Sai lệch múi giờ / khoảng thời gian so sánh:** Để so sánh công bằng Chứng khoán VN và BTC, ta sẽ chuẩn hóa ngày về UTC-naive và xét chung cửa sổ **5 năm (`2020-08-03` → `2025-08-01`)**.
"""
))

cells.append(nbf.v4.new_code_cell(
"""def load_and_clean_ohlcv(path: Path, source_type: str) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(path)
    raw_rows = len(raw)

    if source_type == "vn30":
        df = raw.rename(columns={
            "time": "Date", "open": "Open", "high": "High",
            "low": "Low", "close": "Close", "volume": "Volume",
        })[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    elif source_type == "vnindex":
        df = raw.rename(columns={
            "time": "Date", "open": "Open", "high": "High",
            "low": "Low", "close": "Close", "Volume": "Volume",
        })[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
        # Unix timestamp (UTC 02:00 = 09:00 giờ VN -> chuẩn hóa về ngày giao dịch)
        df["Date"] = pd.to_datetime(df["Date"], unit="s", errors="coerce").dt.normalize()
    elif source_type == "btc":
        df = raw[["Open time", "Open", "High", "Low", "Close", "Volume"]].rename(
            columns={"Open time": "Date"}
        ).copy()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True).dt.tz_localize(None)
    else:
        raise ValueError(f"Unknown source_type: {source_type}")

    null_dates = int(df["Date"].isna().sum())
    df = df.dropna(subset=["Date", "Open", "High", "Low", "Close"])

    dup_dates = int(df["Date"].duplicated().sum())
    df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").set_index("Date")

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Volume"] = df["Volume"].fillna(0.0)

    ohlc_bad = int(
        ((df["High"] < df[["Open", "Close"]].max(axis=1)) |
         (df["Low"] > df[["Open", "Close"]].min(axis=1)) |
         (df["Low"] <= 0)).sum()
    )
    if ohlc_bad > 0:
        df = df[
            (df["High"] >= df[["Open", "Close"]].max(axis=1)) &
            (df["Low"] <= df[["Open", "Close"]].min(axis=1)) &
            (df["Low"] > 0)
        ]

    report = {
        "raw_rows": raw_rows,
        "null_dates_dropped": null_dates,
        "duplicates_dropped": dup_dates,
        "ohlc_anomalies": ohlc_bad,
        "clean_rows": len(df),
        "start_date": str(df.index.min())[:10],
        "end_date": str(df.index.max())[:10],
    }
    return df, report

datasets_raw = {}
audit_rows = []
for name, stype in [
    ("VNINDEX_1D", "vnindex"),
    ("FPT_1D", "vn30"),
    ("HPG_1D", "vn30"),
    ("BTC_1D_RAW", "btc"),
    ("BTC_4H", "btc"),
]:
    path_key = "BTC_1D" if name == "BTC_1D_RAW" else name
    df_clean, rep = load_and_clean_ohlcv(PATHS[path_key], stype)
    datasets_raw[name] = df_clean
    audit_rows.append({"Asset": name, **rep})

# Phát hiện lỗi nến ngày chưa đóng ở BTC_1D_RAW từ 2025-07-05 trở đi (volume & range sụt bất thường)
# Giải pháp chuẩn Quant: resample BTC_1D trực tiếp từ chuỗi BTC_4H nguyên vẹn (chỉ giữ ngày đủ 6 nến 4H)
btc_4h_clean = datasets_raw["BTC_4H"]
counts_per_day = btc_4h_clean["Close"].resample("1D").count()
btc_1d_resampled = btc_4h_clean.resample("1D").agg({
    "Open": "first",
    "High": "max",
    "Low": "min",
    "Close": "last",
    "Volume": "sum",
})
incomplete_days = int((counts_per_day < 6).sum())
btc_1d_resampled = btc_1d_resampled[counts_per_day == 6].dropna()
datasets_raw["BTC_1D"] = btc_1d_resampled
del datasets_raw["BTC_1D_RAW"]

audit_rows.append({
    "Asset": "BTC_1D (from 4H)",
    "raw_rows": len(counts_per_day),
    "null_dates_dropped": 0,
    "duplicates_dropped": 0,
    "ohlc_anomalies": incomplete_days,
    "clean_rows": len(btc_1d_resampled),
    "start_date": str(btc_1d_resampled.index.min())[:10],
    "end_date": str(btc_1d_resampled.index.max())[:10],
})

audit_df = pd.DataFrame(audit_rows)
print("=== BÁO CÁO VỆ SINH DỮ LIỆU (DATA QUALITY AUDIT) ===")
print(audit_df.to_string(index=False))
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""### Nhận xét quan trọng từ Data Quality Audit (Bài học thực chiến!)
1. **`FPT_1D` và `HPG_1D`** đều có **251 dòng trùng ngày** trong file gốc trên Kaggle! Nếu không lọc trùng trước khi chạy code, các nến trùng nhau sẽ tạo ra lợi suất `0%` giả và phá hỏng thuật toán tìm Swing High/Low hay FVG.
2. **`BTC_4H`** có **1 dòng bị `NaN` ở cột thời gian** ở cuối file — đã loại bỏ.
3. **`BTC_1D_RAW`** bị lỗi **nến ngày chưa đóng hết (incomplete candles)** từ ngày `2025-07-05` trở đi (volume tụt từ ~15.000 BTC xuống vài trăm BTC và sinh ra các khoảng gap giả). Nhờ kiểm tra biểu đồ, ta phát hiện ra ngay và **tái tạo (resample) lại `BTC_1D` từ chuỗi `BTC_4H` nguyên vẹn** (chỉ giữ những ngày đủ 6 cây nến 4H).
4. **`VNINDEX_1D`** dùng Unix timestamp (02:00 UTC = 09:00 giờ VN) — đã chuẩn hóa về ngày giao dịch sạch.
"""
))

cells.append(nbf.v4.new_markdown_cell(
r"""## 2. Giải phẫu Nến (Candle Anatomy) theo Tư duy Price Action & SMC

Với mỗi cây nến, ta tách ra các thành phần hình học cốt lõi:

- **Biên độ toàn nến (`range`):** $H - L$
- **Thân nến (`body`):** $|C - O|$ → đo sức mạnh kiểm soát của bên mua/bán.
- **Râu trên (`upper_wick`):** $H - \max(O, C)$ → đo áp lực bán ép giá xuống từ đỉnh phiên.
- **Râu dưới (`lower_wick`):** $\min(O, C) - L$ → đo lực cầu đỡ giá từ đáy phiên.
- **Tỷ lệ thân (`body_ratio`):** $\frac{\text{body}}{\text{range}}$
- **Opening Gap (`gap_pct`):** $\frac{O_t - C_{t-1}}{C_{t-1}}$ → khoảng trống giá giữa phiên đóng cửa trước và mở cửa hiện tại.

Từ đây, ta định nghĩa 3 mẫu nến nền tảng cho **SMC**:
1. **Displacement Candle (Nến Xung lực):**
   - `body_ratio >= 0.70` **VÀ** `range >= 1.3 × median(range, 20 phiên)`.
   - *Ý nghĩa SMC:* Cho thấy tổ chức / dòng tiền lớn đẩy giá dứt khoát, không do dự — thường là nến tạo **BOS** và để lại **Fair Value Gap (FVG)**.
2. **Pin Bar / Rejection Candle (Nến Rút râu từ chối giá):**
   - `body_ratio <= 0.35` **VÀ** (`lower_wick_ratio >= 0.55` → *Bullish Rejection*, hoặc `upper_wick_ratio >= 0.55` → *Bearish Rejection*).
   - *Ý nghĩa SMC:* Dấu hiệu sơ khai của **Liquidity Sweep** (giá quét vượt vùng thanh khoản rồi bị rút ngược lại nhanh chóng).
3. **Fair Value Gap sơ bộ (FVG 3 nến):**
   - **Bullish FVG** tại nến giữa $t-1$: `Low[t] > High[t-2]` (khoảng trống chưa được lấp giữa đỉnh nến $t-2$ và đáy nến $t$).
   - **Bearish FVG** tại nến giữa $t-1$: `High[t] < Low[t-2]`.
"""
))

cells.append(nbf.v4.new_code_cell(
"""def add_price_action_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    eps = 1e-9

    out["ret_pct"] = out["Close"].pct_change() * 100.0
    out["gap_pct"] = (out["Open"] - out["Close"].shift(1)) / out["Close"].shift(1) * 100.0
    out["range"] = out["High"] - out["Low"]
    out["range_pct"] = out["range"] / out["Open"] * 100.0

    out["body"] = (out["Close"] - out["Open"]).abs()
    out["upper_wick"] = out["High"] - out[["Open", "Close"]].max(axis=1)
    out["lower_wick"] = out[["Open", "Close"]].min(axis=1) - out["Low"]

    safe_range = out["range"].replace(0, np.nan)
    out["body_ratio"] = (out["body"] / safe_range).fillna(0.0)
    out["upper_wick_ratio"] = (out["upper_wick"] / safe_range).fillna(0.0)
    out["lower_wick_ratio"] = (out["lower_wick"] / safe_range).fillna(0.0)

    out["direction"] = np.where(out["Close"] > out["Open"], 1, np.where(out["Close"] < out["Open"], -1, 0))
    out["median_range_20"] = out["range"].rolling(20, min_periods=10).median()

    # 1. Displacement Candle (Nến xung lực)
    out["is_displacement"] = (out["body_ratio"] >= 0.70) & (out["range"] >= 1.3 * out["median_range_20"])
    out["bull_displacement"] = out["is_displacement"] & (out["direction"] == 1)
    out["bear_displacement"] = out["is_displacement"] & (out["direction"] == -1)

    # 2. Pin Bar / Rejection Candle (Rút râu từ chối giá)
    out["bull_pinbar"] = (out["body_ratio"] <= 0.35) & (out["lower_wick_ratio"] >= 0.55)
    out["bear_pinbar"] = (out["body_ratio"] <= 0.35) & (out["upper_wick_ratio"] >= 0.55)
    out["is_pinbar"] = out["bull_pinbar"] | out["bear_pinbar"]

    # 3. Indecision / Doji
    out["is_doji"] = out["body_ratio"] <= 0.15

    # 4. Fair Value Gap (FVG 3 nến - đánh dấu tại nến xác nhận t, với nến xung lực ở t-1)
    out["bull_fvg"] = out["Low"] > out["High"].shift(2)
    out["bear_fvg"] = out["High"] < out["Low"].shift(2)
    out["has_fvg"] = out["bull_fvg"] | out["bear_fvg"]

    return out

# Cắt chung cửa sổ 5 năm (2020-08-03 -> 2025-08-01) để so sánh công bằng
START_DATE = "2020-08-03"
END_DATE = "2025-08-01"

pa_data = {}
for name, df in datasets_raw.items():
    sliced = df.loc[START_DATE:END_DATE].copy()
    pa_data[name] = add_price_action_features(sliced)

print("Đã tính đặc trưng Price Action cho giai đoạn:", START_DATE, "->", END_DATE)
for name, d in pa_data.items():
    print(f"  {name:12s}: {len(d):5d} nến")
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 3. So sánh Định lượng "Tính cách" Chứng khoán VN vs Crypto (2020–2025)

Bảng dưới đây đo lường trực tiếp những khác biệt cốt lõi ảnh hưởng đến cách đọc Price Action & SMC trên từng thị trường.
"""
))

cells.append(nbf.v4.new_code_cell(
"""summary_rows = []
for name, d in pa_data.items():
    ann_factor = 250 if not name.startswith("BTC") else (365 if name.endswith("1D") else 365 * 6)
    summary_rows.append({
        "Asset": name,
        "Candles": len(d),
        "Ret Std (%)": round(d["ret_pct"].std(), 2),
        "Ann Vol (%)": round(d["ret_pct"].std() * np.sqrt(ann_factor), 1),
        "Median Range (%)": round(d["range_pct"].median(), 2),
        "P95 Range (%)": round(d["range_pct"].quantile(0.95), 2),
        "|Ret|>=5% (%)": round((d["ret_pct"].abs() >= 5.0).mean() * 100, 2),
        "|Gap|>=0.5% (%)": round((d["gap_pct"].abs() >= 0.5).mean() * 100, 2),
        "Mean BodyRatio": round(d["body_ratio"].mean(), 3),
        "Displacement (%)": round(d["is_displacement"].mean() * 100, 2),
        "PinBar (%)": round(d["is_pinbar"].mean() * 100, 2),
        "FVG 3-candle (%)": round(d["has_fvg"].mean() * 100, 2),
    })

summary_df = pd.DataFrame(summary_rows)
print("=== SO SÁNH TÍNH CÁCH PRICE ACTION: CHỨNG KHOÁN VN vs CRYPTO (2020-2025) ===")
print(summary_df.to_string(index=False))
summary_df.to_csv(OUTPUT_DIR / "step1_market_comparison.csv", index=False)
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 4. Trực quan hóa: So sánh Phân phối & Biểu đồ Nến Price Action

### Biểu đồ 1: Dashboard so sánh "Tính cách" 2 thị trường
Quan sát kỹ 4 góc nhìn:
1. **Phân phối lợi suất ngày:** Cổ phiếu HOSE (`FPT`, `HPG`) bị "chặn tường" ở biên độ trần/sàn **±7%**, trong khi `BTC` có đuôi béo (*fat tail*) kéo dài vượt ±10–15%.
2. **Biên độ nến (`Range %`):** Độ rộng trung bình của 1 cây nến quyết định kích thước Stop-Loss (SL) — nếu dùng chung một mức SL % cho cả 2 thị trường sẽ chắc chắn bị quét SL ở Crypto hoặc SL quá rộng ở VNINDEX.
3. **Opening Gap (`|Gap| >= 0.5%`):** Chứng khoán VN có rất nhiều gap đầu phiên (do khớp lệnh ATO và nghỉ qua đêm/cuối tuần), còn BTC giao dịch 24/7 gần như bằng 0.
4. **Tần suất mẫu hình Price Action/SMC:** So sánh tỷ lệ xuất hiện `Displacement`, `Pin Bar` và `FVG 3 nến`.
"""
))

cells.append(nbf.v4.new_code_cell(
"""plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle("Bước 1: So sánh Tính cách Price Action — Chứng khoán VN vs BTC (2020–2025)",
             fontsize=15, fontweight="bold", y=0.98)

colors = {
    "VNINDEX_1D": "#2563EB",
    "FPT_1D": "#059669",
    "HPG_1D": "#D97706",
    "BTC_1D": "#7C3AED",
    "BTC_4H": "#EC4899",
}

# Panel 1: Phân phối lợi suất ngày (Daily Return Distribution)
ax = axes[0, 0]
for name in ["VNINDEX_1D", "HPG_1D", "BTC_1D"]:
    r = pa_data[name]["ret_pct"].dropna().clip(-15, 15)
    ax.hist(r, bins=60, alpha=0.45, density=True, label=name, color=colors[name])
ax.axvline(7, color="#DC2626", linestyle="--", linewidth=1.2, label="Biên độ ±7% HOSE")
ax.axvline(-7, color="#DC2626", linestyle="--", linewidth=1.2)
ax.set_title("1. Phân phối lợi suất ngày (%) — Tường chặn ±7% HOSE vs Đuôi béo BTC")
ax.set_xlabel("Lợi suất phiên (%) [clip ±15%]")
ax.set_ylabel("Mật độ")
ax.legend(fontsize=9)

# Panel 2: Boxplot biên độ nến (Range %)
ax = axes[0, 1]
assets_order = ["VNINDEX_1D", "FPT_1D", "HPG_1D", "BTC_1D", "BTC_4H"]
box_data = [pa_data[a]["range_pct"].dropna().clip(0, 15) for a in assets_order]
bp = ax.boxplot(box_data, patch_artist=True, showfliers=False)
ax.set_xticklabels(assets_order)
for patch, a in zip(bp["boxes"], assets_order):
    patch.set_facecolor(colors[a])
    patch.set_alpha(0.65)
ax.set_title("2. Biên độ dao động mỗi nến Range % = (High - Low) / Open")
ax.set_ylabel("Range (%)")
ax.tick_params(axis="x", rotation=12)

# Panel 3: Tần suất Opening Gap (|Gap| >= 0.5% và >= 1.0%)
ax = axes[1, 0]
x = np.arange(len(assets_order))
gap_05 = [(pa_data[a]["gap_pct"].abs() >= 0.5).mean() * 100 for a in assets_order]
gap_10 = [(pa_data[a]["gap_pct"].abs() >= 1.0).mean() * 100 for a in assets_order]
w = 0.36
ax.bar(x - w/2, gap_05, width=w, label="|Gap| >= 0.5%", color="#3B82F6")
ax.bar(x + w/2, gap_10, width=w, label="|Gap| >= 1.0%", color="#EF4444")
for i, (v1, v2) in enumerate(zip(gap_05, gap_10)):
    ax.text(i - w/2, v1 + 0.5, f"{v1:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.text(i + w/2, v2 + 0.5, f"{v2:.1f}%", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(assets_order, rotation=12)
ax.set_title("3. Tần suất Gap mở cửa (%) — Đặc sản ATO Chứng khoán VN vs Crypto 24/7")
ax.set_ylabel("% số nến")
ax.legend(fontsize=9)

# Panel 4: Tần suất mẫu nến Price Action / SMC
ax = axes[1, 1]
disp_pct = [pa_data[a]["is_displacement"].mean() * 100 for a in assets_order]
pin_pct = [pa_data[a]["is_pinbar"].mean() * 100 for a in assets_order]
fvg_pct = [pa_data[a]["has_fvg"].mean() * 100 for a in assets_order]
w = 0.25
ax.bar(x - w, disp_pct, width=w, label="Displacement (Xung lực)", color="#10B981")
ax.bar(x, pin_pct, width=w, label="Pin Bar (Rút râu)", color="#F59E0B")
ax.bar(x + w, fvg_pct, width=w, label="FVG 3 nến", color="#6366F1")
ax.set_xticks(x)
ax.set_xticklabels(assets_order, rotation=12)
ax.set_title("4. Tần suất các dấu hiệu Price Action / SMC cơ bản (%)")
ax.set_ylabel("% số nến")
ax.legend(fontsize=9)

plt.tight_layout(rect=[0, 0, 1, 0.95])
chart1_path = OUTPUT_DIR / "01_market_personality_comparison.png"
plt.savefig(chart1_path, dpi=150, bbox_inches="tight")
plt.show()
print("Saved:", chart1_path)
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""### Biểu đồ 2 & 3: Nhận diện trực tiếp Nến Xung lực (Displacement) & Rút râu (Pin Bar) trên `FPT (1D)` và `BTC/USDT (1D)`

Ta phóng to **90 phiên gần nhất** (trong giai đoạn dữ liệu `2025`) để luyện mắt đọc Price Action thực tế:
- **▲ Xanh đậm / ▼ Đỏ đậm:** Nến **Displacement** (thân đặc ≥ 70%, biên độ ≥ 1.3× trung vị — nơi dòng tiền lớn để lại dấu chân).
- **● Xanh lam / ● Cam:** Nến **Pin Bar / Rejection** (rút râu ≥ 55%, thân nhỏ ≤ 35% — dấu hiệu từ chối giá / quét thanh khoản).
"""
))

cells.append(nbf.v4.new_code_cell(
"""def plot_price_action_candles(df_pa: pd.DataFrame, title: str, save_path: Path, n_bars: int = 90):
    sub = df_pa.tail(n_bars).copy()
    offset = sub["range"].median() * 0.45

    bull_disp = np.where(sub["bull_displacement"], sub["Low"] - offset, np.nan)
    bear_disp = np.where(sub["bear_displacement"], sub["High"] + offset, np.nan)
    bull_pin = np.where(sub["bull_pinbar"], sub["Low"] - offset * 1.15, np.nan)
    bear_pin = np.where(sub["bear_pinbar"], sub["High"] + offset * 1.15, np.nan)

    addplots = []
    if not np.isnan(bull_disp).all():
        addplots.append(mpf.make_addplot(bull_disp, type="scatter", markersize=55, marker="^", color="#059669", label="Bull Displacement"))
    if not np.isnan(bear_disp).all():
        addplots.append(mpf.make_addplot(bear_disp, type="scatter", markersize=55, marker="v", color="#DC2626", label="Bear Displacement"))
    if not np.isnan(bull_pin).all():
        addplots.append(mpf.make_addplot(bull_pin, type="scatter", markersize=42, marker="o", color="#2563EB", label="Bull PinBar"))
    if not np.isnan(bear_pin).all():
        addplots.append(mpf.make_addplot(bear_pin, type="scatter", markersize=42, marker="o", color="#D97706", label="Bear PinBar"))

    mc = mpf.make_marketcolors(
        up="#10B981", down="#EF4444",
        edge="inherit", wick="inherit",
        volume={"up": "#6EE7B7", "down": "#FCA5A5"},
    )
    style = mpf.make_mpf_style(
        marketcolors=mc,
        gridstyle=":",
        gridcolor="#E5E7EB",
        facecolor="#FFFFFF",
    )

    fig, axes = mpf.plot(
        sub[["Open", "High", "Low", "Close", "Volume"]],
        type="candle",
        volume=True,
        addplot=addplots,
        style=style,
        figsize=(14, 7.5),
        title=f"\\n{title} (90 nến gần nhất)\\n▲/▼ Displacement (Xung lực)  |  ● Xanh/Cam: Pin Bar (Rút râu từ chối)",
        ylabel="Giá",
        ylabel_lower="Volume",
        returnfig=True,
        tight_layout=True,
    )
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(f"Saved: {save_path} | BullDisp={int(sub['bull_displacement'].sum())}, BearDisp={int(sub['bear_displacement'].sum())}, BullPin={int(sub['bull_pinbar'].sum())}, BearPin={int(sub['bear_pinbar'].sum())}")

plot_price_action_candles(
    pa_data["FPT_1D"],
    "FPT (HOSE - 1D) — Giải phẫu Nến Price Action",
    OUTPUT_DIR / "02_fpt_price_action_chart.png",
    n_bars=90,
)

plot_price_action_candles(
    pa_data["BTC_1D"],
    "BTC/USDT (Binance - 1D) — Giải phẫu Nến Price Action",
    OUTPUT_DIR / "03_btc_price_action_chart.png",
    n_bars=90,
)
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 5. Tổng kết Bước 1 & Cầu nối sang Bước 2 (Market Structure — SMC)

### 3 bài học cốt lõi rút ra từ dữ liệu thực tế:
1. **Không bao giờ tin dữ liệu thô chưa kiểm tra:** File VN30 gốc có tới 251 ngày trùng lặp, còn BTC 4H có timestamp bị `NaN`. Làm sạch dữ liệu là bước sinh tử trước khi code bất kỳ tín hiệu SMC nào.
2. **Chứng khoán VN vs Crypto khác nhau căn bản về cấu trúc vi mô:**
   - Cổ phiếu VN có biên độ ±7% và rất nhiều **Gap mở cửa (ATO)** → nhiều *FVG* trên khung 1D của chứng khoán VN thực chất đến từ **Gap qua đêm**, nên khi áp dụng SMC cần phân biệt Gap mở cửa với FVG sinh ra trong phiên.
   - Crypto giao dịch 24/7, không có Gap mở cửa, nhưng biến động mạnh hơn hẳn và giàu nến **Rút râu (Pin Bar / Sweep)** + **FVG** rõ ràng trên cả khung 1D và 4H.
3. **Nến không đứng một mình:** Một cây *Pin Bar* hay *Displacement* chỉ thực sự có giá trị khi đặt vào đúng **Cấu trúc thị trường (Market Structure)** và **Vùng thanh khoản (Liquidity)**.

👉 **Bước 2 tiếp theo:** Ta sẽ code thuật toán phát hiện **Cấu trúc thị trường theo SMC**:
- Xác định tự động **Swing High / Swing Low** (đỉnh/đáy cấu trúc) không bị *look-ahead bias*.
- Nhận diện **BOS (Break of Structure)** — tiếp diễn xu hướng và **CHoCH (Change of Character)** — đảo chiều cấu trúc.
- Vẽ trực tiếp sơ đồ cấu trúc **BOS / CHoCH** lên biểu đồ `FPT`, `VNINDEX` và `BTC/USDT` (1D & 4H).
"""
))

nb["cells"] = cells

out_nb = Path(__file__).resolve().parent.parent / "notebooks" / "01_ohlcv_price_action_anatomy.ipynb"
out_nb.parent.mkdir(parents=True, exist_ok=True)
with open(out_nb, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Generated notebook:", out_nb)
