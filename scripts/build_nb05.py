"""Generate Notebook 05: Event-Driven SMC Strategy Backtest & Out-of-Sample Validation (VN30 & BTC)."""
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
r"""# Bước 5 (Tổng kết Thực chiến): Backtest Chiến lược SMC Chuẩn Quant — Quản trị Vốn, Phí/Thuế, T+2.5 & Kiểm chứng Out-of-Sample

> **Mục tiêu học tập:**
> Gom toàn bộ 4 bước đã kiểm chứng thành **2 Chiến lược SMC hoàn chỉnh, may đo riêng cho từng thị trường**, chạy trên **Backtest Engine chuẩn Quant **:
> 1. **Kỷ luật Backtest nghiêm ngặt (không tô hồng):**
>    - Tín hiệu đóng cửa ở nến `t` → **khớp lệnh tại giá mở cửa nến `t+1` (`Open[t+1]`)**.
>    - Nếu trong cùng 1 nến cả `SL` và `TP` đều nằm trong `[Low, High]` → **luôn giả định dính `SL` trước** (*conservative fill*).
>    - **Chứng khoán VN:** Chỉ đánh Long, **áp quy tắc T+2.5** (không được bán/cắt lỗ trong 2 phiên đầu `t+1`, `t+2`), **phí + thuế `0.25%`/vòng**, tối đa đòn bẩy `1×` (tiền thịt), rủi ro `1%` vốn/lệnh.
>    - **Crypto (`BTC/USDT`):** Đánh 24/7, **phí + trượt giá `0.10%`/vòng**, rủi ro `1%` vốn/lệnh, giới hạn đòn bẩy tối đa `2×`.
> 2. **Kiểm chứng In-Sample (`2020–2023`) vs Out-of-Sample (`2023–2025`):** Đánh giá độ bền chiến lược chống *overfitting* và so sánh trực tiếp với **Buy & Hold** trên cả lợi nhuận lẫn rủi ro (**Max Drawdown, Sharpe, Calmar, Profit Factor**).
"""
))

cells.append(nbf.v4.new_code_cell(
"""import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 145)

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

def load_vn30_ticker(ticker: str) -> pd.DataFrame:
    p = resolve_data_file(
        f"stock-prices-vn30-index-vietnam-82025/vn30_dataset/{ticker}.csv",
        f"vn30/vn30_dataset/{ticker}.csv",
    )
    raw = pd.read_csv(p)
    df = raw.rename(columns={
        "time": "Date", "open": "Open", "high": "High",
        "low": "Low", "close": "Close", "volume": "Volume",
    })[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date", "Open", "High", "Low", "Close"])
    df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").set_index("Date")
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return df

def load_vnindex_1d() -> pd.DataFrame:
    p = resolve_data_file("vnstockdata/HOSE_DLY_VNINDEX1D.csv", "vnstock/HOSE_DLY_VNINDEX1D.csv")
    raw = pd.read_csv(p)
    df = raw[["time", "open", "high", "low", "close", "Volume"]].rename(
        columns={"time": "Date", "open": "Open", "high": "High", "low": "Low", "close": "Close"}
    ).copy()
    df["Date"] = pd.to_datetime(df["Date"], unit="s", errors="coerce").dt.normalize()
    df = df.dropna(subset=["Date", "Open", "High", "Low", "Close"])
    df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").set_index("Date")
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return df

def load_btc_csv(fname: str) -> pd.DataFrame:
    p = resolve_data_file(f"bitcoin-historical-datasets-2018-2024/{fname}", f"btc/{fname}")
    raw = pd.read_csv(p)
    df = raw[["Open time", "Open", "High", "Low", "Close", "Volume"]].rename(columns={"Open time": "Date"}).copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=True).dt.tz_localize(None)
    df = df.dropna(subset=["Date", "Open", "High", "Low", "Close"])
    df = df.drop_duplicates(subset=["Date"], keep="last").sort_values("Date").set_index("Date")
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return df

# Cửa sổ Backtest 5 năm chuẩn & mốc chia In-Sample / Out-of-Sample
START_DATE = "2020-08-03"
SPLIT_DATE = "2023-08-03"  # IS: 3 năm đầu (2020-08 -> 2023-08) | OOS: 2 năm cuối (2023-08 -> 2025-08)
END_DATE   = "2025-08-01"

# Rổ chính: MỌI mã trong dataset có dữ liệu từ đầu kỳ (không tự tay chọn mã -> tránh Selection Bias)
_vn_dir = resolve_data_file("stock-prices-vn30-index-vietnam-82025/vn30_dataset/FPT.csv", "vn30/vn30_dataset/FPT.csv").parent
_vn_all = {p.stem: load_vn30_ticker(p.stem) for p in sorted(_vn_dir.glob("*.csv"))}
vn_stocks = {t: df.loc[START_DATE:END_DATE].copy() for t, df in _vn_all.items() if df.index.min() <= pd.Timestamp(START_DATE)}
VN_UNIVERSE = list(vn_stocks)
# 10 mã "chọn tay" ở phiên bản cũ: CHỈ giữ lại để minh họa Selection Bias (mục 2b)
HANDPICKED_10 = ["FPT", "HPG", "VCB", "TCB", "MBB", "ACB", "SSI", "MWG", "CTG", "STB"]
vnindex_1d = load_vnindex_1d().loc["2020-01-01":END_DATE].copy()

btc_4h_all = load_btc_csv("btc_4h_data_2018_to_2025.csv")
btc_1h_all = load_btc_csv("btc_1h_data_2018_to_2025.csv")
cnt_day = btc_4h_all["Close"].resample("1D").count()
btc_1d_all = btc_4h_all.resample("1D").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
btc_1d_all = btc_1d_all[cnt_day == 6].dropna()

btc_1d = btc_1d_all.loc["2020-02-01":END_DATE].copy()
btc_4h = btc_4h_all.loc[START_DATE:END_DATE].copy()
btc_1h = btc_1h_all.loc[START_DATE:END_DATE].copy()

print(f"Đã nạp {len(vn_stocks)} cổ phiếu VN30 ({VN_UNIVERSE}), VNINDEX ({len(vnindex_1d)}d), BTC 4H ({len(btc_4h)}), BTC 1H ({len(btc_1h)})")
print(f"Mốc chia IS / OOS: {START_DATE} -> {SPLIT_DATE} (IS) | {SPLIT_DATE} -> {END_DATE} (OOS)")
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 1. Các Hàm Nền tảng SMC Nhân quả & Thước đo Hiệu suất Chuẩn Quant

Ta viết gọn bộ chỉ số đánh giá chuẩn quỹ định lượng:
- **Total Return (%)** & **CAGR (%)** (tăng trưởng kép hàng năm)
- **Max Drawdown (%)** (mức sụt giảm sâu nhất từ đỉnh vốn)
- **WinRate (%)**, **Profit Factor** (`Tổng lời / |Tổng lỗ|`), **Expectancy (R/lệnh)**
- **Sharpe Ratio** (lợi suất điều chỉnh theo độ biến động) & **Calmar Ratio** (`CAGR / |MaxDD|`)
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


def run_smc_core(df: pd.DataFrame, k: int = 5, fvg_atr_mult: float = 0.30, max_poi_age: int = 45):
    \"\"\"Engine SMC nhân quả trả về trạng thái trend, confirmed swing low/high, POI đang hiệu lực và tín hiệu retest POI.\"\"\"
    out = df.copy()
    n = len(out)
    out["atr14"] = compute_atr(out, 14)
    out["ema50"] = out["Close"].ewm(span=50, adjust=False).mean()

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
    last_sl_arr = np.full(n, np.nan)
    last_sh_arr = np.full(n, np.nan)
    bull_poi_touch_sig = np.zeros(n, dtype=bool)
    bull_poi_sl_lvl = np.full(n, np.nan)
    bear_choch_arr = np.zeros(n, dtype=bool)

    pois = []  # {direction, kind, created_idx, created_date, bottom, top, invalid_idx, used}

    for t in range(n):
        # 1. Kiểm tra giá nến t có hồi chạm vùng Bullish POI còn hiệu lực (tạo trước t) và ĐÓNG CỬA giữ trên đáy POI không
        best_poi = None
        for p in reversed(pois):
            if p["invalid_idx"] is None and p["direction"] == "BULL" and p["created_idx"] < t and not p["used"]:
                if lows[t] <= p["top"] and closes[t] >= p["bottom"] and closes[t] >= opens[t] * 0.992:
                    best_poi = p
                    break
        if best_poi is not None and trend == 1:
            bull_poi_touch_sig[t] = True
            bull_poi_sl_lvl[t] = min(best_poi["bottom"], lows[t]) - 0.25 * (atrs[t] if not np.isnan(atrs[t]) else 0.0)
            best_poi["used"] = True

        # 2. Tạo FVG mới tại cuối nến t
        if t >= 2 and not np.isnan(atrs[t]) and atrs[t] > 0:
            if lows[t] > highs[t - 2] and (lows[t] - highs[t - 2]) >= fvg_atr_mult * atrs[t]:
                pois.append({
                    "direction": "BULL", "kind": "FVG", "created_idx": t, "created_date": dates[t],
                    "bottom": float(highs[t - 2]), "top": float(lows[t]), "invalid_idx": None, "used": False,
                })
            if highs[t] < lows[t - 2] and (lows[t - 2] - highs[t]) >= fvg_atr_mult * atrs[t]:
                pois.append({
                    "direction": "BEAR", "kind": "FVG", "created_idx": t, "created_date": dates[t],
                    "bottom": float(highs[t]), "top": float(lows[t - 2]), "invalid_idx": None, "used": False,
                })

        # 3. BOS / CHoCH -> Tạo OB mới tại cuối nến t
        if active_sh is not None and not active_sh["broken"] and closes[t] > active_sh["level"]:
            active_sh["broken"] = True
            trend = 1
            for j in range(t - 1, max(active_sh["pivot_idx"], t - 15) - 1, -1):
                if closes[j] < opens[j]:
                    pois.append({
                        "direction": "BULL", "kind": "OB", "created_idx": t, "created_date": dates[t],
                        "bottom": float(lows[j]), "top": float(highs[j]), "invalid_idx": None, "used": False,
                    })
                    break

        if active_sl is not None and not active_sl["broken"] and closes[t] < active_sl["level"]:
            if trend == 1:
                bear_choch_arr[t] = True
            active_sl["broken"] = True
            trend = -1
            for j in range(t - 1, max(active_sl["pivot_idx"], t - 15) - 1, -1):
                if closes[j] > opens[j]:
                    pois.append({
                        "direction": "BEAR", "kind": "OB", "created_idx": t, "created_date": dates[t],
                        "bottom": float(lows[j]), "top": float(highs[j]), "invalid_idx": None, "used": False,
                    })
                    break

        # 4. Vô hiệu hóa POI đã cũ hoặc bị đóng cửa xuyên thủng
        for p in pois:
            if p["invalid_idx"] is None and p["created_idx"] < t:
                if t - p["created_idx"] > max_poi_age:
                    p["invalid_idx"] = t
                elif p["direction"] == "BULL" and closes[t] < p["bottom"]:
                    p["invalid_idx"] = t
                elif p["direction"] == "BEAR" and closes[t] > p["top"]:
                    p["invalid_idx"] = t

        # 5. Cập nhật Swing xác nhận
        if t in confirm_sh:
            pi = confirm_sh[t]
            active_sh = {"pivot_idx": pi, "level": float(highs[pi]), "broken": False}
            last_sh_lvl = float(highs[pi])
        if t in confirm_sl:
            pi = confirm_sl[t]
            active_sl = {"pivot_idx": pi, "level": float(lows[pi]), "broken": False}
            last_sl_lvl = float(lows[pi])

        trend_arr[t] = trend
        last_sl_arr[t] = last_sl_lvl
        last_sh_arr[t] = last_sh_lvl

    out["smc_trend"] = trend_arr
    out["last_swing_low"] = last_sl_arr
    out["last_swing_high"] = last_sh_arr
    out["bull_poi_entry_sig"] = bull_poi_touch_sig
    out["bull_poi_sl"] = bull_poi_sl_lvl
    out["bear_choch"] = bear_choch_arr

    for p in pois:
        inv_i = p["invalid_idx"]
        p["invalid_date"] = dates[inv_i] if inv_i is not None else dates[-1] + pd.Timedelta(days=10)
    return out, pd.DataFrame(pois)


def compute_performance_metrics(equity_series: pd.Series, trades_df: pd.DataFrame, ann_days: int = 252, name: str = "") -> dict:
    eq = equity_series.dropna()
    if len(eq) < 2:
        return {"Strategy": name}

    # Lấy NAV cuối mỗi ngày CÓ giao dịch (VN: ~250 ngày/năm, BTC: 365). Không chèn cuối tuần/ngày lễ,
    # vì các ngày lợi suất 0% giả đó làm Sharpe của VN bị thấp đi khi vẫn nhân sqrt(252).
    daily_eq = eq.groupby(eq.index.normalize()).last()
    daily_ret = daily_eq.pct_change().dropna()
    total_ret = (eq.iloc[-1] / eq.iloc[0] - 1.0) * 100.0
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 0.01)
    cagr = ((eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0) * 100.0

    roll_max = eq.cummax()
    dd = (eq / roll_max - 1.0) * 100.0
    max_dd = float(dd.min())

    sharpe = (daily_ret.mean() / daily_ret.std() * np.sqrt(ann_days)) if daily_ret.std() > 0 else 0.0
    calmar = cagr / abs(max_dd) if max_dd < 0 else np.nan

    if trades_df is not None and len(trades_df) > 0:
        n_tr = len(trades_df)
        wins = trades_df[trades_df["pnl_net"] > 0]
        losses = trades_df[trades_df["pnl_net"] <= 0]
        wr = len(wins) / n_tr * 100.0
        gross_win = wins["pnl_net"].sum()
        gross_loss = abs(losses["pnl_net"].sum())
        pf = gross_win / gross_loss if gross_loss > 0 else np.inf
        exp_r = trades_df["r_mult"].mean() if "r_mult" in trades_df.columns else np.nan
    else:
        n_tr, wr, pf, exp_r = 0, np.nan, np.nan, np.nan

    return {
        "Strategy": name,
        "Trades": n_tr,
        "WinRate (%)": round(wr, 1) if not np.isnan(wr) else "-",
        "Profit Factor": round(pf, 2) if pf != np.inf and not np.isnan(pf) else "-",
        "Expectancy (R)": round(exp_r, 2) if not np.isnan(exp_r) else "-",
        "Total Ret (%)": round(total_ret, 1),
        "CAGR (%)": round(cagr, 1),
        "MaxDD (%)": round(max_dd, 1),
        "Sharpe": round(sharpe, 2),
        "Calmar": round(calmar, 2) if not np.isnan(calmar) else "-",
    }
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 2. Chiến lược A — Backtest Danh mục Chứng khoán VN (toàn bộ mã VN30 đủ lịch sử, Khung `1D`, Long-only, Quy tắc T+2.5, Phí+Thuế 0.25%)

### Bộ quy tắc (tổng hợp trực tiếp từ Bước 1–4):
- **Bộ lọc Thị trường chung (Market Regime):** Chỉ mở lệnh mới khi **`VNINDEX 1D` có cấu trúc SMC Tăng (`smc_trend == +1`) HOẶC `Close > EMA50`** (nhân quả tại cuối phiên `t`, không nhìn trước ngày `t+1`).
- **Tín hiệu mua trên từng mã VN30:** Cổ phiếu đang ở cấu trúc Tăng (`smc_trend == +1`) **VÀ** nến `t` hồi về chạm **`Bullish OB` / `Bullish FVG` (bao gồm `ATO Gap FVG`)** nhưng đóng cửa giữ vững trên đáy POI.
- **Khớp lệnh:** Mua tại **`Open[t+1]`** (nếu giá mở cửa `t+1` chưa gãy SL và biên SL hợp lệ trong khoảng `2.5% – 9.5%`).
- **Quản trị danh mục:** Vốn khởi điểm `100,000,000 VND`, tối đa **5 vị thế cùng lúc**, mỗi lệnh rủi ro **`1.0%` vốn** (và tối đa `20%` vốn mỗi mã — không dùng margin!).
- **Quy tắc T+2.5:** Lệnh mua ở ngày `entry_i` **chỉ được phép bán từ ngày `entry_i + 2` trở đi**!
- **Rổ cổ phiếu:** tất cả mã trong dataset có dữ liệu từ đầu kỳ, không tự chọn mã. *Hạn chế còn lại:* dataset là danh sách VN30 gần đây, nên vẫn còn **Survivorship Bias** (các mã đã rớt khỏi VN30 không có mặt).
- **So sánh 3 kịch bản chốt lời:**
  1. **Fixed `2R`**
  2. **Fixed `3R`**
  3. **SMC Hybrid (`50% tại 2R → dời SL về hòa vốn + 50% Trailing theo Swing Low 1D / BEAR CHoCH`)**
"""
))

cells.append(nbf.v4.new_code_cell(
"""# Chuẩn bị tín hiệu nhân quả cho VNINDEX & toàn bộ rổ VN30
vni_smc, _ = run_smc_core(vnindex_1d, k=5)
vni_regime = ((vni_smc["smc_trend"] == 1) | (vni_smc["Close"] > vni_smc["ema50"])).reindex(vn_stocks["FPT"].index).ffill().fillna(False)

vn_enriched = {}
for tkr, df in vn_stocks.items():
    en, _ = run_smc_core(df, k=5, fvg_atr_mult=0.25, max_poi_age=40)
    vn_enriched[tkr] = en


def backtest_vn30_portfolio(
    stocks_dict: dict[str, pd.DataFrame],
    regime_series: pd.Series,
    exit_mode: str = "hybrid",   # "2R", "3R", "hybrid"
    risk_pct: float = 0.01,
    max_positions: int = 5,
    max_alloc_pct: float = 0.20,
    fee_rt: float = 0.0025,      # 0.25% khứ hồi (phí mua + phí bán + thuế TNCN 0.1%)
    t_plus_lock: int = 2,        # T+2.5 -> chỉ được bán từ bar entry_i + 2
    start_capital: float = 100_000_000.0,
):
    all_dates = sorted(set().union(*[df.index for df in stocks_dict.values()]))
    date_to_i = {d: i for i, d in enumerate(all_dates)}

    # Chuẩn bị dữ liệu nhanh theo từng mã căn chỉnh trên trục ngày chung
    aligned = {t: df.reindex(all_dates) for t, df in stocks_dict.items()}
    reg = regime_series.reindex(all_dates).ffill().fillna(False).to_numpy()

    cash = start_capital
    positions = {}  # ticker -> dict
    trades = []
    eq_curve = []

    for i, dt in enumerate(all_dates):
        # 1. Xử lý các vị thế đang mở (kiểm tra SL / TP / Trailing nếu đã qua T+2)
        for tkr in list(positions.keys()):
            pos = positions[tkr]
            row = aligned[tkr].iloc[i]
            if pd.isna(row["Open"]):
                continue
            o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
            bars_held = i - pos["entry_i"]

            if bars_held >= t_plus_lock:
                # Kiểm tra SL trước (conservative) — kể cả gap xuống dưới SL lúc mở cửa
                hit_sl = l <= pos["sl"]
                hit_tp = (h >= pos["tp"]) if pos["tp"] is not None else False

                if hit_sl:
                    exit_p = min(o, pos["sl"])  # Nếu gap mở cửa thấp hơn SL, khớp tại giá mở cửa!
                    proceeds = pos["shares"] * exit_p * (1.0 - fee_rt / 2.0)
                    pnl_part = proceeds - pos["cost_basis"]
                    cash += proceeds
                    total_pnl = pos["realized_pnl"] + pnl_part
                    trades.append({
                        "ticker": tkr, "entry_date": pos["entry_date"], "exit_date": dt,
                        "entry_price": pos["entry_price"], "exit_price": exit_p,
                        "pnl_net": total_pnl,
                        "r_mult": total_pnl / pos["init_risk_vnd"],
                        "reason": "SL/Trail" if pos["partial_taken"] else "SL",
                    })
                    del positions[tkr]
                    continue

                if exit_mode in ("2R", "3R") and hit_tp:
                    exit_p = max(o, pos["tp"])
                    proceeds = pos["shares"] * exit_p * (1.0 - fee_rt / 2.0)
                    pnl_net = proceeds - pos["cost_basis"]
                    cash += proceeds
                    trades.append({
                        "ticker": tkr, "entry_date": pos["entry_date"], "exit_date": dt,
                        "entry_price": pos["entry_price"], "exit_price": exit_p,
                        "pnl_net": pnl_net,
                        "r_mult": pnl_net / pos["init_risk_vnd"],
                        "reason": f"TP_{exit_mode}",
                    })
                    del positions[tkr]
                    continue

                if exit_mode == "hybrid":
                    # Chốt 50% ở 2R và dời SL về hòa vốn (Breakeven)
                    if not pos["partial_taken"] and h >= pos["tp_2r"]:
                        exit_p = max(o, pos["tp_2r"])
                        half_shares = pos["shares"] * 0.5
                        half_cost = pos["cost_basis"] * 0.5
                        proceeds = half_shares * exit_p * (1.0 - fee_rt / 2.0)
                        cash += proceeds
                        pos["realized_pnl"] += (proceeds - half_cost)
                        pos["shares"] -= half_shares
                        pos["cost_basis"] -= half_cost
                        pos["partial_taken"] = True
                        pos["sl"] = max(pos["sl"], pos["entry_price"] * 1.003)  # Hòa vốn + bù phí

                    # Nâng Trailing Stop theo Swing Low nhân quả 1D hoặc chốt nếu xuất hiện BEAR_CHOCH (từ phiên trước)
                    prev_row = aligned[tkr].iloc[i - 1]
                    if pos["partial_taken"]:
                        if not pd.isna(prev_row["last_swing_low"]):
                            pos["sl"] = max(pos["sl"], float(prev_row["last_swing_low"]) * 0.995)
                        if bool(prev_row["bear_choch"]):
                            exit_p = o
                            proceeds = pos["shares"] * exit_p * (1.0 - fee_rt / 2.0)
                            pnl_part = proceeds - pos["cost_basis"]
                            cash += proceeds
                            total_pnl = pos["realized_pnl"] + pnl_part
                            trades.append({
                                "ticker": tkr, "entry_date": pos["entry_date"], "exit_date": dt,
                                "entry_price": pos["entry_price"], "exit_price": exit_p,
                                "pnl_net": total_pnl,
                                "r_mult": total_pnl / pos["init_risk_vnd"],
                                "reason": "BEAR_CHOCH",
                            })
                            del positions[tkr]
                            continue

        # 2. Mở lệnh mới tại Open[i] dựa trên tín hiệu đã đóng cửa ở ngày i-1 (Zero Look-Ahead Bias!)
        if i >= 1 and reg[i - 1] and len(positions) < max_positions:
            # Tính tổng NAV hiện tại để định cỡ vị thế 1% rủi ro
            nav_now = cash + sum(
                p["shares"] * float(aligned[t].iloc[i]["Open"])
                for t, p in positions.items()
                if not pd.isna(aligned[t].iloc[i]["Open"])
            )
            for tkr in stocks_dict.keys():
                if len(positions) >= max_positions or tkr in positions:
                    continue
                prev_r = aligned[tkr].iloc[i - 1]
                cur_r = aligned[tkr].iloc[i]
                if pd.isna(cur_r["Open"]) or not bool(prev_r["bull_poi_entry_sig"]):
                    continue

                entry_p = float(cur_r["Open"])
                sl_p = float(prev_r["bull_poi_sl"])
                if pd.isna(sl_p) or entry_p <= sl_p:
                    continue
                sl_dist = (entry_p - sl_p) / entry_p
                if not (0.025 <= sl_dist <= 0.095):
                    continue

                risk_vnd = nav_now * risk_pct
                notional = min(risk_vnd / sl_dist, nav_now * max_alloc_pct, cash * 0.98)
                if notional < nav_now * 0.03:
                    continue

                shares = (notional * (1.0 - fee_rt / 2.0)) / entry_p
                cash -= notional
                risk_unit = entry_p - sl_p
                tp_price = entry_p + (2.0 if exit_mode == "2R" else 3.0) * risk_unit if exit_mode in ("2R", "3R") else None

                positions[tkr] = {
                    "entry_i": i, "entry_date": dt, "entry_price": entry_p,
                    "sl": sl_p, "tp": tp_price, "tp_2r": entry_p + 2.0 * risk_unit,
                    "shares": shares, "cost_basis": notional,
                    "init_risk_vnd": shares * risk_unit,
                    "partial_taken": False, "realized_pnl": 0.0,
                }

        # 3. Ghi nhận NAV cuối ngày i
        mtm = cash
        for tkr, pos in positions.items():
            c_val = aligned[tkr].iloc[i]["Close"]
            if not pd.isna(c_val):
                mtm += pos["shares"] * float(c_val)
            else:
                mtm += pos["cost_basis"]
        eq_curve.append((dt, mtm))

    eq_s = pd.Series([v for _, v in eq_curve], index=[d for d, _ in eq_curve], name=f"VN30_SMC_{exit_mode}")
    return eq_s, pd.DataFrame(trades)

# Chạy cả 3 kịch bản chốt lời + Benchmark (VNINDEX & Equal Weight cùng rổ)
vn_bt = {}
for mode in ["2R", "3R", "hybrid"]:
    vn_bt[mode] = backtest_vn30_portfolio(vn_enriched, vni_regime, exit_mode=mode)

# Benchmarks VN
vni_bh = vnindex_1d.loc[START_DATE:END_DATE, "Close"]
vni_bh = vni_bh / vni_bh.iloc[0] * 100_000_000.0
vn30_eqw_df = pd.concat([df["Close"] / df["Close"].iloc[0] for df in vn_stocks.values()], axis=1).ffill()
vn30_eqw_bh = vn30_eqw_df.mean(axis=1) * 100_000_000.0

vn_summary = [
    compute_performance_metrics(vn_bt["2R"][0], vn_bt["2R"][1], 252, "VN30 SMC (Fixed 2R)"),
    compute_performance_metrics(vn_bt["3R"][0], vn_bt["3R"][1], 252, "VN30 SMC (Fixed 3R)"),
    compute_performance_metrics(vn_bt["hybrid"][0], vn_bt["hybrid"][1], 252, "VN30 SMC (2R Partial + Trail)"),
    compute_performance_metrics(vni_bh, None, 252, "Benchmark: Buy & Hold VNINDEX"),
    compute_performance_metrics(vn30_eqw_bh, None, 252, "Benchmark: Equal Weight cùng rổ"),
]
vn_summary_df = pd.DataFrame(vn_summary)
print("=== KẾT QUẢ BACKTEST CHIẾN LƯỢC A: DANH MỤC VN30 (2020–2025, T+2.5, PHÍ 0.25%) ===")
print(vn_summary_df.to_string(index=False))
vn_summary_df.to_csv(OUTPUT_DIR / "step5_vn30_backtest_summary.csv", index=False)
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 2b. Bài học Selection Bias — Cùng một luật, chỉ đổi danh sách cổ phiếu

Nếu ta tự chọn 10 mã "quen thuộc" (thường là những mã đã tăng tốt), backtest sẽ đẹp lên **mà luật giao dịch không hề tốt hơn**. Bảng dưới giữ nguyên luật Hybrid, chỉ thay rổ:
- **10 mã chọn tay** vs **toàn bộ rổ** vs **các mã không được chọn**.
- **Xáo trộn thứ tự ưu tiên mã 20 lần:** khi nhiều mã cùng có tín hiệu mà chỉ còn ít chỗ trống, thứ tự duyệt quyết định mã nào được mua. Nếu kết quả dao động mạnh thì một phần thành tích chỉ là may rủi.
"""
))

cells.append(nbf.v4.new_code_cell(
"""def run_subset(tickers):
    return backtest_vn30_portfolio({t: vn_enriched[t] for t in tickers}, vni_regime, exit_mode="hybrid")

not_picked = [t for t in VN_UNIVERSE if t not in HANDPICKED_10]
bias_rows = [
    compute_performance_metrics(*run_subset(HANDPICKED_10), 252, "10 mã chọn tay"),
    compute_performance_metrics(*run_subset(VN_UNIVERSE), 252, f"Toàn bộ rổ ({len(VN_UNIVERSE)} mã)"),
    compute_performance_metrics(*run_subset(not_picked), 252, f"Các mã không được chọn ({len(not_picked)} mã)"),
]
bias_df = pd.DataFrame(bias_rows).rename(columns={"Strategy": "Universe"})
print("=== SELECTION BIAS: CÙNG LUẬT HYBRID, KHÁC RỔ CỔ PHIẾU ===")
print(bias_df.to_string(index=False))
bias_df.to_csv(OUTPUT_DIR / "step5_vn30_selection_bias.csv", index=False)

rng = np.random.default_rng(42)
order_rets = []
for _ in range(20):
    eq_o, _tr = run_subset(list(rng.permutation(VN_UNIVERSE)))
    order_rets.append((eq_o.iloc[-1] / eq_o.iloc[0] - 1.0) * 100.0)
print(f"\\nTổng lời khi xáo trộn thứ tự ưu tiên 20 lần: min {min(order_rets):.1f}% | trung vị {np.median(order_rets):.1f}% | max {max(order_rets):.1f}%")
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 3. Chiến lược B — Backtest Top-Down MTF SMC cho Crypto (`BTC/USDT`: `1D → 4H` & `1D → 1H`, Phí + Trượt giá 0.10%)

### Bộ quy tắc (kế thừa trực tiếp phát hiện Bước 4):
- **Khung lớn (`1D` nhân quả — ngày $D-1$):** Khóa hướng xu hướng `htf_trend` và danh sách vùng `HTF OB/FVG 1D` đang hiệu lực.
- **Khung nhỏ (`4H` hoặc `1H`):** Khi giá vừa chạm vào `HTF POI 1D` (trong cửa sổ `lookback` nến gần nhất) **VÀ** khung nhỏ xuất hiện tín hiệu xác nhận **`LTF BULL_CHOCH / BULL_BOS / SSL_SWEEP`** (với chiều Long) hoặc **`LTF BEAR_CHOCH / BEAR_BOS / BSL_SWEEP`** (với chiều Short).
- **Khớp lệnh:** Vào lệnh tại **`Open[t+1]`** và **kiểm tra SL ngay từ chính nến vào lệnh**; đặt SL dưới đáy Swing `LTF` gần nhất (`- 0.20 × ATR_LTF` buffer chống quét râu), giới hạn SL trong `[0.8%, 5.5%]`.
- **Quản trị vốn:** Rủi ro **`1.0%` vốn/lệnh**, tối đa **1 vị thế cùng lúc**, giới hạn đòn bẩy tối đa **`2.0×`**, phí + trượt giá **`0.10%`/vòng**.
"""
))

cells.append(nbf.v4.new_code_cell(
"""def prepare_btc_mtf_signals(df_1d: pd.DataFrame, df_ltf: pd.DataFrame, poi_lookback: int = 16, k_ltf: int = 3):
    htf_df, htf_pois = run_smc_core(df_1d, k=5, fvg_atr_mult=0.35, max_poi_age=45)
    htf_state = htf_df[["smc_trend"]].rename(columns={"smc_trend": "htf_trend"}).copy()
    htf_state["htf_day"] = htf_state.index.normalize()
    htf_state = htf_state.reset_index(drop=True)

    ltf = df_ltf.copy()
    ltf["ltf_day"] = ltf.index.normalize()
    ltf["atr14"] = compute_atr(ltf, 14)

    m = pd.merge_asof(
        ltf.reset_index().sort_values("Date"),
        htf_state.sort_values("htf_day"),
        left_on="ltf_day", right_on="htf_day",
        direction="backward", allow_exact_matches=False,
    ).set_index("Date")

    n = len(m)
    highs, lows, closes = m["High"].to_numpy(), m["Low"].to_numpy(), m["Close"].to_numpy()
    atrs = m["atr14"].fillna(0.0).to_numpy()
    htf_days = m["htf_day"].to_numpy()
    htf_trends = m["htf_trend"].fillna(0).astype(int).to_numpy()

    in_bull = np.zeros(n, dtype=bool)
    in_bear = np.zeros(n, dtype=bool)
    for _, p in htf_pois.iterrows():
        c_d, inv_d = np.datetime64(p["created_date"]), np.datetime64(p["invalid_date"])
        mask = (htf_days >= c_d) & (htf_days < inv_d) & (lows <= p["top"]) & (highs >= p["bottom"])
        if p["direction"] == "BULL":
            in_bull |= mask
        else:
            in_bear |= mask

    rec_bull = pd.Series(in_bull, index=m.index).rolling(poi_lookback, min_periods=1).max().astype(bool).to_numpy()
    rec_bear = pd.Series(in_bear, index=m.index).rolling(poi_lookback, min_periods=1).max().astype(bool).to_numpy()

    # Swing LTF nhân quả
    is_sh = np.zeros(n, dtype=bool)
    is_sl = np.zeros(n, dtype=bool)
    for i in range(k_ltf, n - k_ltf):
        wh = highs[i - k_ltf : i + k_ltf + 1]
        wl = lows[i - k_ltf : i + k_ltf + 1]
        if highs[i] == wh.max() and highs[i] > highs[i + 1 : i + k_ltf + 1].max() and highs[i] >= highs[i - k_ltf : i].max():
            is_sh[i] = True
        if lows[i] == wl.min() and lows[i] < lows[i + 1 : i + k_ltf + 1].min() and lows[i] <= lows[i - k_ltf : i].min():
            is_sl[i] = True

    c_sh = {i + k_ltf: i for i in range(n) if is_sh[i] and i + k_ltf < n}
    c_sl = {i + k_ltf: i for i in range(n) if is_sl[i] and i + k_ltf < n}

    ltf_trend = 0
    act_sh, act_sl = None, None
    last_sl, last_sh = np.nan, np.nan

    sig_side = np.zeros(n, dtype=int)   # +1 LONG, -1 SHORT
    sig_sl = np.full(n, np.nan)
    ltf_sw_low = np.full(n, np.nan)
    ltf_sw_high = np.full(n, np.nan)

    for t in range(n):
        long_trig, short_trig = False, False
        if act_sh is not None and not act_sh["broken"]:
            if closes[t] > act_sh["level"]:
                long_trig = True
                act_sh["broken"] = True
                ltf_trend = 1
            elif highs[t] > act_sh["level"] and closes[t] <= act_sh["level"] and not act_sh["swept"]:
                short_trig = True
                act_sh["swept"] = True

        if act_sl is not None and not act_sl["broken"]:
            if closes[t] < act_sl["level"]:
                short_trig = True
                act_sl["broken"] = True
                ltf_trend = -1
            elif lows[t] < act_sl["level"] and closes[t] >= act_sl["level"] and not act_sl["swept"]:
                long_trig = True
                act_sl["swept"] = True

        if long_trig and htf_trends[t] == 1 and rec_bull[t]:
            ref_l = min(last_sl, lows[max(0, t - k_ltf) : t + 1].min()) if not np.isnan(last_sl) else lows[max(0, t - k_ltf) : t + 1].min()
            sig_side[t] = 1
            sig_sl[t] = ref_l - 0.20 * atrs[t]
        elif short_trig and htf_trends[t] == -1 and rec_bear[t]:
            ref_h = max(last_sh, highs[max(0, t - k_ltf) : t + 1].max()) if not np.isnan(last_sh) else highs[max(0, t - k_ltf) : t + 1].max()
            sig_side[t] = -1
            sig_sl[t] = ref_h + 0.20 * atrs[t]

        if t in c_sh:
            pi = c_sh[t]
            act_sh = {"level": float(highs[pi]), "broken": False, "swept": False}
            last_sh = float(highs[pi])
        if t in c_sl:
            pi = c_sl[t]
            act_sl = {"level": float(lows[pi]), "broken": False, "swept": False}
            last_sl = float(lows[pi])

        ltf_sw_low[t] = last_sl
        ltf_sw_high[t] = last_sh

    m["sig_side"] = sig_side
    m["sig_sl"] = sig_sl
    m["ltf_sw_low"] = ltf_sw_low
    m["ltf_sw_high"] = ltf_sw_high
    return m


def backtest_btc_mtf(
    df_sig: pd.DataFrame,
    allow_short: bool = False,
    exit_mode: str = "3R",     # "2R", "3R", "hybrid"
    risk_pct: float = 0.01,
    max_leverage: float = 2.0,
    fee_rt: float = 0.0010,    # 0.10% khứ hồi (taker + slippage)
    min_sl_pct: float = 0.008,
    max_sl_pct: float = 0.055,
    start_capital: float = 10_000.0,
):
    opens = df_sig["Open"].to_numpy()
    highs = df_sig["High"].to_numpy()
    lows = df_sig["Low"].to_numpy()
    closes = df_sig["Close"].to_numpy()
    sides = df_sig["sig_side"].to_numpy()
    sls = df_sig["sig_sl"].to_numpy()
    sw_l = df_sig["ltf_sw_low"].to_numpy()
    sw_h = df_sig["ltf_sw_high"].to_numpy()
    dates = df_sig.index
    n = len(df_sig)

    equity = start_capital
    pos = None
    trades = []
    eq_arr = np.full(n, start_capital, dtype=float)

    for i in range(n):
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]

        # 1. Quản lý vị thế đang mở
        if pos is not None:
            is_long = pos["side"] == 1
            hit_sl = (l <= pos["sl"]) if is_long else (h >= pos["sl"])
            hit_tp = False
            if pos["tp"] is not None:
                hit_tp = (h >= pos["tp"]) if is_long else (l <= pos["tp"])

            if hit_sl:
                exit_p = (min(o, pos["sl"]) if is_long else max(o, pos["sl"]))
                ret_gross = ((exit_p - pos["entry_p"]) / pos["entry_p"]) * pos["side"]
                pnl_part = pos["notional"] * (ret_gross - fee_rt)
                total_pnl = pos["realized_pnl"] + pnl_part
                equity += pnl_part
                trades.append({
                    "side": "LONG" if is_long else "SHORT",
                    "entry_date": pos["entry_date"], "exit_date": dates[i],
                    "entry_price": pos["entry_p"], "exit_price": exit_p,
                    "pnl_net": total_pnl, "r_mult": total_pnl / pos["init_risk_usd"],
                    "reason": "Trail/BE" if pos["partial_taken"] else "SL",
                })
                pos = None
            elif exit_mode in ("2R", "3R") and hit_tp:
                exit_p = (max(o, pos["tp"]) if is_long else min(o, pos["tp"]))
                ret_gross = ((exit_p - pos["entry_p"]) / pos["entry_p"]) * pos["side"]
                pnl_net = pos["notional"] * (ret_gross - fee_rt)
                equity += pnl_net
                trades.append({
                    "side": "LONG" if is_long else "SHORT",
                    "entry_date": pos["entry_date"], "exit_date": dates[i],
                    "entry_price": pos["entry_p"], "exit_price": exit_p,
                    "pnl_net": pnl_net, "r_mult": pnl_net / pos["init_risk_usd"],
                    "reason": f"TP_{exit_mode}",
                })
                pos = None
            elif exit_mode == "hybrid":
                hit_2r = (h >= pos["tp_2r"]) if is_long else (l <= pos["tp_2r"])
                if not pos["partial_taken"] and hit_2r:
                    exit_p = max(o, pos["tp_2r"]) if is_long else min(o, pos["tp_2r"])
                    half_not = pos["notional"] * 0.5
                    ret_gross = ((exit_p - pos["entry_p"]) / pos["entry_p"]) * pos["side"]
                    pnl_half = half_not * (ret_gross - fee_rt)
                    equity += pnl_half
                    pos["realized_pnl"] += pnl_half
                    pos["notional"] -= half_not
                    pos["partial_taken"] = True
                    pos["sl"] = pos["entry_p"] * (1.0012 if is_long else 0.9988)
                if pos["partial_taken"] and i >= 1:
                    if is_long and not np.isnan(sw_l[i - 1]):
                        pos["sl"] = max(pos["sl"], sw_l[i - 1] * 0.998)
                    elif (not is_long) and not np.isnan(sw_h[i - 1]):
                        pos["sl"] = min(pos["sl"], sw_h[i - 1] * 1.002)

        # 2. Mở lệnh mới tại Open[i] từ tín hiệu đóng cửa ở nến i-1
        if pos is None and i >= 1 and sides[i - 1] != 0:
            sd = int(sides[i - 1])
            if sd == 1 or (sd == -1 and allow_short):
                sl_p = float(sls[i - 1])
                entry_p = o
                sl_dist = ((entry_p - sl_p) / entry_p) if sd == 1 else ((sl_p - entry_p) / entry_p)
                if min_sl_pct <= sl_dist <= max_sl_pct:
                    risk_usd = equity * risk_pct
                    notional = min(risk_usd / sl_dist, equity * max_leverage)
                    actual_risk = notional * sl_dist
                    risk_unit = abs(entry_p - sl_p)
                    rr = 2.0 if exit_mode == "2R" else 3.0
                    tp_p = (entry_p + rr * risk_unit * sd) if exit_mode in ("2R", "3R") else None
                    pos = {
                        "side": sd, "entry_date": dates[i], "entry_p": entry_p,
                        "sl": sl_p, "tp": tp_p, "tp_2r": entry_p + 2.0 * risk_unit * sd,
                        "notional": notional, "init_risk_usd": actual_risk,
                        "partial_taken": False, "realized_pnl": 0.0,
                    }

            # 2b. SL có thể bị quét NGAY trên nến vào lệnh (lệnh mở ở Open[i], Low/High[i] xảy ra sau đó)
            if pos is not None and ((l <= pos["sl"]) if pos["side"] == 1 else (h >= pos["sl"])):
                ret_gross = ((pos["sl"] - pos["entry_p"]) / pos["entry_p"]) * pos["side"]
                pnl_net = pos["notional"] * (ret_gross - fee_rt)
                equity += pnl_net
                trades.append({
                    "side": "LONG" if pos["side"] == 1 else "SHORT",
                    "entry_date": pos["entry_date"], "exit_date": dates[i],
                    "entry_price": pos["entry_p"], "exit_price": pos["sl"],
                    "pnl_net": pnl_net, "r_mult": pnl_net / pos["init_risk_usd"],
                    "reason": "SL_entry_bar",
                })
                pos = None

        # 3. Mark-to-market equity cuối nến i
        if pos is not None:
            unr = pos["notional"] * (((c - pos["entry_p"]) / pos["entry_p"]) * pos["side"])
            eq_arr[i] = equity + unr
        else:
            eq_arr[i] = equity

    return pd.Series(eq_arr, index=dates), pd.DataFrame(trades)

print("Đang chuẩn bị tín hiệu MTF cho BTC (1D -> 4H) và BTC (1D -> 1H)...")
btc_4h_sig = prepare_btc_mtf_signals(btc_1d, btc_4h, poi_lookback=10, k_ltf=3)
btc_1h_sig = prepare_btc_mtf_signals(btc_1d, btc_1h, poi_lookback=20, k_ltf=3)

btc_configs = [
    ("BTC 1D->4H Long (2R)",        btc_4h_sig, False, "2R"),
    ("BTC 1D->4H Long (3R)",        btc_4h_sig, False, "3R"),
    ("BTC 1D->4H Long (Hybrid)",    btc_4h_sig, False, "hybrid"),
    ("BTC 1D->1H Long (2R)",        btc_1h_sig, False, "2R"),
    ("BTC 1D->1H Long (3R)",        btc_1h_sig, False, "3R"),
    ("BTC 1D->1H Long (Hybrid)",    btc_1h_sig, False, "hybrid"),
    ("BTC 1D->1H Long+Short (3R)",  btc_1h_sig, True,  "3R"),
]

btc_bt = {}
btc_rows = []
for lbl, sig_df, allow_s, emode in btc_configs:
    eq_s, tr_df = backtest_btc_mtf(sig_df, allow_short=allow_s, exit_mode=emode)
    btc_bt[lbl] = (eq_s, tr_df)
    btc_rows.append(compute_performance_metrics(eq_s, tr_df, 365, lbl))

btc_bh = btc_1d.loc[START_DATE:END_DATE, "Close"]
btc_bh = btc_bh / btc_bh.iloc[0] * 10_000.0
btc_rows.append(compute_performance_metrics(btc_bh, None, 365, "Benchmark: Buy & Hold BTC"))

btc_summary_df = pd.DataFrame(btc_rows)
print("\\n=== KẾT QUẢ BACKTEST CHIẾN LƯỢC B: BTC TOP-DOWN MTF SMC (2020–2025, PHÍ+TRƯỢT 0.10%) ===")
print(btc_summary_df.to_string(index=False))
btc_summary_df.to_csv(OUTPUT_DIR / "step5_btc_backtest_summary.csv", index=False)
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 4. Kiểm chứng Chống Overfitting: In-Sample (`2020–2023`) vs Out-of-Sample (`2023–2025`)

Một chiến lược chỉ đáng tin khi **vẫn giữ được lợi thế trong 2 năm Out-of-Sample (`2023-08` → `2025-08`)**.

**Quy tắc chọn:** biến thể đại diện được chọn **chỉ theo Sharpe In-Sample**, rồi mới xem kết quả Out-of-Sample. Nếu chọn theo Sharpe cả giai đoạn thì OOS đã bị "nhìn trộm".

**Hạn chế cần nhớ:** ý tưởng luật ở Bước 1–4 được rút ra từ dữ liệu trọn 5 năm, nên OOS ở đây vẫn **chưa hoàn toàn độc lập**. Kiểm chứng sạch nhất là chạy tiếp trên dữ liệu sau `2025-08`.
"""
))

cells.append(nbf.v4.new_code_cell(
"""def eval_is_oos(eq_s: pd.Series, tr_df: pd.DataFrame, ann_days: int, label: str) -> list[dict]:
    out = []
    split = pd.Timestamp(SPLIT_DATE)
    for period_name, is_part in [("In-Sample (2020-2023)", True), ("Out-of-Sample (2023-2025)", False)]:
        eq_sub = eq_s[eq_s.index < split] if is_part else eq_s[eq_s.index >= split]
        tr_sub = tr_df[(tr_df["exit_date"] < split) == is_part] if tr_df is not None and len(tr_df) else tr_df
        m = compute_performance_metrics(eq_sub, tr_sub, ann_days, f"{label} | {period_name}")
        m["Period"] = period_name
        m["Model"] = label
        out.append(m)
    return out

# Chọn đại diện của từng thị trường CHỈ bằng Sharpe In-Sample (không nhìn OOS)
def is_sharpe(bt, ann_days):
    return eval_is_oos(bt[0], bt[1], ann_days, "")[0]["Sharpe"]

best_vn_mode = max(["2R", "3R", "hybrid"], key=lambda m: is_sharpe(vn_bt[m], 252))
best_btc_lbl = max([c[0] for c in btc_configs], key=lambda k: is_sharpe(btc_bt[k], 365))

print(f"Best VN30 variant by In-Sample Sharpe: VN30 SMC ({best_vn_mode})")
print(f"Best BTC  variant by In-Sample Sharpe: {best_btc_lbl}")

isoos_rows = []
isoos_rows.extend(eval_is_oos(vn_bt[best_vn_mode][0], vn_bt[best_vn_mode][1], 252, f"VN30 SMC ({best_vn_mode})"))
isoos_rows.extend(eval_is_oos(btc_bt[best_btc_lbl][0], btc_bt[best_btc_lbl][1], 365, best_btc_lbl))
# Thêm các biến thể BTC 4H khác để đối chiếu
CMP_LBLS = [l for l in ["BTC 1D->4H Long (Hybrid)", "BTC 1D->4H Long (3R)"] if l != best_btc_lbl]
for lbl in CMP_LBLS:
    isoos_rows.extend(eval_is_oos(*btc_bt[lbl], 365, lbl))
isoos_rows.extend(eval_is_oos(vni_bh, None, 252, "Benchmark: VNINDEX"))
isoos_rows.extend(eval_is_oos(btc_bh, None, 365, "Benchmark: BTC"))

isoos_df = pd.DataFrame(isoos_rows)[["Model", "Period", "Trades", "WinRate (%)", "Profit Factor", "Expectancy (R)", "Total Ret (%)", "MaxDD (%)", "Sharpe"]]
print("\\n=== KIỂM CHỨNG IN-SAMPLE vs OUT-OF-SAMPLE ===")
print(isoos_df.to_string(index=False))
isoos_df.to_csv(OUTPUT_DIR / "step5_is_oos_validation.csv", index=False)
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 5. Trực quan hóa Báo cáo Quỹ Định lượng (4 Biểu đồ Tổng kết)"""
))

cells.append(nbf.v4.new_code_cell(
"""plt.style.use("seaborn-v0_8-whitegrid")
split_ts = pd.Timestamp(SPLIT_DATE)

# --- Biểu đồ 1: Equity Curve & Drawdown — VN30 SMC Portfolio vs Benchmarks ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8.5), sharex=True, gridspec_kw={"height_ratios": [2.6, 1.0], "hspace": 0.08})
vn_curves = [
    ("VN30 SMC (Fixed 2R)", vn_bt["2R"][0], "#2563EB", 1.7, "-"),
    ("VN30 SMC (Fixed 3R)", vn_bt["3R"][0], "#7C3AED", 1.7, "-"),
    ("VN30 SMC (2R Partial + Trail)", vn_bt["hybrid"][0], "#059669", 2.3, "-"),
    ("Buy & Hold VNINDEX", vni_bh, "#6B7280", 1.5, "--"),
    ("Equal Weight B&H cùng rổ", vn30_eqw_bh, "#D97706", 1.5, ":"),
]
for lbl, eq, col, lw, ls in vn_curves:
    norm_eq = (eq / eq.iloc[0] - 1.0) * 100.0
    ax1.plot(norm_eq.index, norm_eq.values, label=lbl, color=col, lw=lw, ls=ls)
    dd = (eq / eq.cummax() - 1.0) * 100.0
    if lbl in ("VN30 SMC (2R Partial + Trail)", "VN30 SMC (Fixed 3R)", "Buy & Hold VNINDEX"):
        ax2.plot(dd.index, dd.values, label=lbl, color=col, lw=1.4, ls=ls)
        if "Trail" in lbl:
            ax2.fill_between(dd.index, dd.values, 0, color=col, alpha=0.14)

ax1.axvline(split_ts, color="#DC2626", ls="--", lw=1.3)
ax2.axvline(split_ts, color="#DC2626", ls="--", lw=1.3)
ax1.text(split_ts, ax1.get_ylim()[1] * 0.92, "  ← In-Sample | Out-of-Sample →", color="#DC2626", fontsize=9.5, fontweight="bold")
ax1.set_title(f"Chiến lược A: Danh mục VN30 SMC ({len(VN_UNIVERSE)} mã, Long-only, T+2.5, Phí+Thuế 0.25%, 1% Risk/lệnh)", fontsize=13.5, fontweight="bold")
ax1.set_ylabel("Lợi nhuận tích lũy (%)")
ax1.legend(loc="upper left", fontsize=9)
ax2.set_ylabel("Drawdown (%)")
ax2.legend(loc="lower left", fontsize=8.5)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "16_backtest_vn30_equity_dd.png", dpi=150, bbox_inches="tight")
plt.show()

# --- Biểu đồ 2: Equity Curve & Drawdown — BTC Top-Down MTF SMC vs Buy & Hold ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8.5), sharex=True, gridspec_kw={"height_ratios": [2.6, 1.0], "hspace": 0.08})
btc_plot_list = [
    ("BTC 1D->4H Long (Hybrid)", "#059669", 2.4, "-"),
    ("BTC 1D->4H Long (3R)", "#D97706", 1.8, "-"),
    ("BTC 1D->1H Long (3R)", "#2563EB", 1.7, "-"),
    ("BTC 1D->1H Long+Short (3R)", "#7C3AED", 1.6, "-"),
]
for lbl, col, lw, ls in btc_plot_list:
    eq = btc_bt[lbl][0].resample("1D").last().ffill()
    norm_eq = (eq / eq.iloc[0] - 1.0) * 100.0
    ax1.plot(norm_eq.index, norm_eq.values, label=lbl, color=col, lw=lw, ls=ls)
    dd = (eq / eq.cummax() - 1.0) * 100.0
    if lbl in (best_btc_lbl, "BTC 1D->1H Long (3R)"):
        ax2.plot(dd.index, dd.values, label=lbl, color=col, lw=1.4)
        if lbl == best_btc_lbl:
            ax2.fill_between(dd.index, dd.values, 0, color=col, alpha=0.14)

# Vẽ Buy & Hold BTC trên trục Drawdown để thấy rõ MaxDD -76.6% của B&H
bh_dd = (btc_bh / btc_bh.cummax() - 1.0) * 100.0
ax2.plot(bh_dd.index, bh_dd.values, label=f"Buy & Hold BTC (MaxDD {bh_dd.min():.1f}%)", color="#6B7280", lw=1.3, ls="--")

ax1.axvline(split_ts, color="#DC2626", ls="--", lw=1.3)
ax2.axvline(split_ts, color="#DC2626", ls="--", lw=1.3)
ax1.text(split_ts, ax1.get_ylim()[1] * 0.90, "  ← In-Sample | Out-of-Sample →", color="#DC2626", fontsize=9.5, fontweight="bold")
ax1.set_title("Chiến lược B: BTC/USDT Top-Down MTF SMC (1D POI → 4H/1H Confirmation, 1% Risk/lệnh, Phí+Trượt 0.10%)", fontsize=13.5, fontweight="bold")
ax1.set_ylabel("Lợi nhuận tích lũy SMC (%)")
ax1.legend(loc="upper left", fontsize=9)
ax2.set_ylabel("Drawdown (%)")
ax2.legend(loc="lower left", fontsize=8.5)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "17_backtest_btc_mtf_equity_dd.png", dpi=150, bbox_inches="tight")
plt.show()

# --- Biểu đồ 3: Phân phối R-Multiple & So sánh IS vs OOS ---
fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))
fig.suptitle("Bước 5: Giải phẫu Phân phối Lệnh (R-Multiple) & Kiểm chứng Độ bền In-Sample vs Out-of-Sample", fontsize=14, fontweight="bold", y=1.02)

# Panel 1: R-Multiple VN30 Best
tr_vn = vn_bt[best_vn_mode][1]
ax = axes[0]
if len(tr_vn):
    true_exp_v = tr_vn["r_mult"].mean()
    r_v = tr_vn["r_mult"].clip(-2.5, 6.0)
    ax.hist(r_v, bins=25, color="#059669", alpha=0.75, edgecolor="white")
    ax.axvline(0, color="#374151", lw=1.2)
    ax.axvline(true_exp_v, color="#DC2626", ls="--", lw=1.5, label=f"Expectancy thật = {true_exp_v:+.2f}R")
    ax.legend(fontsize=9)
ax.set_title(f"1. Phân phối R-Multiple: VN30 SMC ({best_vn_mode})\\n({len(tr_vn)} lệnh | clip hiển thị ở +6R)")
ax.set_xlabel("Lãi / Lỗ theo đơn vị R")
ax.set_ylabel("Số lệnh")

# Panel 2: R-Multiple BTC Best
tr_btc = btc_bt[best_btc_lbl][1]
ax = axes[1]
if len(tr_btc):
    true_exp_b = tr_btc["r_mult"].mean()
    r_b = tr_btc["r_mult"].clip(-2.5, 6.0)
    ax.hist(r_b, bins=25, color="#2563EB", alpha=0.75, edgecolor="white")
    ax.axvline(0, color="#374151", lw=1.2)
    ax.axvline(true_exp_b, color="#DC2626", ls="--", lw=1.5, label=f"Expectancy thật = {true_exp_b:+.2f}R")
    ax.legend(fontsize=9)
ax.set_title(f"2. Phân phối R-Multiple: {best_btc_lbl}\\n({len(tr_btc)} lệnh | clip hiển thị ở +6R)")
ax.set_xlabel("Lãi / Lỗ theo đơn vị R")

# Panel 3: So sánh Sharpe Ratio In-Sample vs Out-of-Sample
ax = axes[2]
models_cmp = [f"VN30 SMC ({best_vn_mode})", best_btc_lbl] + CMP_LBLS
xm = np.arange(len(models_cmp))
piv_sh = isoos_df.pivot(index="Model", columns="Period", values="Sharpe").reindex(models_cmp)
is_sh = piv_sh["In-Sample (2020-2023)"].fillna(0).to_numpy()
oos_sh = piv_sh["Out-of-Sample (2023-2025)"].fillna(0).to_numpy()
w = 0.35
ax.bar(xm - w/2, is_sh, width=w, color="#6366F1", label="In-Sample (2020–2023)")
ax.bar(xm + w/2, oos_sh, width=w, color="#10B981", label="Out-of-Sample (2023–2025)")
ax.axhline(0, color="#374151", lw=1.0)
for i, (a, b) in enumerate(zip(is_sh, oos_sh)):
    ax.text(i - w/2, a + (0.04 if a >= 0 else -0.10), f"{a:.2f}", ha="center", fontsize=8.5)
    ax.text(i + w/2, b + (0.04 if b >= 0 else -0.10), f"{b:.2f}", ha="center", fontsize=8.5, fontweight="bold")
ax.set_xticks(xm)
ax.set_xticklabels([m.replace(" Long", "\\n") for m in models_cmp], fontsize=8)
ax.set_title("3. Kiểm chứng Chống Overfitting: Sharpe IS vs OOS")
ax.set_ylabel("Sharpe Ratio")
ax.legend(fontsize=8.5)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "18_backtest_trade_distribution.png", dpi=150, bbox_inches="tight")
plt.show()

# --- Biểu đồ 4: Monthly Returns Heatmap cho cả 2 chiến lược tiêu biểu ---
def plot_monthly_heatmap(ax, eq_s: pd.Series, title: str):
    try:
        m_eq = eq_s.resample("ME").last().ffill()
    except ValueError:
        m_eq = eq_s.resample("M").last().ffill()
    m_ret = m_eq.pct_change() * 100.0
    # Tháng đầu tiên so với vốn ban đầu
    m_ret.iloc[0] = (m_eq.iloc[0] / eq_s.iloc[0] - 1.0) * 100.0
    tbl = pd.DataFrame({"Year": m_ret.index.year, "Month": m_ret.index.month, "Ret": m_ret.values})
    piv = tbl.pivot(index="Year", columns="Month", values="Ret").reindex(columns=range(1, 13))
    piv["YTD"] = (1.0 + piv.fillna(0.0) / 100.0).prod(axis=1) * 100.0 - 100.0

    vals = piv.to_numpy()
    vmax = max(8.0, np.nanpercentile(np.abs(vals[:, :12]), 95))
    im = ax.imshow(vals, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(13))
    ax.set_xticklabels([f"T{m}" for m in range(1, 13)] + ["Cả năm"], fontsize=9)
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index, fontsize=9.5, fontweight="bold")
    for r in range(vals.shape[0]):
        for c in range(vals.shape[1]):
            v = vals[r, c]
            if not np.isnan(v):
                txt_col = "white" if abs(v) > vmax * 0.65 else "#111827"
                ax.text(c, r, f"{v:+.1f}%", ha="center", va="center", fontsize=8,
                        fontweight="bold" if c == 12 else "normal", color=txt_col)
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.grid(False)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 7.6), gridspec_kw={"hspace": 0.35})
plot_monthly_heatmap(ax1, vn_bt[best_vn_mode][0], f"Bảng Nhiệt Lợi nhuận Theo Tháng — VN30 SMC ({best_vn_mode})")
plot_monthly_heatmap(ax2, btc_bt[best_btc_lbl][0], f"Bảng Nhiệt Lợi nhuận Theo Tháng — {best_btc_lbl}")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "19_backtest_monthly_returns_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
print("All Step 5 charts saved successfully!")
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 6. Tổng kết Trọn bộ Lộ trình 5 Bước & Hướng dẫn Đẩy lên Kaggle

Bạn đã hoàn thành toàn bộ quy trình học Phân tích Kỹ thuật theo hướng **Price Action / SMC chuẩn Định lượng (Quant SMC)** từ con số 0 đến Backtest hoàn chỉnh:
1. **`01_ohlcv_price_action_anatomy.ipynb`:** Vệ sinh dữ liệu thật từ Kaggle + Giải phẫu nến (`Displacement`, `Pin Bar`, đặc thù `±7% HOSE` & `Gap ATO` vs Crypto 24/7).
2. **`02_smc_market_structure_bos_choch.ipynb`:** Cấu trúc thị trường nhân quả (`Swing`, `BOS`, `CHoCH`, `BSL/SSL Sweep`) & bằng chứng tại sao không đuổi giá ở `BOS + Displacement`.
3. **`03_smc_poi_fvg_ob_premium_discount.ipynb`:** Vùng POI (`FVG` tách `ATO Gap` vs `Intraday`, `Order Block`, `Premium/Discount 50%`).
4. **`04_smc_multi_timeframe_confluence.ipynb`:** Hợp lưu Đa khung thời gian (`1D → 4H/1H`) & hiệu ứng thu hẹp Stop-Loss `4× – 7.2×`.
5. **`05_smc_strategy_backtest_validation.ipynb`:** Backtest sự kiện chuẩn Quant có phí/thuế, T+2.5, quản trị vốn 1%, đối chiếu Buy & Hold và kiểm chứng **In-Sample vs Out-of-Sample**.

### Kết luận trung thực từ backtest
- **Chứng khoán VN:** trên toàn rổ 29 mã, chiến lược **không có lợi thế đáng tin** (Hybrid `PF 1.05`; biến thể chọn theo In-Sample có OOS `PF 0.95`) và thua xa Buy & Hold. Kết quả đẹp trên 10 mã chọn tay chủ yếu là **Selection Bias**.
- **BTC `1D→4H` Hybrid:** còn dương sau khi kiểm tra SL ngay trên nến vào lệnh (`PF 1.75`, `MaxDD -8.5%`), nhưng chỉ **55 lệnh** và Sharpe `0.85` vẫn thấp hơn Buy & Hold (`1.07`). Đây là giả thuyết đáng theo dõi, chưa phải lợi thế đã được chứng minh.
"""
))

nb["cells"] = cells

out_nb = Path(__file__).resolve().parent.parent / "notebooks" / "05_smc_strategy_backtest_validation.ipynb"
out_nb.parent.mkdir(parents=True, exist_ok=True)
with open(out_nb, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("Generated notebook:", out_nb)
