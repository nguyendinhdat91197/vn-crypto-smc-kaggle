# Học Phân tích Kỹ thuật Price Action & SMC Chuẩn Định lượng (Chứng khoán Việt Nam vs Crypto)

Bộ **5 Notebook thực chiến chuẩn Kaggle** giúp học và kiểm chứng **Price Action & Smart Money Concepts (SMC)** bằng dữ liệu thật 5 năm (`2020–2025`) trên hai thị trường có cấu trúc vi mô đối lập: **Chứng khoán Việt Nam (`VNINDEX`, `VN30`)** và **Crypto (`BTC/USDT`)** — hoàn toàn **nhân quả (Zero Look-Ahead Bias)** và **backtest có phí/thuế/trượt giá/T+2.5**.

---

## Mục lục 5 Notebook

| Bước | Notebook | Nội dung cốt lõi | Phát hiện định lượng nổi bật |
|---|---|---|---|
| **01** | [`notebooks/01_ohlcv_price_action_anatomy.ipynb`](notebooks/01_ohlcv_price_action_anatomy.ipynb) | Vệ sinh dữ liệu thật + Giải phẫu nến (`Displacement`, `Pin Bar`, `Gap ATO`, `FVG 3 nến`) | Phát hiện 251 dòng trùng ngày ở VN30 & lỗi nến chưa đóng BTC 1D; cổ phiếu VN có **34–39% Gap ATO ≥ 0.5%** vs BTC **0%**; BTC có tỷ trọng râu nến cao hơn hẳn (`BodyRatio 0.42` vs `0.49`). |
| **02** | [`notebooks/02_smc_market_structure_bos_choch.ipynb`](notebooks/02_smc_market_structure_bos_choch.ipynb) | Cấu trúc thị trường SMC nhân quả (`Swing High/Low`, `BOS`, `CHoCH`, `BSL/SSL Wick Sweep`) | **~38.4%** cú chạm phá Swing ở BTC là quét râu (`Sweep`); đuổi giá ngay nến `BOS + Displacement` dễ dính nhịp hồi ngắn hạn (`+5d: +0.27%`) nhưng bứt mạnh ở `+20d (+5.63%)`. |
| **03** | [`notebooks/03_smc_poi_fvg_ob_premium_discount.ipynb`](notebooks/03_smc_poi_fvg_ob_premium_discount.ipynb) | Vùng Cung/Cầu POI: `FVG` (tách `Intraday` vs `ATO Gap`), `Order Block`, `Premium/Discount 50%` | **74–88%** FVG được lấp & **67–80%** OB được retest; trên VN Stock `ATO Gap FVG` mạnh hơn `Intraday FVG` (`+1.98%` vs `+0.19%`); bộ lọc `Discount (<50%)` đạt **WinRate 75%** trên `BTC 1D`. |
| **04** | [`notebooks/04_smc_multi_timeframe_confluence.ipynb`](notebooks/04_smc_multi_timeframe_confluence.ipynb) | Hợp lưu Đa khung thời gian (`1D Bias & POI` → `4H / 1H Confirmation`) | Đánh ngược `1D` cho kỳ vọng âm trên BTC; ghép `Thuận 1D + Chạm POI 1D` tăng lợi suất `BTC 1D→1H` gấp **2.5–5×** và thu hẹp Stop-Loss **`4.0× – 7.2×`**. |
| **05** | [`notebooks/05_smc_strategy_backtest_validation.ipynb`](notebooks/05_smc_strategy_backtest_validation.ipynb) | Backtest sự kiện chuẩn Quant (`Open[t+1]`, phí/thuế, T+2.5, 1% Risk/lệnh, IS vs OOS) | Chốt lời **`Hybrid (50% ở 2R + Trailing Swing)`** vượt trội `Fixed 2R/3R`: **VN30 SMC** đạt `PF 1.50, Sharpe 0.70, MaxDD -17.9%` (so với VNINDEX `-40.3%`); **BTC `1D→4H` Hybrid** đạt `PF 2.09, Sharpe 1.06, MaxDD -8.5%` (OOS `2023–2025`: `PF 2.74, Sharpe 1.76`). |

---

## Tóm tắt Kết quả Backtest 5 Năm (`2020–2025`, Zero Look-Ahead Bias)

| Chiến lược | Số lệnh | WinRate | Profit Factor | Expectancy | Tổng lời | MaxDD | Sharpe | Calmar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **VN30 SMC (2R Partial + Trail, T+2.5, Phí 0.25%)** | 108 | 41.7% | **1.50** | **+0.50R** | +58.6% | **-17.9%** | **0.70** | **0.54** |
| *Benchmark: Buy & Hold VNINDEX* | — | — | — | — | +83.5% | -40.3% | 0.61 | 0.32 |
| **BTC `1D→4H` Long (2R Partial + Trail, Phí 0.10%)** | 54 | 38.9% | **2.09** | **+0.75R** | +45.5% | **-8.5%** | **1.06** | **0.91** |
| *Benchmark: Buy & Hold BTC* | — | — | — | — | +909.8% | -76.6% | 1.07 | 0.77 |

![VN30 SMC Equity & Drawdown](outputs/16_backtest_vn30_equity_dd.png)
![BTC MTF SMC Equity & Drawdown](outputs/17_backtest_btc_mtf_equity_dd.png)

---

## Nguồn Dataset trên Kaggle

Tất cả 5 notebook đều tự động dò đường dẫn `/kaggle/input/...` (khi chạy trên Kaggle) hoặc `../data/...` (khi chạy local). Khi mở trên Kaggle, chỉ cần nhấn **Add Input** và gắn 3 bộ dữ liệu công khai sau:

1. **VN30 Daily (2020–08/2025):** `bolongv/stock-prices-vn30-index-vietnam-82025`
2. **VNINDEX / VN30 Intraday (1D, 4H, 1H, 30M):** `keithvo/vnstockdata`
3. **Bitcoin Binance Multi-Timeframe (1D, 4H, 1H, 15m):** `novandraanugrah/bitcoin-historical-datasets-2018-2024`

---

## Cách sử dụng trên Kaggle (Khuyến nghị — 1 Click từ GitHub)

1. Mở [Kaggle Code](https://www.kaggle.com/code) → bấm **+ New Notebook**.
2. Chọn **File → Import Notebook → GitHub**, chọn repository này và chọn file trong thư mục `notebooks/` (từ `01` đến `05`).
3. Ở thanh bên phải (**Input**), bấm **+ Add Input** và gắn 3 dataset liệt kê ở trên (riêng Notebook 01–03 chỉ cần `vn30`, `vnstockdata`, `bitcoin-historical-datasets`).
4. Nếu Notebook 01 dùng `mplfinance` chưa cài sẵn trên Kaggle, thêm 1 ô `!pip install -q mplfinance` ở đầu notebook rồi bấm **Save & Run All**.

---

## Cách chạy trên máy cá nhân (Local)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Tải tự động 3 bộ dữ liệu công khai từ Kaggle về ./data/
python scripts/download_kaggle_data.py

# Mở Jupyter Lab / Notebook
jupyter notebook notebooks/
```

---

## Cấu trúc thư mục

```text
.
├── notebooks/                  # 5 Notebook chuẩn Kaggle đã chạy sẵn kèm toàn bộ biểu đồ
├── outputs/                    # 19 biểu đồ PNG độ phân giải cao + bảng tổng hợp CSV
├── scripts/                    # Script tải dữ liệu Kaggle & sinh lại notebook
├── kaggle_templates/           # Mẫu kernel-metadata.json nếu muốn push qua Kaggle CLI
├── requirements.txt
└── README.md
```

> **Lưu ý:** Toàn bộ nội dung phục vụ mục đích **học tập và nghiên cứu định lượng**, không phải khuyến nghị đầu tư tài chính.
