# Học Phân tích Kỹ thuật Price Action & SMC Chuẩn Định lượng (Chứng khoán Việt Nam vs Crypto)

Bộ **5 Notebook thực chiến chuẩn Kaggle** giúp học và kiểm chứng **Price Action & Smart Money Concepts (SMC)** bằng dữ liệu thật 5 năm (`2020–2025`) trên hai thị trường có cấu trúc vi mô đối lập: **Chứng khoán Việt Nam (`VNINDEX`, `VN30`)** và **Crypto (`BTC/USDT`)** — tín hiệu **nhân quả (không nhìn trước tương lai)** và **backtest có phí/thuế/trượt giá/T+2.5**.

---

## Mục lục 5 Notebook

| Bước | Notebook | Nội dung cốt lõi | Phát hiện định lượng nổi bật |
|---|---|---|---|
| **01** | [`notebooks/01_ohlcv_price_action_anatomy.ipynb`](notebooks/01_ohlcv_price_action_anatomy.ipynb) | Vệ sinh dữ liệu thật + Giải phẫu nến (`Displacement`, `Pin Bar`, `Gap ATO`, `FVG 3 nến`) | Phát hiện 251 dòng trùng ngày ở VN30 & lỗi nến chưa đóng BTC 1D; cổ phiếu VN có **34–39% Gap ATO ≥ 0.5%** vs BTC **0%**; BTC có tỷ trọng râu nến cao hơn hẳn (`BodyRatio 0.42` vs `0.49`). |
| **02** | [`notebooks/02_smc_market_structure_bos_choch.ipynb`](notebooks/02_smc_market_structure_bos_choch.ipynb) | Cấu trúc thị trường SMC nhân quả (`Swing High/Low`, `BOS`, `CHoCH`, `BSL/SSL Wick Sweep`) | **~38.4%** cú chạm phá Swing ở BTC là quét râu (`Sweep`); đuổi giá ngay nến `BOS + Displacement` dễ dính nhịp hồi ngắn hạn (`+5d: +0.27%`) nhưng bứt mạnh ở `+20d (+5.63%)`. Lưu ý: nhiều tín hiệu chỉ xấp xỉ mức tăng nền của tài sản (BTC 1D `+10d`: BOS `+2.03%` vs mọi nến `+1.80%`). |
| **03** | [`notebooks/03_smc_poi_fvg_ob_premium_discount.ipynb`](notebooks/03_smc_poi_fvg_ob_premium_discount.ipynb) | Vùng Cung/Cầu POI: `FVG` (tách `Intraday` vs `ATO Gap`), `Order Block`, `Premium/Discount 50%` | **74–88%** FVG được lấp & **67–80%** OB được retest; trên VN Stock `ATO Gap FVG` mạnh hơn `Intraday FVG` (`+1.98%` vs `+0.19%`); bộ lọc `Discount (<50%)` đạt WinRate 75% trên `BTC 1D` nhưng **chỉ 20 mẫu**, và trên cổ phiếu VN lại kém `Premium` (48.6% vs 58.2%). |
| **04** | [`notebooks/04_smc_multi_timeframe_confluence.ipynb`](notebooks/04_smc_multi_timeframe_confluence.ipynb) | Hợp lưu Đa khung thời gian (`1D Bias & POI` → `4H / 1H Confirmation`) | Trên BTC, `Thuận 1D + Chạm POI 1D` tăng lợi suất Long `1D→1H` gấp **2.5–5×**; nhưng trên **VNINDEX cùng bộ lọc lại làm kết quả xấu đi** (`1D→1H`: `+0.72%` → `-0.13%`). SL thu hẹp `2.1×–7.2×` tùy cặp khung. |
| **05** | [`notebooks/05_smc_strategy_backtest_validation.ipynb`](notebooks/05_smc_strategy_backtest_validation.ipynb) | Backtest sự kiện chuẩn Quant (`Open[t+1]`, phí/thuế, T+2.5, 1% Risk/lệnh, IS vs OOS) | **VN30 (29 mã): không có lợi thế đáng tin** (`PF 1.05`, thua Buy & Hold); **BTC `1D→4H` Hybrid** còn dương (`PF 1.75, Sharpe 0.85, MaxDD -8.5%`) nhưng chỉ 55 lệnh. Có thêm bài học **Selection Bias**. |

---

## Tóm tắt Kết quả Backtest 5 Năm (`2020–2025`)

| Chiến lược | Số lệnh | WinRate | Profit Factor | Expectancy | Tổng lời | MaxDD | Sharpe | Calmar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **VN30 SMC Hybrid (29 mã, T+2.5, Phí 0.25%)** | 158 | 34.2% | 1.05 | +0.10R | +11.6% | -29.5% | 0.24 | 0.08 |
| *Benchmark: Buy & Hold VNINDEX* | — | — | — | — | +83.5% | -40.3% | 0.73 | 0.32 |
| *Benchmark: Mua giữ đều 29 mã* | — | — | — | — | +195.4% | -42.9% | 1.09 | 0.56 |
| **BTC `1D→4H` Long Hybrid (Phí 0.10%)** | 55 | 38.2% | **1.75** | +0.53R | +31.1% | **-8.5%** | 0.85 | 0.65 |
| *Benchmark: Buy & Hold BTC* | — | — | — | — | +909.8% | -76.6% | 1.07 | 0.77 |

**In-Sample vs Out-of-Sample** (biến thể được chọn chỉ bằng Sharpe In-Sample):

| Mô hình | IS `2020–2023` | OOS `2023–2025` |
|---|---|---|
| VN30 SMC (3R) | PF 1.19, Sharpe 0.68 | **PF 0.95, Sharpe -0.21** |
| BTC `1D→4H` Hybrid | PF 1.27, Sharpe 0.32 (27 lệnh) | PF 2.13, Sharpe 1.40 (28 lệnh) |

**Selection Bias:** cùng luật Hybrid, 10 mã chọn tay cho `+44.1%`, toàn rổ 29 mã `+11.6%`, 19 mã còn lại `-16.3%`.

**Hạn chế còn lại:**
- Rổ VN30 lấy theo danh sách của dataset, nên các mã đã rớt khỏi VN30 không có mặt (Survivorship Bias).
- Luật được rút ra từ dữ liệu trọn 5 năm, nên OOS chưa hoàn toàn độc lập.
- Phía VN chưa tính trượt giá; số lệnh BTC còn ít.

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
