# Stock Price LSTM Evaluation
A Deep Learning project using **PyTorch** to forecast next-day AAPL stock prices. This model uses a custom **LSTM (Long Short-Term Memory)** architecture, trained on engineered technical features and rigorously benchmarked against a naive baseline to test for genuine predictive value.

## Performance Summary
* **Test RMSE:** 4.649 (vs. 4.652 naive baseline)
* **Test R²:** 98.47%
* **Directional Accuracy:** 75.29% (vs. 75.00% naive baseline)
* **Relative RMSE Variance:** -0.07% vs. naive

---

## Tech Stack & Methods
- **Framework:** PyTorch
- **Model:** Single-layer LSTM with dropout regularization
- **Optimizer:** `Adam` (lr = 0.001)
- **Scheduler / Regularization:** Early stopping on validation loss (patience = 5), best-checkpoint saving
- **Loss Function:** `MSELoss` on next-day log return
- **Features:** Log returns, 50/200-day SMA, 10-day rolling volatility, log-transformed volume
- **Scaling:** `StandardScaler`, fit exclusively on training data to prevent leakage
- **Data Pipeline:** `yfinance` for live price history; chronological 70/15/15 train/val/test split

## Dataset
Daily AAPL OHLCV data (2015–present) pulled via `yfinance`, yielding:
| Split | Sequences |
|---|---|
| Train | 1,845 |
| Validation | 348 |
| Test | 349 |

Sequence length: 60 trading days per input window.

---

## Results Analysis
The LSTM was evaluated against a naive baseline (predicting tomorrow's price equals today's close) — a deliberately strong benchmark given the autocorrelated nature of stock prices.

| Model | RMSE | MAE | R² % | Dir Acc % |
| :--- | :---: | :---: | :---: | :---: |
| **Naive (last close)** | 4.652 | 3.111 | 98.47 | 75.00 |
| **LSTM** | 4.649 | 3.107 | 98.47 | **75.29** |

The LSTM edges out the naive baseline on every metric, but the margin is thin — an honest result that reflects how difficult short-horizon price prediction is, and underscores why any forecasting model should always be judged against a simple baseline rather than in isolation.

---

## How to Use
### 1. Prerequisites
Install the required dependencies:
```bash
pip install numpy pandas matplotlib torch yfinance scikit-learn
```

### 2. Run the Notebook
Launch and run `stock_pred.ipynb` top to bottom:
```bash
jupyter notebook stock_pred.ipynb
```

Key parameters (ticker, date range, sequence length, epochs, learning rate) are configurable at the top of the notebook.

---

## Disclaimer
*This project is for educational and research purposes only. It is not financial advice, and past performance on historical data does not guarantee future results. Always consult a qualified financial advisor before making investment decisions.*
