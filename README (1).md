# Risk-Aware AI-Supported Supplier Selection and Evaluation DSS

A web-based decision support system that learns supplier delay risk from past
orders, ranks suppliers with risk-aware TOPSIS according to the decision maker's
risk attitude (λ), and explains the result.

**Live demo:** https://supplier-dss.onrender.com/
(free server: the first visit after a quiet period can take about a minute to wake up)

## Features
- **Supplier ranking:** entropy or user-defined weights, risk attitude slider,
  places gained/lost compared with ignoring risk, CSV download.
- **Supplier scorecard:** strengths, weaknesses and drivers of delay risk.
- **New order risk:** delay probability of a planned order and comparison of shipment modes.
- **Any dataset:** upload your own CSV/Excel order history and map its columns.
  Small datasets automatically use a Bayesian statistical mode.
- **English / Turkish:** the language button in the top-right corner switches every
  text, table and chart of the interface between English and Turkish.

## Run locally
```bash
pip install -r requirements.txt
python app.py
```
Then open http://localhost:7860 in your browser. This address only works on the
computer where `python app.py` is running; everyone else can use the live demo link above.

## Deploy on Render (free web service)
- Build command: `pip install -r requirements.txt`
- Start command: `python app.py`
- Environment variable: `PYTHON_VERSION = 3.12.8`

## Files
| File | Purpose |
|---|---|
| `app.py` | Web entry point |
| `dss_core.py` | Data schema, risk model, criteria, entropy, TOPSIS, robustness analyses |
| `dss_app.py` | Gradio user interface |
| `i18n.py` | Interface texts in English and Turkish |
| `make_demo_smallbiz.py` | Synthetic small-business demo data |
| `build_bundle.py` | Pre-trains the risk model (`model_bundle.joblib`) |
| `data/SCMS_Delivery_History_Dataset.csv` | Case-study data (USAID SCMS) |

## Data
USAID Supply Chain Management System (SCMS) delivery history, published by USAID
(Supply Chain Shipment Pricing Data).
