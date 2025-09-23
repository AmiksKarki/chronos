
# News-Powered-Stock-Market-Analysis
### FNSPID Starter Kit — News Sentiment → Stock Prediction (Daily)

This repo helps you get up and running quickly with the **FNSPID Financial News & Stock Price Integration Dataset**.

## What you’ll do
1. **Download** the dataset from Hugging Face (non-commercial use) and/or the authors' GitHub.
2. **Preprocess** news & prices, align by time (avoid leakage), map to tickers.
3. **Score sentiment** (FinBERT baseline), add engineered features.
4. **Train** baseline models (Ridge, XGBoost) with **time-aware splits**.
5. **Evaluate** predictions and a simple long–short backtest.

> ⚠️ Licensing: FNSPID is CC BY-NC (non-commercial). Review license before using outside research/education.

---

## Setup

### 1) Create environment
```bash
# with conda
conda create -n fnspid python=3.10 -y
conda activate fnspid
pip install -r requirements.txt
```

> If you plan to fine-tune models, add `torch`/`tensorflow` according to your CUDA setup.

### 2) Get the data
- Hugging Face: `Zihan1004/FNSPID` (news + prices). You may need to accept terms.
- GitHub: `Zdong104/FNSPID_Financial_News_Dataset` for code/scripts.

Use `scripts/download_data.py` to pull locally (adjust `config.yaml` paths and authentication).

### 3) Run the pipeline (baseline)
```bash
# 0) (optional) quick sanity check on raw data
python scripts/inspect_raw.py

# 1) preprocess & align (build /data/processed parquet files)
python scripts/preprocess.py

# 2) compute sentiment (FinBERT) & aggregate features per ticker-day
python scripts/sentiment_features.py

# 3) train & evaluate models with time-aware CV
python scripts/train_eval.py

# 4) run simple long–short backtest on test set
python scripts/backtest.py
```

### 4) Notebooks
Open `notebooks/01_quickstart.ipynb` for an end-to-end walkthrough.

---

## Project Structure
```
.
├── README.md
├── requirements.txt
├── config.yaml
├── notebooks/
│   └── 01_quickstart.ipynb
└── scripts/
    ├── download_data.py
    ├── inspect_raw.py
    ├── preprocess.py
    ├── sentiment_features.py
    ├── train_eval.py
    └── backtest.py
```

---

## Key Design Choices
- **Cutoff rule:** for daily prediction of t+1 close→close or open→close, we aggregate **only news ≤ market close at day t** in exchange local time to avoid leakage.
- **De-duplication:** near-duplicate headlines grouped via hashing + cosine similarity.
- **Validation:** expanding-window CV (e.g., train ≤2016, val 2017–2018, test ≥2019; adjust in `config.yaml`).

---

## Tips
- Start with **headlines only**; add body later.
- Benchmark VADER vs **FinBERT**; keep both.
- Include controls: lag returns/vol, market/sector returns.
- Track experiments with `mlflow` (optional).

