# Chronos Model Setup Guide

## Overview
Your Chronos-T5 model is a fine-tuned time series forecasting model based on Amazon's `chronos-t5-small`. It's located at:
```
/Users/amikskarki/Desktop/News-Powered-Stock-Market-Analysis/models/saved/chronos/
```

## Model Files Verified ✅
- `config.json` - Model architecture configuration
- `generation_config.json` - Inference generation settings  
- `model.safetensors` - Model weights (SafeTensors format)
- `training_info.json` - Training metadata

## Key Configuration
From your `config.json`:
- **Context length**: 512 (looks at 512 historical data points)
- **Prediction length**: 30 (predicts 30 steps ahead)
- **Num samples**: 20 (generates 20 forecast trajectories for probabilistic predictions)
- **Tokenizer**: `MeanScaleUniformBins` (custom, NOT standard T5Tokenizer)
- **Base model**: `amazon/chronos-t5-small` (46M parameters)

## Installation Steps

### 1. Install Chronos Library
The Chronos library is NOT on PyPI - you must install from GitHub:

```bash
# Activate your environment
source .venv/bin/activate  # or your venv name

# Install chronos-forecasting from GitHub
pip install git+https://github.com/amazon-science/chronos-forecasting.git
```

**Dependencies** (will be auto-installed):
- torch >= 2.0
- transformers >= 4.30
- accelerate
- einops
- gluonts

### 2. Verify Installation
```bash
python -c "from chronos import ChronosPipeline; print('✅ Chronos installed successfully')"
```

### 3. Test Local Model Loading
```bash
python -c "
from chronos import ChronosPipeline
import torch

# Load your fine-tuned model
pipeline = ChronosPipeline.from_pretrained(
    'models/saved/chronos/',
    device_map='cpu',  # or 'cuda' if available
    dtype=torch.float32,  # or bfloat16 for GPU
)
print('✅ Model loaded successfully!')
print(f'Model device: {pipeline.model.device}')
"
```

## How Chronos Works (vs. LSTM/XGBoost)

### Traditional Models (LSTM, XGBoost)
- Input: Tabular features (price, volume, sentiment, technical indicators)
- Output: Single point prediction (next day's return/price)
- Training: Learn from features → target mapping

### Chronos (Time Series Foundation Model)
- Input: **Only** historical price sequence (univariate)
- Output: **Multiple** future trajectories (probabilistic forecast)
- Tokenization: Converts price values → discrete tokens via quantile binning
- Architecture: T5 encoder-decoder treats forecasting as seq2seq translation
- Training: Pre-trained on diverse time series, fine-tuned on your stock data

### Key Differences
| Feature | LSTM/XGBoost | Chronos |
|---------|--------------|---------|
| Input type | Multivariate (many features) | Univariate (price only) |
| Sentiment | ✅ Uses sentiment features | ❌ Cannot use (architecture limitation) |
| Prediction | Single point | Distribution (20 samples) |
| Context window | Fixed seq_len (60 days) | Up to 512 points |
| Output | 1 or N steps | Configurable (trained for 30 steps) |

## Usage in Your Project

### Option A: Use the ChronosPredictor Class
The `models/chronos_model.py` file I created follows your project's model interface:

```python
from models.chronos_model import ChronosPredictor

# Initialize
predictor = ChronosPredictor(
    context_length=512,
    prediction_length=30,  # Can predict up to 30 steps ahead
    num_samples=20,
    device="cuda" if torch.cuda.is_available() else "cpu"
)

# Load fine-tuned model
predictor.load()  # Automatically loads from models/saved/chronos/

# Make predictions (returns median of 20 forecast samples)
predictions = predictor.predict(test_df)

# Evaluate
results = predictor.evaluate(test_df)
```

### Option B: Direct ChronosPipeline Usage
For more control:

```python
from chronos import ChronosPipeline
import torch
import pandas as pd

# Load model
pipeline = ChronosPipeline.from_pretrained(
    "models/saved/chronos/",
    device_map="cuda",
    dtype=torch.bfloat16,
)

# Prepare context (historical prices)
df = pd.read_csv("data/processed/prices_processed_small.csv")
ticker_data = df[df['ticker'] == 'AAPL']['close'].values

context = torch.tensor(ticker_data[-512:])  # Last 512 days

# Generate forecast
forecast = pipeline.predict(
    inputs=context,
    prediction_length=30,  # Next 30 days
    num_samples=20,        # 20 trajectories
)

# forecast shape: [1, 20, 30]
# Get median: forecast[0].median(dim=0).values  # Shape: [30]
```

## Tokenizer Clarification

**Important**: The "tokenizer" in Chronos is NOT a text tokenizer like T5Tokenizer!

From the Hugging Face docs:
> A time series is transformed into a sequence of tokens via **scaling and quantization**

Your config shows:
```json
"tokenizer_class": "MeanScaleUniformBins",
"tokenizer_kwargs": {
    "low_limit": -15.0,
    "high_limit": 15.0
}
```

This means:
1. Input prices are normalized (mean-scaled)
2. Values are binned into 4096 discrete tokens
3. Bins span from -15σ to +15σ (standard deviations)
4. The T5 model learns on these discrete tokens

**You do NOT need to download a separate tokenizer** - it's built into the ChronosPipeline.

## Integration with Demo App

To add Chronos to your demo app:

### 1. Update `demo_app/server.py`
Add import:
```python
from models.chronos_model import ChronosPredictor
```

In `load_model_endpoint()`, add case:
```python
elif model_type == 'chronos':
    model = ChronosPredictor()
    model.load()
```

### 2. Update `demo_app/index.html`
Add option to model select dropdown:
```html
<select id="modelSelect" class="select-input">
    <option value="lstm">LSTM</option>
    <option value="xgb">XGBoost</option>
    <option value="ridge">Ridge</option>
    <option value="chronos">Chronos-T5</option>  <!-- Add this -->
</select>
```

### 3. Update Training/Eval Scripts
Add Chronos support to `scripts/train.py` and `scripts/eval_model.py`:

```python
# In train.py
parser.add_argument("--model", choices=["lstm", "xgb", "ridge", "chronos"], ...)

# In model initialization
elif args.model == "chronos":
    model = ChronosPredictor(
        context_length=args.context_length or 512,
        prediction_length=args.prediction_length or 30,
        ...
    )
```

## Limitations & Considerations

### ⚠️ Chronos Limitations:
1. **No sentiment features** - Architecture only handles univariate series
2. **Slower inference** - Autoregressive generation (vs. direct prediction)
3. **Memory intensive** - T5 model + 20 samples per prediction
4. **Context dependency** - Needs at least 2 points, works best with 60+

### When to Use Chronos:
- ✅ Pure price forecasting without features
- ✅ Need probabilistic forecasts (confidence intervals)
- ✅ Long-horizon predictions (>5 days)
- ✅ Cold-start scenarios (new tickers with limited history)

### When to Use LSTM/XGBoost:
- ✅ Have rich features (sentiment, volume, technicals)
- ✅ Need fast inference
- ✅ Short-horizon (1-day ahead)
- ✅ Want interpretability (feature importance)

## Next Steps

1. **Install chronos library** (see Installation Steps above)
2. **Test model loading** with the verification scripts
3. **Run evaluation** using `ChronosPredictor.evaluate(test_df)`
4. **Compare performance** against LSTM/XGBoost baselines
5. **Optionally integrate** into demo app

## Quick Test Script

Save as `test_chronos.py`:
```python
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from models.chronos_model import ChronosPredictor
import pandas as pd

# Load model
print("Loading Chronos model...")
predictor = ChronosPredictor(device="cpu")  # Use "cuda" if available
predictor.load()

# Load test data
test_df = pd.read_csv("data/processed/prices_processed_small.csv")
test_df['date'] = pd.to_datetime(test_df['date'])
test_df = test_df[test_df['ticker'].isin(['AAPL', 'MSFT'])]  # Test on 2 tickers

print(f"\nTest data: {len(test_df)} rows, {test_df['ticker'].nunique()} tickers")

# Evaluate
results = predictor.evaluate(test_df)

print(f"\nResults shape: {results.shape}")
print(results.head())
```

Run:
```bash
python test_chronos.py
```

---

**Need help?** Check:
- [Chronos GitHub](https://github.com/amazon-science/chronos-forecasting)
- [Chronos Paper](https://arxiv.org/abs/2403.07815)
- [HuggingFace Model Card](https://huggingface.co/amazon/chronos-t5-small)
