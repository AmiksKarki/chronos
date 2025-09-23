
#!/usr/bin/env python
import pandas as pd, yaml
from pathlib import Path

cfg = yaml.safe_load(open("config.yaml"))
raw_dir = Path(cfg["data"]["raw_dir"])

news_path = raw_dir / "train.parquet"   # adjust if needed
prices_path = raw_dir / "prices.parquet" # placeholder; see dataset structure

print("Sample file listing in raw_dir:")
for p in raw_dir.glob("*.parquet"):
    print(" -", p.name)

# You may need to adjust filenames based on the dataset's actual splits/keys.
# The following is a placeholder showing how you'd peek at schemas if you know the file names.
if news_path.exists():
    df = pd.read_parquet(news_path)
    print("News columns:", df.columns.tolist()[:40])
    print(df.head(3))
else:
    print("Open one of the parquet files printed above to inspect schema.")
