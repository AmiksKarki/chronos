
#!/usr/bin/env python
# Downloads FNSPID from Hugging Face using `datasets`.
# You may need to log in: `huggingface-cli login` (and accept dataset terms).
from datasets import load_dataset
from pathlib import Path
import yaml

cfg = yaml.safe_load(open("config.yaml"))
raw_dir = Path(cfg["data"]["raw_dir"])
raw_dir.mkdir(parents=True, exist_ok=True)

print("Loading FNSPID from Hugging Face (this can be large)...")
# Dataset card: Zihan1004/FNSPID  (non-commercial license)
ds = load_dataset("Zihan1004/FNSPID")

# Inspect splits/keys
print(ds)

# Save to disk as Arrow/Parquet for faster local usage
for split_name, dset in ds.items():
    out = raw_dir / f"{split_name}.parquet"
    print(f"Writing {out}")
    dset.to_parquet(str(out))

print("Done. Verify license and usage restrictions before redistribution.")
