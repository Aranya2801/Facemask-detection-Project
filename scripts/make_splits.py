"""Write data/splits.csv with a group-aware split and a naive random split.

The random split is only kept so the leakage experiment can be reproduced.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from facemask.config import DATA_DIR  # noqa: E402
from facemask.data import group_split, load_manifest, random_split  # noqa: E402

df = load_manifest(splits=False)
out = pd.DataFrame({"id": df.id,
                    "split": group_split(df, seed=42),
                    "split_random": random_split(df, seed=42)})
out.to_csv(DATA_DIR / "splits.csv", index=False)

df = df.merge(out, on="id")
print(pd.crosstab([df.source, df.label], df.split))

# how many test images have a near-duplicate (or same identity) in train?
for col in ("split", "split_random"):
    tr_groups = set(df.group[df[col] == "train"])
    te = df[df[col] == "test"]
    leak = te.group.isin(tr_groups).mean()
    print(f"{col:13s}: {leak:.1%} of test crops share a duplicate/identity group with train")
