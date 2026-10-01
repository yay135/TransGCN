import numpy as np,gzip
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import json
import time
import os


def load_npy_gz(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        return np.load(f, allow_pickle=False)

dir = "."
for file in os.listdir(dir):
  if file.endswith("npy.gz"):
    print(file)
    time.sleep(2)
    inp = file
    out = inp.replace(".npy.gz", ".parquet")

    # 1) Load NumPy array (handles .npy.gz directly)
    arr = load_npy_gz(inp)

    # 2) Make a 2D table for Parquet (save shape as metadata if >2D)
    if arr.ndim == 1:
        df = pd.DataFrame({"value": arr})
    elif arr.ndim == 2:
        df = pd.DataFrame(arr)
    else:
        original_shape = arr.shape
        df = pd.DataFrame(arr.reshape(arr.shape[0], -1))  # flatten trailing dims

    # 3) Write Parquet with compression (zstd is great; gzip/snappy also fine)
    table = pa.Table.from_pandas(df, preserve_index=False)
    # (Optional) store original shape/dtype as metadata
    meta = {"original_shape": json.dumps(arr.shape), "original_dtype": str(arr.dtype)}
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), **meta})
    pq.write_table(table, out, compression="zstd")
