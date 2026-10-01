
import numpy as np, gzip
import argparse




# In[3]:


def save_npy_gz(path: str, arr: np.ndarray):
    with gzip.open(path, "wb") as f:
        np.save(f, arr, allow_pickle=False)

def load_npy_gz(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        return np.load(f, allow_pickle=False)
      
      
parser = argparse.ArgumentParser(
    description="inverse a ratio mad npy gz matrix."
)

parser.add_argument(
    "--file",
    required=True,
    help="Indicate the file path for processing.",
)

args = parser.parse_args()

arr = load_npy_gz(args.file)

arr[arr == 0]= -1

arr = 1/arr 

save_npy_gz(args.file.replace(".npy.gz", "_inv.npy.gz"), arr)