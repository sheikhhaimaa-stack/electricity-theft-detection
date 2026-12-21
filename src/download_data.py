"""Download the SGCC dataset (Zheng et al., IEEE TII 2018) and build data/raw/data.csv.
Source: https://github.com/henryRDlab/ElectricityTheftDetection  (split zip: data.zip + data.z01 + data.z02).
Mirror: https://www.kaggle.com/datasets/bensalem14/sgcc-dataset
NOTE: the split archive must be joined by plain concatenation (`zip -s 0` produced a truncated file in our test)."""
import os, subprocess, shutil, zipfile, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RAW = os.path.join(DATA, "raw")
os.makedirs(RAW, exist_ok=True)
if os.path.exists(os.path.join(RAW, "data.csv")):
    print("data.csv already present"); sys.exit(0)
repo = os.path.join(DATA, "repo")
if not os.path.exists(repo):
    subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/henryRDlab/ElectricityTheftDetection", repo])
full = os.path.join(RAW, "full.zip")
with open(full, "wb") as out:
    for part in ("data.z01", "data.z02", "data.zip"):          # order matters
        with open(os.path.join(repo, part), "rb") as f:
            shutil.copyfileobj(f, out)
subprocess.call(["unzip", "-o", "-q", full, "-d", RAW])         # `unzip` repairs the offsets of the concatenated archive
n = sum(1 for _ in open(os.path.join(RAW, "data.csv")))
assert n == 42373, f"data.csv has {n} lines, expected 42,373 (header + 42,372 customers)"
print("OK: data/raw/data.csv ->", n - 1, "customers")
