"""Download the seaborn example CSVs used by experiments/qsa_datasets.py into data/seaborn/.

They are not stored in this repository; run this once before the Wave-1 datasets are used:
    python experiments/fetch_seaborn_data.py
"""
import os
import urllib.request

NAMES = ["titanic", "penguins", "mpg", "diamonds", "tips", "taxis", "healthexp"]
BASE = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/{}.csv"
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "seaborn")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for n in NAMES:
        dst = os.path.join(OUT, n + ".csv")
        if not os.path.exists(dst):
            urllib.request.urlretrieve(BASE.format(n), dst)
        print(n, os.path.getsize(dst), "bytes")
