import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from huggingface_hub import hf_hub_download

REPO = "harvardairobotics/FairSeg"
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "fairseg")
N = {"training": 2000, "test": 500}
TOKEN = None if "--login" in sys.argv else False
FOLDER = {"training": "Dataset/Training", "test": "Dataset/Test"}


def main():
    os.makedirs(DATA, exist_ok=True)
    summ = hf_hub_download(REPO, "ReadMe/data_summary.csv", repo_type="dataset", local_dir=DATA, token=TOKEN)
    with open(summ) as f:
        rows = [(r["filename"], r["use"]) for r in csv.DictReader(f)]

    rng = np.random.default_rng(0)
    chosen = []
    for use in ("training", "test"):
        names = sorted(fn for fn, u in rows if u == use)
        pick = sorted(rng.choice(names, size=N[use], replace=False).tolist())
        chosen += [(fn, use) for fn in pick]

    with open(os.path.join(HERE, "subset.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "split", "path"])
        for fn, use in chosen:
            w.writerow([fn, use, f"{FOLDER[use]}/{fn}"])
    print(f"subset: {sum(u == 'training' for _, u in chosen)} training, {sum(u == 'test' for _, u in chosen)} test")

    todo = [f"{FOLDER[u]}/{fn}" for fn, u in chosen if not os.path.exists(os.path.join(DATA, FOLDER[u], fn))]
    print(f"to download: {len(todo)}", flush=True)
    t0 = time.time()

    def get(path):
        hf_hub_download(REPO, path, repo_type="dataset", local_dir=DATA, token=TOKEN)

    with ThreadPoolExecutor(max_workers=8) as ex:
        for i, _ in enumerate(ex.map(get, todo), 1):
            if i % 50 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    have = sum(os.path.exists(os.path.join(DATA, FOLDER[u], fn)) for fn, u in chosen)
    print(f"present: {have}/{len(chosen)}")


if __name__ == "__main__":
    main()
