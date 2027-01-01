"""Build the cached table and production walk-forward that every trial is compared with."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "..", "science"))
import common
from bossbid import model

common.CACHE = common.Path(sys.argv[0]).resolve().parent / ".cache"
common.CACHE.mkdir(exist_ok=True)
started = time.time()
table = common.table()
print("table", table.shape, f"{time.time() - started:.0f}s", flush=True)
print(table.groupby("tidx").size().to_dict())
print("had_bids", int(table["had_bids"].sum()), "filled", int(table["filled"].sum()))
base = common.baseline()
blind_path = common.CACHE / "baseline_blind.pkl"
if not blind_path.exists():
    started = time.time()
    model.walk_forward_blind(table, model.PRODUCTION).to_pickle(blind_path)
    print(f"blind walk-forward {time.time() - started:.0f}s", flush=True)
scores = common.score(base)
print(common.summary(scores).round(3).to_string())
