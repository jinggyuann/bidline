import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
import numpy as np, pandas as pd
from common import *

pd.set_option("display.width", 200)
oos = baseline()
scores = score(oos)
print(summary(scores).round(3).to_string(index=False))
print("contested"); print(summary(scores, lambda r: r["contested"]).round(3).to_string(index=False))
print("popular"); print(summary(scores, lambda r: r["popular"]).round(3).to_string(index=False))
print("by bucket")
for b in model.BUCKETS:
    print(b); print(summary(scores, lambda r: r["bucket"] == b).round(3).to_string(index=False))

# Noise floor: twin sections share term, window, course and prof, so a model on
# this data must give them the same answer. Their disagreement is the floor.
t = table()
t = t[t["tidx"].isin(EVAL_TERMS) & t["had_bids"].astype(bool)]
keys = ["tidx", "window_rank", "course", "instructor"]
for price in ("min_bid", "median_bid"):
    g = t.groupby(keys)[price]
    twins = t[g.transform("size") >= 2]
    centre = twins.groupby(keys)[price].transform("median")
    print(price, "twin rows", len(twins), "of", len(t), "abs gap to group median: mean %.2f median %.2f" % ((twins[price]-centre).abs().mean(), (twins[price]-centre).abs().median()))
