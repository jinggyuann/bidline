import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
from common import *
import extras

t = table()
if "term_state" not in t:
    t = extras.add(t)
    base = baseline()
print(t.shape)
for c in ["prev_log_median","course_prev_log_median","twin_prev_log_median","h_vol","h_pair_vol","pp2_log_median","h_other_log_median","h_dept_log_median","h_trend","supply_shock","seat_ratio","term_state"]:
    print(c, round(t[c].notna().mean(),3), round(t[c].mean(),3))
print(t.groupby("tidx")["term_state"].agg(["min","max"]).round(3))
b = t[t.had_bids.astype(bool)]
print("min at floor", (b.min_bid<=10).mean(), "median at floor", (b.median_bid<=10).mean())
t.to_pickle(CACHE/"table_extra.pkl")
