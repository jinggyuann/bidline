"""Holm correction over the leave-one-out tests, with finer bootstrap resolution."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
from common import *

full = pd.read_pickle(CACHE / "combo_all.pkl")["scores"]
tests = []
for part in ("direct min", "Tobit", "slower trees", "previous window", "peers", "cold start", "supply"):
    without = pd.read_pickle(CACHE / f"combo_without {part}.pkl")["scores"]
    for price, entry in compare(without, full, draws=20000, seed=1).items():
        if entry["base"] != entry["new"]:
            tests.append((part, price, entry["gain_pct"], entry["p"], entry["terms_better"]))
blend = compare(full, pd.read_pickle(CACHE / "combo_all, blend 70.pkl")["scores"], draws=20000, seed=1)
for price, entry in blend.items():
    tests.append(("blend 70", price, entry["gain_pct"], entry["p"], entry["terms_better"]))
tests.sort(key=lambda item: item[3])
count = len(tests)
alive = True
print(f"{count} tests; Holm thresholds run from {0.05 / count:.4f} up to 0.05")
for order, (part, price, gain, p, terms) in enumerate(tests):
    threshold = 0.05 / (count - order)
    alive = alive and p <= threshold
    print(f"{part:18s} {price:7s} gain {gain:+.2f}%  p={p:.5f}  needs<={threshold:.4f}  terms {terms}/4  {'PASS' if alive and terms >= 3 else 'fail'}")
