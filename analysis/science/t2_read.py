import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
from common import *
pd.set_option("display.width", 220)
base_scores = score(baseline())
print(summary(base_scores).round(3).to_string(index=False))
ref = pd.read_pickle(CACHE / "trial_replica of production.pkl")["scores"]
print("replica vs production:"); show("replica", base_scores, ref)
for path in sorted(glob.glob(str(CACHE / "trial_*.pkl"))):
    name = Path(path).stem[6:]
    if name == "replica of production": continue
    other = pd.read_pickle(path)["scores"]
    show(name, ref, other)
