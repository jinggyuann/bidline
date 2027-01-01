"""Quantile models as the width of each section, inside the existing calibration."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0])))
import warnings
warnings.filterwarnings("ignore")
from common import *

pd.set_option("display.width", 220)
base = baseline()
q = pd.read_pickle(CACHE / "quantiles.pkl")
ref = score(base)
print(summary(ref).round(3).to_string(index=False), flush=True)


def report(label, other):
    show(label, ref, other)
    print(summary(other).round(3).to_string(index=False))
    for name in other:
        a, b = ref[name], other[name].reindex(ref[name].index)
        for coverage in (80, 95):
            gain = pd.Series(winkler(a, coverage) - winkler(b, coverage), index=a.index)
            print(f"   {name} {coverage}: interval score {winkler(a, coverage).mean():.2f} -> {winkler(b, coverage).mean():.2f}; by term", gain.groupby(a["tidx"]).mean().round(2).to_dict())
    sys.stdout.flush()


def band(name, low, high, scale):
    return ((q[f"q_{name}_{high}"] - q[f"q_{name}_{low}"]) / scale).clip(lower=0.03).reindex(base.index)


# 1. Width from the 10-90 band.
frame = base.copy()
for name in ("min", "median"):
    frame[f"sig_{name}"] = band(name, 0.1, 0.9, 2.563).fillna(frame[f"sig_{name}"])
report("width from 10-90 quantile models", score(frame))

# 2. Width from the 2.5-97.5 band.
frame = base.copy()
for name in ("min", "median"):
    frame[f"sig_{name}"] = band(name, 0.025, 0.975, 3.92).fillna(frame[f"sig_{name}"])
report("width from 2.5-97.5 quantile models", score(frame))

# 3. Average of both bands.
frame = base.copy()
for name in ("min", "median"):
    frame[f"sig_{name}"] = (0.5 * band(name, 0.1, 0.9, 2.563) + 0.5 * band(name, 0.025, 0.975, 3.92)).fillna(frame[f"sig_{name}"])
report("width from both bands", score(frame))

# 4. Both bands, centre moved half way to the band's middle (forecast combination).
for name in ("min", "median"):
    middle = ((q[f"q_{name}_0.1"] + q[f"q_{name}_0.9"]) / 2).reindex(base.index)
    frame[f"mu_{name}"] = (0.5 * frame[f"mu_{name}"] + 0.5 * middle).fillna(frame[f"mu_{name}"])
report("both bands, blended centre", score(frame))
