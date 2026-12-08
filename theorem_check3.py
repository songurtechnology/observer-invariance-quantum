"""Consequences of the covariance theorem, zero-mean packets, dense log bank from 1e-6 to 1e3:
agreement fraction under the factor-10 rule, and the largest pair ratio, per budget."""
import numpy as np, json, itertools
from sufficiency import packets
from strongest import s_star
from theorem_check2 import amp
vels = [-0.6, -0.3, 0.0, 0.3, 0.6]; Dv = {v: np.sqrt((1 - v) / (1 + v)) for v in vels}
out = {}
for eps in [1e-2, 1e-6, 1e-10]:
    c = s_star(1.0, eps); gaps = np.geomspace(1e-6, 1e3, 7200)
    agree = tot = 0; maxr = 0
    for (w0, W) in packets:
        R = {v: np.sum(np.abs(amp(Dv[v], gaps, c / gaps, w0, W))**2) for v in vels}
        for a, b in itertools.combinations(vels, 2):
            r = max(R[a], R[b]) / min(R[a], R[b]); maxr = max(maxr, r)
            agree += r <= 10; tot += 1
    out[str(eps)] = {"agreement": agree / tot, "largest_pair_ratio": float(maxr)}
    print(eps, out[str(eps)])
json.dump(out, open("theorem_check3.json", "w"), indent=1)
