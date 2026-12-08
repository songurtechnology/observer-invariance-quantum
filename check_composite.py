"""Recompute the bank and single-gap agreements of composite.py with the closed-form Gaussian integral."""
import json, numpy as np
from sufficiency import agreement, packets
from strongest import s_star
C = json.load(open("composite.json")); ZERO = 1e-28
def sig(v, Om, s, w0, W):
    D = np.sqrt((1 - v) / (1 + v)); al = 1 / s**2 + D**2 / W**2
    a = 0.5 * np.sqrt(2 * np.pi / al) * (np.exp(-(Om + w0 * D)**2 / (2 * al)) + np.exp(-(Om - w0 * D)**2 / (2 * al)))
    return max(a * a, ZERO)
gaps = C["gaps"]; vels = C["velocities"]; worst = 0
for row in C["rows"]:
    eps = row["eps"]; sc = {g: s_star(g, eps / len(gaps)) for g in gaps}; s1 = s_star(1.0, eps)
    for k, (w0, W) in enumerate(packets):
        b = agreement([sum(sig(v, g, sc[g], w0, W) for g in gaps) for v in vels])
        o = agreement([sig(v, 1.0, s1, w0, W) for v in vels])
        worst = max(worst, abs(b - row["per_packet_bank"][k]), abs(o - row["per_packet_single"][k]))
print("largest difference in any agreement value:", worst)
json.dump({"max_abs_diff": worst}, open("check_composite.json", "w"))
