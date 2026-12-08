"""Numerical check of the covariance theorem.
(1) Scale invariance: vacuum trace of an inertial Gaussian-switched detector depends only on s*Omega.
(2) Dense log-uniform bank of strongest-inert channels: R_v / R_0 = D_v^{-2} for every packet.
(3) Single-gap strongest-inert observers: worst-case reading ratio grows without bound as eps -> 0.
(2b) For packets with zero-frequency content the finite bank deviates from the law; the deviation shrinks slowly as the lower edge moves down."""
import json, numpy as np, warnings
from sufficiency import floor, packets
from strongest import s_star
from udw import G_inertial
warnings.filterwarnings("ignore")
out = {}
# (1)
sc = []
for c in [0.5, 1.0, 2.0, 4.0]:
    vals = [floor(G_inertial, Om, c / Om) for Om in [0.5, 1.0, 2.0, 4.0]]
    sc.append({"c": c, "traces": vals, "spread": float(max(vals) / min(vals) - 1)})
    print("scale invariance c =", c, "relative spread", sc[-1]["spread"])
out["scale_invariance"] = sc

# closed-form channel amplitude for Gaussian switching and Gaussian packet (validated in check_sufficiency.py)
def amp2(D, Om, s, w0, W):
    al = 1 / s**2 + D**2 / W**2
    a = 0.5 * np.sqrt(2 * np.pi / al) * (np.exp(-(Om + w0 * D)**2 / (2 * al)) + np.exp(-(Om - w0 * D)**2 / (2 * al)))
    return a * a

vels = [-0.6, -0.3, 0.0, 0.3, 0.6]
Dv = {v: np.sqrt((1 - v) / (1 + v)) for v in vels}
rows = []
for eps in [1e-2, 1e-6, 1e-10]:
    c = s_star(1.0, eps) * 1.0            # s* = c / Omega
    gaps = np.geomspace(1e-3, 1e3, 4001)  # dense, wide log-uniform bank
    for (w0, W) in packets:
        R = {v: float(np.sum([amp2(Dv[v], g, c / g, w0, W) for g in gaps])) for v in vels}
        dev = max(abs(R[v] / R[0.0] * Dv[v]**2 - 1) for v in vels)
        rows.append({"eps": eps, "w0": w0, "W": W, "max_rel_dev_from_D^-2": dev,
                     "extreme_ratio": R[-0.6] / R[0.6]})
    print("eps", eps, "max deviation from R_v = D^-2 R_0:", max(r["max_rel_dev_from_D^-2"] for r in rows if r["eps"] == eps),
          " extreme ratio range:", min(r["extreme_ratio"] for r in rows if r["eps"] == eps), max(r["extreme_ratio"] for r in rows if r["eps"] == eps))
out["dense_bank"] = rows

# (3) single gap
sg = []
for eps in [1e-2, 1e-4, 1e-6, 1e-10, 1e-20]:
    s = s_star(1.0, eps)
    worst = 0
    for (w0, W) in packets:
        r = [amp2(Dv[v], 1.0, s, w0, W) for v in vels]
        worst = max(worst, max(r) / max(min(r), 1e-300))
    sg.append({"eps": eps, "s": s, "worst_ratio": worst})
    print("single gap eps", eps, "s*", round(s, 2), "worst reading ratio", f"{worst:.2e}")
out["single_gap"] = sg
# (2b) lower-edge scan of the dense bank for these packets, which have zero-frequency content
edge = {}
for lo in [1e-3, 1e-6, 1e-9]:
    worst = 0
    for eps in [1e-2, 1e-6, 1e-10]:
        c = s_star(1.0, eps)
        gaps = np.geomspace(lo, 1e3, int(800 * np.log10(1e3 / lo)))
        for (w0, W) in packets:
            R = {v: float(np.sum(amp2(Dv[v], gaps, c / gaps, w0, W))) for v in vels}
            worst = max(worst, max(abs(R[v] / R[0.0] * Dv[v]**2 - 1) for v in vels))
    edge[str(lo)] = float(worst)
    print("bank lower edge", lo, "worst deviation from R_v = D^-2 R_0:", worst)
out["dense_bank_lower_edge_scan"] = edge
json.dump(out, open("theorem_check.json", "w"), indent=1)
