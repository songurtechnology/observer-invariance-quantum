"""Does 'touch as hard as you can while staying inert' restore agreement?

Same field, packets and 15 inertial observers as sufficiency.py (Gaussian touch of width s).
Vacuum budget eps: an observer's touch is admissible when its vacuum trace <= eps.
Rule A (fixed touch): every observer uses the same width s_A, the shortest one for which ALL 15 observers stay
                      within eps (the common touch that a budget allows).
Rule B (strongest inert touch): each observer uses ITS OWN shortest admissible width s*(Omega, eps).
Both rules respect the same budget eps. Compare pairwise agreement (signals within a factor 10).
Also report coverage: an observer covers a packet when the packet's Doppler-shifted band
[D w0 - 2 D / W, D w0 + 2 D / W] lies inside its window [Omega - 2 / s, Omega + 2 / s].
"""
import json, warnings
import numpy as np
from scipy.optimize import brentq
from sufficiency import signal, floor, agreement, observers, packets
from udw import G_inertial
warnings.filterwarnings("ignore")


def s_star(Om, eps):
    """Shortest Gaussian width with vacuum trace <= eps (trace decreases monotonically with s)."""
    f = lambda ls: np.log(floor(G_inertial, Om, np.exp(ls))) - np.log(eps)
    lo, hi = np.log(0.05), np.log(60.0)
    if f(lo) <= 0:
        return float(np.exp(lo))
    return float(np.exp(brentq(f, lo, hi, xtol=1e-6)))


def covers(v, Om, s, w0, W):
    D = np.sqrt((1 - v) / (1 + v))
    return (D * w0 - 2 * D / W >= Om - 2 / s) and (D * w0 + 2 * D / W <= Om + 2 / s)


def main():
    out = []
    for eps in [1e-2, 1e-3, 1e-4, 1e-6, 1e-10]:
        stars = {Om: s_star(Om, eps) for Om in [0.5, 1.0, 2.0]}
        sA = max(stars.values())                      # the common width every observer can afford
        agA, agB, covB, covA = [], [], [], []
        for (w0, W) in packets:
            sigA = [signal(v, Om, sA, w0, W) for (v, Om) in observers]
            sigB = [signal(v, Om, stars[Om], w0, W) for (v, Om) in observers]
            agA.append(agreement(sigA)); agB.append(agreement(sigB))
            covA.append(int(sum(covers(v, Om, sA, w0, W) for (v, Om) in observers)))
            covB.append(int(sum(covers(v, Om, stars[Om], w0, W) for (v, Om) in observers)))
        row = {"eps": eps, "s_star": stars, "s_fixed": sA,
               "agreement_fixed": float(np.mean(agA)), "agreement_strongest": float(np.mean(agB)),
               "worst_fixed": float(np.min(agA)), "worst_strongest": float(np.min(agB)),
               "per_packet_fixed": agA, "per_packet_strongest": agB,
               "covering_observers_fixed": covA, "covering_observers_strongest": covB}
        out.append(row)
        print(f"eps={eps:g}  s*={ {k: round(v,2) for k,v in stars.items()} }  fixed s={sA:.2f}  "
              f"agree fixed={row['agreement_fixed']:.2f} strongest={row['agreement_strongest']:.2f}  "
              f"worst {row['worst_fixed']:.2f}/{row['worst_strongest']:.2f}  cover fixed={sum(covA)} strongest={sum(covB)}")

    # agreement restricted to covering observers (does coverage predict agreement?)
    cov_rows = []
    for eps in [1e-2, 1e-4, 1e-10]:
        stars = {Om: s_star(Om, eps) for Om in [0.5, 1.0, 2.0]}
        for (w0, W) in packets:
            sig = []; cov = []
            for (v, Om) in observers:
                sig.append(signal(v, Om, stars[Om], w0, W)); cov.append(bool(covers(v, Om, stars[Om], w0, W)))
            sc = [x for x, c in zip(sig, cov) if c]
            cov_rows.append({"eps": eps, "w0": w0, "W": W, "n_cover": len(sc),
                             "agreement_covering": agreement(sc) if len(sc) >= 2 else None,
                             "agreement_all": agreement(sig)})
    json.dump({"rules": out, "coverage": cov_rows}, open("strongest.json", "w"), indent=1)
    for r in cov_rows:
        print(r)



if __name__ == "__main__":
    main()
