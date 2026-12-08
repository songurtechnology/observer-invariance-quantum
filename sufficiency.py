"""Sufficiency test: do vacuum-inert observers agree on non-empty states?

State: coherent state of the massless scalar field with classical profile
    phi_cl(t, x) = A g(t - x) cos(w0 (t - x)),  g(u) = exp(-u^2 / (2 W^2)),
a right-moving packet that is an exact solution of the 3+1 wave equation (independent of y, z).
Observer: detector with gap Omega on an inertial worldline with velocity v along x, Gaussian touch
    chi(tau) = exp(-tau^2 / (2 s^2)), centred when the packet passes (tau = 0 at x = 0, t = 0).
To second order, for a coherent state the click probability is (vacuum part) + (signal part):
    P = P_vac + lambda^2 |int chi(tau) e^{i Omega tau} phi_cl(x(tau)) dtau|^2.
Along the worldline t - x = D tau with Doppler factor D = sqrt((1 - v) / (1 + v)).
Agreement between two observers on a packet = their signals lie within a factor 10 of each other;
this does not depend on the packet's amplitude A (set to 1).
"""
import json, warnings
import numpy as np
from udw import G_inertial, G_accel
warnings.filterwarnings("ignore")
TWO_PI = 2 * np.pi
tau = np.linspace(-200, 200, 80001)
ZERO = 1e-28


def chi_hat_gauss(nu, s):
    return s * np.sqrt(TWO_PI) * np.exp(-(s * nu) ** 2 / 2)


def floor(Gfun, Om, s):
    w = np.linspace(-80, 80, 160001)
    return float(np.trapezoid(Gfun(w) * np.abs(chi_hat_gauss(Om + w, s)) ** 2 / TWO_PI, w))


def signal(v, Om, s, w0, W):
    D = np.sqrt((1 - v) / (1 + v))
    u = D * tau
    phi = np.exp(-u ** 2 / (2 * W ** 2)) * np.cos(w0 * u)
    chi = np.exp(-tau ** 2 / (2 * s ** 2))
    amp = np.trapezoid(chi * np.exp(1j * Om * tau) * phi, tau)
    # |amp| below ~1e-14 is under double-precision roundoff of this quadrature (terms of size ~10 cancel):
    # report such signals as one common 'zero' value, so that two observers who both see nothing agree.
    return max(float(abs(amp) ** 2), ZERO)


observers = [(v, Om) for v in [-0.6, -0.3, 0.0, 0.3, 0.6] for Om in [0.5, 1.0, 2.0]]
packets = [(w0, W) for w0 in [0.5, 1.0, 2.0, 4.0] for W in [10.0, 1.0]]


def agreement(sig):
    """Fraction of observer pairs whose signals are within a factor 10 (amplitude-independent)."""
    L = np.log10(np.array(sig))
    n = len(L); ok = tot = 0
    for i in range(n):
        for j in range(i + 1, n):
            ok += abs(L[i] - L[j]) < 1.0; tot += 1
    return ok / tot


def main():
    R = {}
    # --- S1: 15 inert observers, 8 packets, touch length s = 5
    s_ref = 5.0
    S1 = []
    for (w0, W) in packets:
        sig = [signal(v, Om, s_ref, w0, W) for (v, Om) in observers]
        S1.append({"w0": w0, "W": W, "agreement": agreement(sig),
                   "max_over_min": float(max(sig) / min(sig)), "n_zero": int(sum(x <= ZERO for x in sig)),
                   "signals": sig})
        print(f"S1 w0={w0} W={W} agreement={S1[-1]['agreement']:.2f} max/min={S1[-1]['max_over_min']:.2e} zero={S1[-1]['n_zero']}")
    R["S1_inert_agreement_s5"] = {"observers": observers, "rows": S1}

    # --- S2: trade-off between agreement on packets and the vacuum floor, as the touch gets shorter
    tr = []
    for s in [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
        ags = []
        for (w0, W) in packets:
            ags.append(agreement([signal(v, Om, s, w0, W) for (v, Om) in observers]))
        floors = [floor(G_inertial, Om, s) for (v, Om) in observers]
        tr.append({"s": s, "mean_agreement": float(np.mean(ags)), "min_agreement": float(np.min(ags)),
                   "mean_vacuum_floor": float(np.mean(floors)), "max_vacuum_floor": float(np.max(floors))})
        print("S2", tr[-1])
    R["S2_tradeoff"] = tr

    # --- S3: contrast with uniformly accelerated observers (a = 1), same Gaussian touches, in the vacuum
    acc = []
    for Om in [0.5, 1.0, 2.0]:
        for s in [5.0, 20.0]:
            acc.append({"Omega": Om, "s": s, "vacuum_clicks_accel": floor(lambda w: G_accel(w, 1.0), Om, s),
                        "vacuum_clicks_inertial": floor(G_inertial, Om, s)})
            print("S3", acc[-1])
    R["S3_accel_vacuum"] = acc
    json.dump(R, open("sufficiency.json", "w"), indent=1)
    print("saved")



if __name__ == "__main__":
    main()
