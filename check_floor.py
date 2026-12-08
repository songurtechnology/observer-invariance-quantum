"""Independent check of E2 (inertial floor): analytic Fourier transform of the switching,
chi_T = U(t) - U(t - T - s), chi_hat = (1 - e^{-i nu (T+s)}) * FT(U')(nu) / (i nu),
U' = (pi/2s) sin(pi (t+s)/s) on [-s, 0]; integral over omega done with adaptive quadrature."""
import numpy as np, json
from scipy import integrate
def FT_Up(nu, s):
    # int_{-s}^0 (pi/(2s)) sin(pi (t+s)/s) e^{-i nu t} dt, closed form
    k = np.pi / s
    # substitute u = t + s in [0, s]: e^{-i nu (u - s)} = e^{i nu s} e^{-i nu u}
    # int_0^s sin(k u) e^{-i nu u} du = k (1 + e^{-i nu s}) / (k^2 - nu^2)  (using sin(k s)=0, cos(k s)=-1)
    return (np.pi / (2 * s)) * np.exp(1j * nu * s) * k * (1 + np.exp(-1j * nu * s)) / (k ** 2 - nu ** 2)
def chi_hat(nu, T, s):
    return (1 - np.exp(-1j * nu * (T + s))) * FT_Up(nu, s) / (1j * nu)
def P_inertial(Om, T, s):
    f = lambda w: (w / (2 * np.pi)) * abs(chi_hat(Om + w, T, s)) ** 2 / (2 * np.pi)
    tot = 0.0
    edges = np.concatenate([np.linspace(0, 200, 4001), [np.inf]])
    for a, b in zip(edges[:-1], edges[1:]):
        v, _ = integrate.quad(f, a, b, limit=200)
        tot += v
    return tot
res = json.load(open("results.json"))
out = []
for r in res["E2_inertial_floor_vs_ramp"]:
    p = P_inertial(1.0, 20.0, float(r["ramp"]))
    out.append({"ramp": r["ramp"], "grid": r["P_inertial"], "analytic": p, "rel": abs(p - r["P_inertial"]) / p})
    print(out[-1])
for row in res["E1_trace_vs_duration"]["rows"]:
    p = P_inertial(1.0, float(row["T"]), 5.0)
    print("E1 inertial T", row["T"], "grid", row["P_inertial"], "analytic", p, "rel", abs(p - row["P_inertial"]) / p)
json.dump(out, open("check_floor.json", "w"), indent=1)
