"""All numbers of paper 2. Run: python3 experiments.py  -> results.json"""
import json, warnings
import numpy as np
from udw import (G_inertial, G_accel, rate_accel_exact, excitation_probability,
                 rate_general, sigma2_accel, sigma2_circular, sigma2_inertial_moving)
warnings.filterwarnings("ignore")
R = {}

# --- E0: validation of the stationary-rate method against the closed form (uniform acceleration)
val = []
for a in [0.5, 1, 2, 4]:
    for Om in [0.5, 1, 2]:
        r, _ = rate_general(Om, sigma2_accel(a), -1.0)
        ex = rate_accel_exact(Om, a)
        val.append({"a": a, "Omega": Om, "numeric": r, "exact": ex, "rel_err": abs(r - ex) / ex})
R["E0_validation"] = val
print("E0 max rel err", max(v["rel_err"] for v in val))

# --- E1: trace left by one touch as the touch lasts longer (Omega = 1, a = 1, ramps s = 5)
Om, a, s = 1.0, 1.0, 5.0
Ts = [0, 10, 20, 40, 60, 80, 100]
e1 = []
for T in Ts:
    pi = excitation_probability(G_inertial, Om, T, s)
    pa = excitation_probability(lambda w: G_accel(w, a), Om, T, s)
    e1.append({"T": T, "P_inertial": pi, "P_accel": pa})
    print("E1", T, pi, pa)
slope = (e1[-1]["P_accel"] - e1[-3]["P_accel"]) / (Ts[-1] - Ts[-3])
R["E1_trace_vs_duration"] = {"Omega": Om, "a": a, "ramp": s, "rows": e1,
                             "accel_slope_last": slope, "accel_rate_exact": rate_accel_exact(Om, a)}
print("E1 slope", slope, "exact", rate_accel_exact(Om, a))

# --- E2: Reeh-Schlieder floor: inertial trace vs smoothness of switching (plateau T = 20)
e2 = []
for s_ in [1, 2, 4, 8, 16]:
    p = excitation_probability(G_inertial, 1.0, 20.0, float(s_))
    e2.append({"ramp": s_, "P_inertial": p})
    print("E2", s_, p)
R["E2_inertial_floor_vs_ramp"] = e2

# --- E3: stationary trace rates (= false-positive rates) for several observers, Omega = 1
e3 = []
for v in [0.0, 0.5, 0.9, 0.99]:
    r, _ = rate_general(1.0, sigma2_inertial_moving(v), 0.0)
    e3.append({"observer": f"inertial, speed {v}", "kind": "inertial", "rate": r})
for a_ in [0.5, 1.0, 2.0]:
    e3.append({"observer": f"uniform acceleration a = {a_}", "kind": "linear", "a": a_,
               "rate": rate_accel_exact(1.0, a_)})
for v in [0.3, 0.6, 0.9]:
    for a_ in [0.5, 1.0, 2.0]:
        g = 1 / np.sqrt(1 - v ** 2)
        Rad = g ** 2 * v ** 2 / a_            # proper acceleration a = gamma^2 v^2 / R
        r, err = rate_general(1.0, sigma2_circular(Rad, v), 1 / g ** 2 - 1)
        e3.append({"observer": f"circular, speed {v}, a = {a_}", "kind": "circular", "v": v, "a": a_,
                   "radius": Rad, "rate": r, "quad_err": err,
                   "linear_rate_same_a": rate_accel_exact(1.0, a_)})
        print("E3 circ", v, a_, r, rate_accel_exact(1.0, a_))
R["E3_rates"] = e3

json.dump(R, open("results.json", "w"), indent=1)
print("saved")
