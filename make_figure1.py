"""Figure 1 of paper 2: trace left by a touch versus plateau length T (results.json, E1)."""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
e = json.load(open("results.json"))["E1_trace_vs_duration"]
T = [r["T"] for r in e["rows"]]; Pi = [r["P_inertial"] for r in e["rows"]]; Pa = [r["P_accel"] for r in e["rows"]]
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.plot(T, Pa, "o-", color="#c0392b", label="uniformly accelerated, a = 1")
ax.plot(T, Pi, "s-", color="#2c6fbb", label="inertial")
ax.set_yscale("log"); ax.set_xlabel("plateau length T"); ax.set_ylabel(r"trace $N_{\rm trace} = P_{\rm exc}$")
ax.text(62, 0.0125, f"slope {e['accel_slope_last']:.4e}\nUnruh rate {e['accel_rate_exact']:.4e}", fontsize=8, color="#c0392b")
ax.legend(fontsize=8, loc="center right", frameon=False); ax.grid(alpha=0.25, which="both")
fig.tight_layout(); fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "Figure1_trace.pdf")
