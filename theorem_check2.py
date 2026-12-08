"""Covariance theorem for packets without zero-frequency content: f = d/du [Gaussian x cos], so int f du = 0.
Closed-form channel amplitude (Gaussian switching):
 a = 1/2 sqrt(2pi/al) [ e^{-b1^2/2al} (i w0 - (D/W^2) i b1/al) + e^{-b2^2/2al} (-i w0 - (D/W^2) i b2/al) ],
 al = 1/s^2 + D^2/W^2, b1 = Om + w0 D, b2 = Om - w0 D.
Checked against direct quadrature, then the bank law R_v = D^-2 R_0 is tested as the bank's lower edge moves."""
import numpy as np, json
from sufficiency import packets
from strongest import s_star
def amp(D, Om, s, w0, W):
    al = 1 / s**2 + D**2 / W**2; b1 = Om + w0 * D; b2 = Om - w0 * D
    pre = 0.5 * np.sqrt(2 * np.pi / al)
    return pre * (np.exp(-b1**2 / (2 * al)) * (1j * w0 - (D / W**2) * 1j * b1 / al)
                  + np.exp(-b2**2 / (2 * al)) * (-1j * w0 - (D / W**2) * 1j * b2 / al))
def main():
    # direct quadrature check of the closed form
    tau = np.linspace(-300, 300, 300001)
    worst_cf = 0
    for (D, Om, s, w0, W) in [(0.5, 1, 2, 1, 10), (2, 0.7, 3, 2, 1), (1, 3, 0.5, 4, 1), (1.36, 1, 5, 0.5, 10)]:
        u = D * tau
        fp = np.exp(-u**2 / (2 * W**2)) * (-(u / W**2) * np.cos(w0 * u) - w0 * np.sin(w0 * u))
        num = np.trapezoid(np.exp(-tau**2 / (2 * s**2)) * np.exp(1j * Om * tau) * fp, tau)
        cf = amp(D, Om, s, w0, W)
        worst_cf = max(worst_cf, abs(num - cf) / abs(cf))
    print("closed form vs quadrature, worst relative difference:", worst_cf)
    vels = [-0.6, -0.3, 0.0, 0.3, 0.6]; Dv = {v: np.sqrt((1 - v) / (1 + v)) for v in vels}
    res = {}
    for lo in [1e-3, 1e-6, 1e-9]:
        worst = 0
        for eps in [1e-2, 1e-6, 1e-10]:
            c = s_star(1.0, eps)
            gaps = np.geomspace(lo, 1e3, int(800 * np.log10(1e3 / lo)))
            for (w0, W) in packets:
                R = {v: np.sum(np.abs(amp(Dv[v], gaps, c / gaps, w0, W))**2) for v in vels}
                worst = max(worst, max(abs(R[v] / R[0.0] * Dv[v]**2 - 1) for v in vels))
        res[str(lo)] = float(worst)
        print("bank from", lo, ": worst deviation from R_v = D^-2 R_0 over 3 budgets x 8 packets x 5 observers:", worst)
    json.dump({"closed_form_vs_quadrature": float(worst_cf), "bank_lower_edge_scan": res}, open("theorem_check2.json", "w"), indent=1)

if __name__ == "__main__":
    main()
