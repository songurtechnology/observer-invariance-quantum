"""Independent check of every signal in S1 with the closed form
int exp(-tau^2/2s^2) e^{i Om tau} exp(-D^2 tau^2/2W^2) cos(w0 D tau) dtau
  = (1/2) sum_{+-} sqrt(2 pi / alpha) exp(-(Om +- w0 D)^2 / (2 alpha)),  alpha = 1/s^2 + D^2/W^2."""
import json, numpy as np
R = json.load(open("sufficiency.json"))
obs = R["S1_inert_agreement_s5"]["observers"]; s = 5.0; ZERO = 1e-28
worst = 0.0; n = 0
for row in R["S1_inert_agreement_s5"]["rows"]:
    for (v, Om), num in zip(obs, row["signals"]):
        D = np.sqrt((1 - v) / (1 + v)); al = 1 / s**2 + D**2 / row["W"]**2
        amp = 0.5 * np.sqrt(2 * np.pi / al) * (np.exp(-(Om + row["w0"] * D)**2 / (2 * al)) + np.exp(-(Om - row["w0"] * D)**2 / (2 * al)))
        ex = max(amp**2, ZERO)
        if ex > 1e-20:
            worst = max(worst, abs(num - ex) / ex); n += 1
        elif not (num <= 1e-20):
            print("mismatch at tiny value", v, Om, row, num, ex)
print("checked", n, "signals above 1e-20; worst relative error", worst)
json.dump({"checked": n, "worst_rel_err": worst}, open("check_sufficiency.json", "w"))
