"""Composite observers: a bank of 13 detectors with gaps log-spaced 0.25..8 riding the same worldline.
The vacuum budget eps is shared: each channel gets eps/13 and uses its strongest admissible touch.
The observer's reading = sum of channel signals. Agreement across 5 velocities (10 pairs) per packet,
compared with single-gap observers (gap 1, strongest touch for the full eps) on the same 5 worldlines."""
import json, warnings
import numpy as np
from sufficiency import signal, agreement, packets
from strongest import s_star
warnings.filterwarnings("ignore")
vels = [-0.6, -0.3, 0.0, 0.3, 0.6]
gaps = list(np.geomspace(0.25, 8.0, 13))
out = []
for eps in [1e-2, 1e-4, 1e-6, 1e-10]:
    sc = {g: s_star(g, eps / len(gaps)) for g in gaps}
    s1 = s_star(1.0, eps)
    agC, agS = [], []
    for (w0, W) in packets:
        comp = [sum(signal(v, g, sc[g], w0, W) for g in gaps) for v in vels]
        single = [signal(v, 1.0, s1, w0, W) for v in vels]
        agC.append(agreement(comp)); agS.append(agreement(single))
    row = {"eps": eps, "agreement_bank": float(np.mean(agC)), "worst_bank": float(np.min(agC)),
           "agreement_single": float(np.mean(agS)), "worst_single": float(np.min(agS)),
           "per_packet_bank": [float(x) for x in agC], "per_packet_single": [float(x) for x in agS]}
    out.append(row)
    print(f"eps={eps:g} bank mean={row['agreement_bank']:.2f} worst={row['worst_bank']:.2f} | single gap 1 mean={row['agreement_single']:.2f} worst={row['worst_single']:.2f}")
    print("   per packet bank  ", [round(x,2) for x in agC])
    print("   per packet single", [round(x,2) for x in agS])
json.dump({"gaps": [float(g) for g in gaps], "velocities": vels, "rows": out}, open("composite.json", "w"), indent=1)
