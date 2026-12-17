"""Creates data/simulated_month.csv: a SIMULATED 30-day file (1 row per minute, 08:00-16:00) built from the
calibrated physics model. It contains passing clouds and a slow 0 -> 9 % current loss on string 2, so the
weather-aware, trend and early-warning features have something to show. It is not measured data."""
import json, os, numpy as np, pandas as pd
here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
ph = json.load(open(os.path.join(here, "physics.json")))
rng = np.random.default_rng(7)
rows = []
for day in range(30):
    t = pd.date_range(f"2026-11-{day+1:02d} 08:00", periods=480, freq="min")
    h = (t.hour + t.minute / 60).values
    clear = 1000 * np.clip(np.sin(np.pi * (h - 6) / 12), 0, None) ** 1.2
    cloud = np.ones_like(h)
    if day % 3 == 1:                                   # every third day: passing clouds
        for c in rng.uniform(9, 15, 6):
            cloud *= 1 - 0.55 * np.exp(-((h - c) / rng.uniform(0.08, 0.25)) ** 2)
    g = clear * cloud + rng.normal(0, 2, len(h))
    T = 28 + 0.025 * g + rng.normal(0, 0.15, len(h))
    deg2 = 0.09 * day / 29                             # slow degradation of string 2
    vt = 1 + ph["beta"] * (T - 25)
    i1 = ph["i_ref"][0] * g / 1000 + rng.normal(0, .05, len(h))
    i2 = ph["i_ref"][1] * g / 1000 * (1 - deg2) + rng.normal(0, .05, len(h))
    v1 = ph["v_ref"][0] * vt * (1 + 0.004 * np.log(np.maximum(g, 1) / 1000)) + rng.normal(0, 1.5, len(h))
    v2 = ph["v_ref"][1] * vt * (1 + 0.004 * np.log(np.maximum(g, 1) / 1000)) + rng.normal(0, 1.5, len(h))
    rows.append(pd.DataFrame({"timestamp": t.strftime("%Y-%m-%dT%H:%M:%S"), "vdc1": v1.round(3), "vdc2": v2.round(3),
                              "idc1": i1.round(4), "idc2": i2.round(4), "irr": g.round(3), "pvt": T.round(3)}))
pd.concat(rows).to_csv(os.path.join(here, "simulated_month.csv"), index=False)
print("rows", sum(len(r) for r in rows))
