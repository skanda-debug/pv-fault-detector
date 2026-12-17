"""Builds the DEMO data/physics.json and data/anomaly.json from data/sample.csv.
Run from the solar-ai folder:  python tools/build_reference.py
The Colab cell export_model_v2.py builds better versions of both files from the full training data."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_model_v2 import (calibrate_physics, anomaly_matrix, export_isolation_forest, add_signals, SIG, G_CAL, g9)

here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
meta = json.load(open(os.path.join(here, "meta.json")))
W, ST, cols = meta["window"], meta["step"], meta["feature_columns"]
d = pd.read_csv(os.path.join(here, "sample.csv"))
SEG = 300                                   # sample.csv = 5 stitched 300-row stretches
ends = [e for e in range(W - 1, len(d), 8) if (e - W + 1) // SEG == e // SEG]   # windows that stay inside one stretch

phys = calibrate_physics(d)
s = add_signals(d)
B = []
for e in ends:
    w = s.iloc[e - W + 1:e + 1]
    if (w.label == 0).all() and w.irr.min() >= G_CAL:
        B.append(np.array([w[c].agg(st) if st != "std" else w[c].std(ddof=1) for c, st in (f.rsplit("_", 1) for f in cols)]))
phys["baseline"] = [g9(v) for v in np.median(np.array(B), axis=0)]
phys["n_baseline"] = len(B)
phys["source"] = "demo: sample.csv (1,500 rows). Re-run export_model_v2.py in Colab for a full-data calibration"
json.dump(phys, open(os.path.join(here, "physics.json"), "w"), indent=1)

F, kept = anomaly_matrix(d, phys, W, ST, ends)
an = export_isolation_forest(F)
an["source"] = f"demo: {len(F)} windows of sample.csv. Re-run export_model_v2.py in Colab to train on the full dataset"
json.dump(an, open(os.path.join(here, "anomaly.json"), "w"), separators=(",", ":"))
print(f"physics: {phys['p_stc']/1000:.3f} kWp, gamma {phys['gamma']:.5f} ({phys['gamma_source']}), "
      f"v_ref {phys['v_ref']}, i_ref {phys['i_ref']}, baseline from {len(B)} windows")
print(f"anomaly: {len(F)} training windows, threshold {an['thr']:.3f}, train p50 {an['train']['p50']:.3f}")
