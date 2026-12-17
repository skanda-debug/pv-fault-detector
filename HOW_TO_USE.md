# Solar AI v2 – what changed, how to use it, how to show it

## 1. What is new

| # | Feature | Where to see it | How it works |
|---|---------|-----------------|--------------|
| 1 | **Physics-informed fault detection** | Live panel (Expected / Actual / Performance), *Explain → Physics check* | Expected power `P = P_STC × G/1000 × (1 + γ(T − 25 °C))`, calibrated on healthy sunny data (5.35 kWp, γ = −0.40 %/°C). String voltage/current balance gives a physics signature (healthy, short, open, mismatch, deficit). If the ML class and physics disagree, the window goes to **Needs manual verification**. |
| 2 | **Predictive maintenance** | *Maintenance* + *Early warnings* | Robust Theil–Sen trend of the performance ratio (PR) of healthy windows, per array and per string, plus voltage drift, string imbalance, recurring faults and a rising degradation share. Warns before PR reaches 85 % and estimates when it will get there. |
| 3 | **Fault severity** | Events table, chips everywhere | Score = 40 % power loss + 25 % fault risk + 20 % duration + 15 % confidence → **Low / Medium / High**. Any confirmed short circuit is High (fire risk). Priority **P1** (24 h), **P2** (7 days), **P3** (next visit). |
| 4 | **Explainable AI (SHAP)** | *Explain* section, PDF | Exact Shapley values over the 12 signals (4,096 model evaluations, in the browser), compared with normal sunny operation, plus a plain-language reason and the most influential single inputs. Global SHAP importance appears after re-exporting (step 3). |
| 5 | **Energy loss estimation** | *Energy loss* | Expected − actual energy per window, in kWh and ₹ (tariff in Settings). Split by decision and by fault type, with a yearly projection (kWp × yearly yield × loss share × tariff). |
| 6 | **Weather-aware classification** | Grey/blue "Weather" windows, cloud animation | Windows below 50 W/m² are "low light – not assessed". If the model says shading/degradation but power still follows the measured sunlight under an unstable sky, the window is treated as **weather, not a fault** (false-positive suppression). |
| 7 | **Maintenance recommendations** | *Maintenance plan*, PDF | Specific steps for each fault type (short circuit, degradation, open circuit, shading, unexplained loss, unknown anomaly), with the affected string, severity, confidence, priority and deadline. |
| 8 | **Fault trend analysis** | *Compare periods*, *Most frequent faults*, *History* | The file is split into 4 periods (dates when timestamps exist). Every analysis is saved in the browser (localStorage) and plotted over time. |
| 9 | **Adaptive confidence** | Bottom row of the timeline, status chips | Confirmed ≥ 90 % **and** physics agrees; Probable ≥ 60 %; otherwise **Needs manual verification**. The threshold rises by 5 points in weak (< 200 W/m²) or unstable sunlight. Uncertain results are never shown as confirmed faults. |
| 10 | **AI anomaly detection** | "Unknown anomaly" class, anomaly score | Isolation Forest on 10 dimensionless physics features (PR, string ratios, temperature-corrected voltage, irradiance-normalised current, variability). Flags patterns outside the 5 known classes. |
| 11 | **Comparative model evaluation** | *Model* | Per-class precision / recall / F1 and confusion matrices. After re-exporting: 7 algorithms (XGBoost, RandomForest, ExtraTrees, HistGradientBoosting, SVM, kNN, LogReg) on an **independent time-blocked validation** (no test window shares a sample with training), and the best one is picked automatically. |
| 12 | **Automated PDF report** | *Download PDF report* | Built in the browser after every analysis: summary numbers, warnings, timeline, energy chart and table, fault events with severity, distribution, maintenance plan, PR trend, period comparison, SHAP explanations of the three most severe events, and method/assumptions. |
| + | **Business value section** | *Value* | The table from your slide, extended to 11 rows, each with the live number from the current analysis. |
| + | **Simulated month demo** | "Try a simulated month" | 30 **simulated** days (marked as simulated everywhere) with passing clouds and a slowly degrading string 2, so features 2, 6 and 8 have something to show. Your sample has neither clouds nor a slow decline. |
| + | **Settings** | Header → Settings | Tariff, currency, sample interval, array size, yearly yield, confidence thresholds. |
| + | **Richer CSV export** | *Download CSV* | Adds decision, severity, priority, physics signature, PR, anomaly score, energy and cost per window. |

Also changed: a colour-blind-safe class palette (checked with a validator), timestamp support in uploaded CSVs, and comma or semicolon separators.

## 2. Folder layout

```
solar-ai/
  index.html              page layout and styles
  js/engine.js            all analysis (ML, physics, weather, anomaly, severity, energy, trends, SHAP)
  js/app.js               page logic          js/charts.js   charts          js/report.js   PDF
  lib/jspdf.umd.min.js    PDF library (bundled, works offline)
  data/model.json meta.json sample.csv selftest.json   from your notebook (unchanged)
  data/physics.json       NEW physics calibration + SHAP baseline (demo, from sample.csv)
  data/anomaly.json       NEW Isolation Forest (demo, from sample.csv)
  data/simulated_month.csv  NEW simulated demo file
  verify_site.py          checks everything and starts a local server
  tools/export_model_v2.py  NEW last cell for your Colab notebook
  tools/build_reference.py  rebuilds the demo physics/anomaly files from sample.csv
  tools/make_simulated_demo.py  rebuilds the simulated month
  tools/tests/            automated tests (engine and browser)
```

## 3. How to use the model (recommended: refresh from your notebook)

The site works as it is. `physics.json` and `anomaly.json` are demo versions built from the 1,500-row sample. To get full-data versions, plus the validated algorithm comparison and global SHAP:

1. Open your training notebook in Google Colab and run all cells.
2. Paste **`tools/export_model_v2.py`** as the last cell (it replaces the old `export_model.py`) and run it. It needs the notebook variables `df, feature_cols, window_size, step_size, X, y, label_map, best_model, grid, results_df, feat_imp, y_test, y_pred`, the same as before.
3. It downloads `solar-ai-data.zip`. Unzip it into `data/` and replace the files there. Keep `simulated_month.csv`.
4. Run `python verify_site.py` (or open it in IDLE and press F5). Every line should say PASS, and the site opens with the green "Matches the notebook model" badge.

## 4. How to run and show the website

* **On your computer:** `python verify_site.py` starts a local server and opens the site. Opening `index.html` by double-click does **not** work, because browsers block `fetch` from `file://`.
* **On the web, free:** upload the whole folder to GitHub Pages, Netlify or Vercel. It is a static site with no server code.

**Demo script for evaluators (about 5 minutes):**

1. Open the site. Point at the green badge: the browser reproduces the notebook's model exactly.
2. Press **Play**. The panel scans window by window and shows expected vs actual power and the decision status.
3. Scroll to **Results**. Show the 4 high-severity faults, the early warnings and the events table. Point out the **unexplained power loss** event: the dataset labels it Normal, but output is about 95 % below what the physics expects, so it is flagged for verification. This is exactly what physics-informed detection is for.
4. Click **Explain** on the short-circuit event: the voltage difference and power difference drive the decision, and physics confirms a voltage collapse on string 2.
5. **Energy loss:** kWh and ₹ lost, and the yearly projection.
6. Click **Try a simulated month**. Show the cloud windows labelled *Weather-related, not a fault* (false positives removed), the declining string 2 trend, and the warning of when it will reach 85 %.
7. **Model:** per-class precision, recall and F1, the confusion matrices and the detection layers.
8. **Value:** the business table filled with live numbers.
9. **Download PDF report** to hand in as the maintenance record.

## 5. Honest limits (say these if asked)

* The demo physics calibration and anomaly detector come from 1,500 sample rows. Re-run step 3 for full-data versions. The anomaly detector in particular flags cloudy windows in the simulated month, because the sample contains no clouds.
* The notebook accuracy (99.8 %) uses a random split of overlapping windows, so it is an upper bound. The v2 export adds an independent time-blocked validation.
* The sample interval is not stored in the dataset. The default is 1 s; set the real value in Settings, or add a `timestamp` column.
* Severity weights and thresholds are engineering rules of thumb, not fitted values. All of them are shown in the PDF.
* The simulated month is generated from the physics model, not measured.
