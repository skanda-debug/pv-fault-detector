# Solar AI – PV fault detection and maintenance

Static website that classifies photovoltaic faults from electrical readings in the browser, checks every
decision against PV physics, and turns the result into severity, energy and cost losses, early warnings,
SHAP explanations, a maintenance plan and a PDF report. See **HOW_TO_USE.md** for the full feature list,
how to refresh the model from Colab (`tools/export_model_v2.py`) and a demo script.

Run locally: `python verify_site.py` (checks everything and opens the site). Deploys to Vercel as-is (no build step).
