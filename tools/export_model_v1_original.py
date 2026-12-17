# Paste this as the LAST cell of your Colab notebook (after the feature-importance and save cells).
# It writes everything the website needs into /content/data and downloads solar-ai-data.zip.
import json, os, shutil
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

OUT = "/content/data"; os.makedirs(OUT, exist_ok=True)
g9 = lambda v: float(f"{v:.9g}")          # 9 significant digits round-trips float32 exactly
jd = lambda o: o.item() if hasattr(o, "item") else str(o)

# 1) Model: flatten the XGBoost trees into compact arrays (leaf value is stored in "c", leaf has l = -1)
raw = json.loads(best_model.get_booster().save_raw("json"))
gb = raw["learner"]["gradient_booster"]["model"]
T = [{"f": t["split_indices"], "c": [g9(v) for v in t["split_conditions"]],
      "l": t["left_children"], "r": t["right_children"], "d": t["default_left"]} for t in gb["trees"]]
n_classes = len(np.unique(y))
# XGBoost 3.1+ stores a per-class starting score (base_score is a list); older versions store one number.
bs = str(raw["learner"]["learner_model_param"]["base_score"]).strip()
b = json.loads(bs) if bs.startswith("[") else [float(bs)] * n_classes
json.dump({"n": n_classes, "t": gb["tree_info"], "b": b, "T": T}, open(f"{OUT}/model.json", "w"), separators=(",", ":"))

# 2) Metadata for the Model section (real numbers from your notebook run)
labels = sorted(np.unique(y))
meta = {
  "labels": {int(k): v for k, v in label_map.items()},
  "feature_columns": X.columns.tolist(), "window": window_size, "step": step_size, "n_trees": len(T),
  "params": grid.best_params_,
  "metrics": {"accuracy": accuracy_score(y_test, y_pred),
              "macro_f1": f1_score(y_test, y_pred, average="macro"),
              "weighted_f1": f1_score(y_test, y_pred, average="weighted")},
  "confusion": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
  "comparison": results_df.to_dict("records"),
  "top_features": feat_imp.to_dict("records"),
}
json.dump(meta, open(f"{OUT}/meta.json", "w"), default=jd)

# 3) Sample file + expected predictions, so the website can prove it reproduces this notebook
# Demo sample: a 300-row stretch around the first occurrence of each class, stitched together
parts = []
for cls in [0, 1, 2, 3, 4]:
    i0 = int(np.argmax(df["label"].values == cls)); a = max(0, i0 - 100)
    parts.append(df.iloc[a:a + 300])
sl = pd.concat(parts).reset_index(drop=True)
sl[["vdc1", "vdc2", "idc1", "idc2", "irr", "pvt", "label"]].to_csv(f"{OUT}/sample.csv", index=False)
Xs = sl[feature_cols].rolling(window=window_size, step=step_size).agg(["mean", "std", "min", "max"])
Xs.columns = [f"{c}_{st}" for c, st in Xs.columns]
Xs = Xs.dropna()[X.columns]
P = best_model.predict_proba(Xs)
json.dump({"pred": P.argmax(1).tolist(), "proba": np.round(P, 6).tolist()}, open(f"{OUT}/selftest.json", "w"))

shutil.make_archive("/content/solar-ai-data", "zip", OUT)
from google.colab import files; files.download("/content/solar-ai-data.zip")
print("model.json MB:", round(os.path.getsize(f"{OUT}/model.json") / 1e6, 1))
