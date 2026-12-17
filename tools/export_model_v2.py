# =====================================================================================
# Solar AI - export cell, version 2.
# Paste this as the LAST cell of your Colab notebook (after training, feature importance
# and the save cells). It replaces the old export_model.py.
#
# It writes everything the website needs into /content/data and downloads solar-ai-data.zip:
#   model.json     XGBoost trees for in-browser prediction                (same format as v1)
#   meta.json      labels, features, metrics + NEW: per-class precision/recall/F1,
#                  independent (time-blocked) validation of 7 algorithms with confusion
#                  matrices, best model, and global SHAP importance
#   sample.csv     demo file                                              (same as v1)
#   selftest.json  notebook predictions on sample.csv                     (same as v1)
#   physics.json   NEW: PV physics calibration (array rating, temperature coefficient,
#                  string reference voltage/current) + Normal baseline for explanations
#   anomaly.json   NEW: Isolation Forest trained on all training windows, exported as trees
#
# Notebook variables it uses: df, feature_cols, window_size, step_size, X, y, label_map,
# best_model, grid, results_df, feat_imp, y_test, y_pred.
# The website runs without physics.json / anomaly.json too (it ships with demo versions
# built from sample.csv), but the versions made here from the full dataset are better.
# =====================================================================================
import json, os, shutil, time, math
import numpy as np, pandas as pd

BASE = ["vdc1", "vdc2", "idc1", "idc2", "irr", "pvt"]
SIG = BASE + ["pdc1", "pdc2", "pdc_total", "vdc_diff", "idc_diff", "pdc_diff"]
G_MIN = 50.0            # W/m2. Below this a window is "low light" and is not judged by physics
G_CAL = 500.0           # W/m2. Only Normal rows above this are used for calibration
GAMMA_DEFAULT = -0.004  # power temperature coefficient (1/degC), typical crystalline silicon
BETA_DEFAULT = -0.0035  # voltage temperature coefficient (1/degC)
ANOM_FEATURES = ["pr", "pr1", "pr2", "vr1", "vr2", "ir1", "ir2", "cv_p1", "cv_p2", "cv_irr"]

g9 = lambda v: float(f"{v:.9g}")
jd = lambda o: o.item() if hasattr(o, "item") else str(o)


def add_signals(d):
    """Derived electrical signals (same formulas as the website)."""
    d = d.copy()
    d["pdc1"] = d.vdc1 * d.idc1
    d["pdc2"] = d.vdc2 * d.idc2
    d["pdc_total"] = d.pdc1 + d.pdc2
    d["vdc_diff"] = d.vdc1 - d.vdc2
    d["idc_diff"] = d.idc1 - d.idc2
    d["pdc_diff"] = d.pdc1 - d.pdc2
    return d


def window_ends(n, W, ST):
    return list(range(math.ceil((W - 1) / ST) * ST, n, ST))


def calibrate_physics(d):
    """Fit the PV model P = P_stc * G/1000 * (1 + gamma (T - 25)) on healthy, sunny rows."""
    d = add_signals(d)
    m = np.isfinite(d[BASE]).all(axis=1) & (d.irr >= G_CAL)
    if "label" in d:
        m &= d.label == 0
    h = d[m]
    if len(h) < 20:
        raise ValueError("Not enough Normal rows above %d W/m2 to calibrate physics" % G_CAL)
    y = h.pdc_total / (h.irr / 1000.0)
    gamma, how = GAMMA_DEFAULT, "default (typical crystalline silicon)"
    if h.pvt.max() - h.pvt.min() >= 10:                       # enough temperature spread to fit it
        b, a = np.polyfit(h.pvt - 25.0, y, 1)
        if a > 0 and -0.007 < b / a < -0.001:
            gamma, how = float(b / a), "fitted from Normal data"
    tf = 1 + gamma * (h.pvt - 25.0)
    p_stc = float(np.median(y / tf))
    vf = 1 + BETA_DEFAULT * (h.pvt - 25.0)
    return {
        "p_stc": p_stc, "gamma": gamma, "gamma_source": how, "beta": BETA_DEFAULT,
        "v_ref": [float(np.median(h.vdc1 / vf)), float(np.median(h.vdc2 / vf))],
        "i_ref": [float(np.median(h.idc1 / (h.irr / 1000))), float(np.median(h.idc2 / (h.irr / 1000)))],
        "g_min": G_MIN, "pr_healthy": 0.90, "pr_alarm": 0.75, "n_cal_rows": int(len(h)),
    }


def anomaly_matrix(d, phys, W, ST, ends=None):
    """Dimensionless physics features per window (identical to js/engine.js anomalyFeatures)."""
    d = add_signals(d).reset_index(drop=True)
    g, t = d.irr.values, d.pvt.values
    pexp = phys["p_stc"] * (g / 1000.0) * (1 + phys["gamma"] * (t - 25.0))
    ends = window_ends(len(d), W, ST) if ends is None else ends
    rows, keep = [], []
    for e in ends:
        s = slice(e - W + 1, e + 1)
        G, T, PE = g[s].mean(), t[s].mean(), pexp[s].mean()
        if not (G >= phys["g_min"] and PE > 1e-6):
            continue
        p1, p2 = d.pdc1.values[s], d.pdc2.values[s]
        vt = 1 + phys["beta"] * (T - 25.0)
        cv = lambda a: a.std(ddof=1) / max(abs(a.mean()), 1e-6)
        f = [(p1.mean() + p2.mean()) / PE, p1.mean() / (PE / 2), p2.mean() / (PE / 2),
             d.vdc1.values[s].mean() / (phys["v_ref"][0] * vt), d.vdc2.values[s].mean() / (phys["v_ref"][1] * vt),
             d.idc1.values[s].mean() / (phys["i_ref"][0] * G / 1000), d.idc2.values[s].mean() / (phys["i_ref"][1] * G / 1000),
             cv(p1), cv(p2), g[s].std(ddof=1) / max(G, 1e-6)]
        rows.append([min(3.0, max(0.0, v)) for v in f]); keep.append(e)
    return np.array(rows, dtype=np.float64), keep


def export_isolation_forest(F, n_trees=200, seed=0):
    from sklearn.ensemble import IsolationForest
    iso = IsolationForest(n_estimators=n_trees, max_samples=min(256, len(F)), random_state=seed).fit(F)
    trees = []
    for est, feats in zip(iso.estimators_, iso.estimators_features_):
        tr = est.tree_
        f = [int(feats[i]) if i >= 0 else -1 for i in tr.feature]
        trees.append({"f": f, "t": [g9(v) for v in tr.threshold], "l": tr.children_left.tolist(),
                      "r": tr.children_right.tolist(), "n": tr.n_node_samples.tolist()})
    sc = -iso.score_samples(F)                    # 0..1, higher = more unusual
    thr = float(max(0.60, np.quantile(sc, 0.995) + 0.01))
    return {"features": ANOM_FEATURES, "psi": int(iso.max_samples_), "trees": trees, "thr": thr,
            "train": {"n": int(len(F)), "p50": float(np.median(sc)), "p95": float(np.quantile(sc, .95)),
                      "p99": float(np.quantile(sc, .99))},
            "selftest": {"x": F[:10].tolist(), "score": sc[:10].tolist()}}


def normal_baseline(d, feature_columns, W, ST):
    """Median feature vector of healthy sunny windows: the reference used for SHAP explanations."""
    d = add_signals(d)
    Xs = d[SIG].rolling(window=W, step=ST).agg(["mean", "std", "min", "max"])
    Xs.columns = [f"{c}_{st}" for c, st in Xs.columns]
    lab = d["label"].rolling(window=W, step=ST).max() if "label" in d else None
    gm = d["irr"].rolling(window=W, step=ST).min()
    ok = Xs.notna().all(axis=1) & (gm >= G_CAL)
    if lab is not None:
        ok &= lab == 0
    B = Xs[ok][feature_columns]
    return [g9(v) for v in B.median().values], int(len(B))


def windows_with_labels(d, feature_columns, W, ST):
    d = add_signals(d)
    Xs = d[SIG].rolling(window=W, step=ST).agg(["mean", "std", "min", "max"])
    Xs.columns = [f"{c}_{st}" for c, st in Xs.columns]
    oh = pd.get_dummies(d["label"].astype(int)).astype(float).rolling(window=W, step=ST).mean()
    ok = Xs.notna().all(axis=1)
    return Xs[ok][feature_columns], oh[ok].idxmax(axis=1).astype(int).values


def blocked_split(yw, W, ST, block=10, every=5):
    """Independent validation: inside every contiguous run of one class, windows are cut into blocks of
    `block` windows and every `every`-th block is held out (short runs: their last 20%). Training windows
    closer than ceil(W/ST) windows to a test window are dropped, so no test window shares a sample with
    training, and the test set still covers the whole time range and all operating conditions."""
    n, purge = len(yw), math.ceil(W / ST)
    test = np.zeros(n, bool)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and yw[j + 1] == yw[i]:
            j += 1
        L = j - i + 1
        if L >= every * block:
            for k in range(i, j + 1):
                test[k] = ((k - i) // block) % every == every - 1
        elif L >= 5:
            test[j - max(1, math.ceil(0.2 * L)) + 1:j + 1] = True
        i = j + 1
    near = np.convolve(test.astype(int), np.ones(2 * purge + 1, int), "same") > 0
    return ~near, test


def evaluate_models(Xw, yw, train, test, xgb_params):
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
                                 confusion_matrix, f1_score)
    from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.svm import SVC
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    labels = sorted(np.unique(yw))
    cands = {
        "RandomForest": lambda: RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0),
        "ExtraTrees": lambda: ExtraTreesClassifier(n_estimators=300, n_jobs=-1, random_state=0),
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(random_state=0),
        "SVM_RBF": lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
        "kNN": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        "LogReg": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
    }
    try:
        from xgboost import XGBClassifier

        class XGBAny(XGBClassifier):            # XGBoost needs labels 0..k-1: re-map if a class is missing
            def fit(self, X, y, **kw):
                self.cls_ = np.unique(y); return super().fit(X, np.searchsorted(self.cls_, y), **kw)
            def predict(self, X):
                return self.cls_[super().predict(X).astype(int)]
        cands = {"XGBoost": lambda: XGBAny(**xgb_params, tree_method="hist", random_state=0), **cands}
    except ImportError:
        pass
    Xtr, ytr, Xte, yte = Xw[train], yw[train], Xw[test], yw[test]
    missing = sorted(int(c) for c in set(yte) - set(ytr))
    if missing:
        print(f"  WARNING: classes {missing} appear only in the test set (runs too short for blocked validation)")
    out = []
    for name, make in cands.items():
        try:
            m = make()
            Xfit, yfit = Xtr, ytr
            if name in ("SVM_RBF", "kNN") and len(Xtr) > 20000:          # keep these two fast
                idx = np.random.RandomState(0).choice(len(Xtr), 20000, replace=False)
                Xfit, yfit = Xtr[idx], ytr[idx]
            t0 = time.time(); m.fit(Xfit, yfit); fit = time.time() - t0
            t0 = time.time(); p = m.predict(Xte); inf = (time.time() - t0) / max(1, len(Xte)) * 1000
            pr, rc, f1, sup = precision_recall_fscore_support(yte, p, labels=labels, average=None, zero_division=0)
            out.append({"model": name, "accuracy": accuracy_score(yte, p),
                        "balanced_accuracy": balanced_accuracy_score(yte, p),
                        "precision_macro": float(pr.mean()), "recall_macro": float(rc.mean()),
                        "macro_f1": f1_score(yte, p, average="macro"),
                        "weighted_f1": f1_score(yte, p, average="weighted"),
                        "per_class": [{"label": int(l), "precision": float(a), "recall": float(b), "f1": float(c),
                                       "support": int(s)} for l, a, b, c, s in zip(labels, pr, rc, f1, sup)],
                        "confusion": confusion_matrix(yte, p, labels=labels).tolist(),
                        "fit_sec": fit, "ms_per_window": inf})
            print(f"  {name:22s} macro-F1 {out[-1]['macro_f1']:.4f}  acc {out[-1]['accuracy']:.4f}")
        except Exception as e:
            print(f"  {name}: skipped ({e})")
    out.sort(key=lambda r: -r["macro_f1"])
    return out


def per_class_from_confusion(cm, labels):
    cm = np.asarray(cm, float); res = []
    for i, l in enumerate(labels):
        tp = cm[i, i]; p = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0; r = tp / cm[i].sum() if cm[i].sum() else 0.0
        res.append({"label": int(l), "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
                    "support": int(cm[i].sum())})
    return res


def global_shap(model, Xv, feature_columns, n=3000):
    import xgboost as xgb
    Xv = Xv.iloc[:n] if hasattr(Xv, "iloc") else Xv[:n]
    c = model.get_booster().predict(xgb.DMatrix(Xv), pred_contribs=True)
    c = np.abs(np.asarray(c))
    imp = c[..., :-1].mean(axis=tuple(range(c.ndim - 1)))
    order = np.argsort(-imp)
    return [{"feature": feature_columns[i], "mean_abs_shap": float(imp[i])} for i in order]


def main():
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    OUT = "/content/data" if os.path.isdir("/content") else os.path.abspath("data_export")
    os.makedirs(OUT, exist_ok=True)
    W, ST, cols = window_size, step_size, X.columns.tolist()

    # 1) model.json (unchanged format)
    raw = json.loads(best_model.get_booster().save_raw("json"))
    gb = raw["learner"]["gradient_booster"]["model"]
    T = [{"f": t["split_indices"], "c": [g9(v) for v in t["split_conditions"]],
          "l": t["left_children"], "r": t["right_children"], "d": t["default_left"]} for t in gb["trees"]]
    n_classes = len(np.unique(y))
    bs = str(raw["learner"]["learner_model_param"]["base_score"]).strip()
    b = json.loads(bs) if bs.startswith("[") else [float(bs)] * n_classes
    json.dump({"n": n_classes, "t": gb["tree_info"], "b": b, "T": T}, open(f"{OUT}/model.json", "w"), separators=(",", ":"))

    # 2) meta.json
    labels = sorted(np.unique(y))
    cm = confusion_matrix(y_test, y_pred, labels=labels).tolist()
    meta = {"labels": {int(k): v for k, v in label_map.items()}, "feature_columns": cols, "window": W, "step": ST,
            "n_trees": len(T), "params": grid.best_params_,
            "metrics": {"accuracy": accuracy_score(y_test, y_pred), "macro_f1": f1_score(y_test, y_pred, average="macro"),
                        "weighted_f1": f1_score(y_test, y_pred, average="weighted")},
            "confusion": cm, "per_class": per_class_from_confusion(cm, labels),
            "comparison": results_df.to_dict("records"), "top_features": feat_imp.to_dict("records")}
    print("Independent (time-blocked) validation of all algorithms ...")
    Xw, yw = windows_with_labels(df, cols, W, ST)
    tr, te = blocked_split(yw, W, ST)
    res = evaluate_models(Xw.values, yw, tr, te, {k: v for k, v in grid.best_params_.items()})
    meta["validation"] = {"method": "time-blocked hold-out: every 5th block of 10 windows in each class run, "
                                     f"{math.ceil(W / ST)} purge windows each side, no shared samples",
                          "n_train": int(tr.sum()), "n_test": int(te.sum()), "results": res,
                          "best": res[0]["model"] if res else None}
    try:
        meta["shap_global"] = global_shap(best_model, Xw[te], cols)
    except Exception as e:
        print("SHAP skipped:", e)
    json.dump(meta, open(f"{OUT}/meta.json", "w"), default=jd)

    # 3) sample.csv + selftest.json (unchanged)
    parts = []
    for cls in labels:
        i0 = int(np.argmax(df["label"].values == cls)); a = max(0, i0 - 100)
        parts.append(df.iloc[a:a + 300])
    sl = pd.concat(parts).reset_index(drop=True)
    sl[BASE + ["label"]].to_csv(f"{OUT}/sample.csv", index=False)
    Xs = add_signals(sl)[SIG].rolling(window=W, step=ST).agg(["mean", "std", "min", "max"])
    Xs.columns = [f"{c}_{st}" for c, st in Xs.columns]
    Xs = Xs.dropna()[cols]
    P = best_model.predict_proba(Xs)
    json.dump({"pred": P.argmax(1).tolist(), "proba": np.round(P, 6).tolist()}, open(f"{OUT}/selftest.json", "w"))

    # 4) physics.json
    phys = calibrate_physics(df)
    phys["baseline"], phys["n_baseline"] = normal_baseline(df, cols, W, ST)
    phys["source"] = f"training data ({len(df):,} rows)"
    json.dump(phys, open(f"{OUT}/physics.json", "w"))
    print(f"Physics: array {phys['p_stc']/1000:.2f} kWp, gamma {phys['gamma']*100:.2f} %/degC ({phys['gamma_source']})")

    # 5) anomaly.json (Isolation Forest on every assessed training window)
    F, _ = anomaly_matrix(df, phys, W, ST)
    if len(F) > 20000:
        F = F[np.random.RandomState(0).choice(len(F), 20000, replace=False)]
    an = export_isolation_forest(F)
    an["source"] = f"training data ({len(F):,} windows)"
    json.dump(an, open(f"{OUT}/anomaly.json", "w"), separators=(",", ":"))

    shutil.make_archive(OUT.rstrip("/").rsplit("/", 1)[0] + "/solar-ai-data", "zip", OUT)
    try:
        from google.colab import files; files.download("/content/solar-ai-data.zip")
    except ImportError:
        print("Written to", OUT)
    print("model.json MB:", round(os.path.getsize(f"{OUT}/model.json") / 1e6, 1))


if "best_model" in globals():
    main()
