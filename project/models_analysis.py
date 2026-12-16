"""Report figures and tables for Sections 2 and 3 (models, convergence, evaluation).

Reuses the cleaning code and the tuned hyperparameters written by diabetes_pipeline.py
(outputs/best_hyperparameters.csv), so run that script first.

Outputs:
  figures/models/M1_split_stability.png   Fig 5  F1 / ROC-AUC over 30 random splits per split size
  figures/models/M2_convergence.png       Fig 6  XGBoost log-loss per boosting round, RF OOB log-loss per tree
  figures/models/M3_confusion.png         Fig 7  confusion matrices of the tuned models
  figures/models/M4_feature_analysis.png  Fig 8  impurity vs permutation importance, and where the errors sit
  outputs/models/*.csv                    the numbers quoted in the report

On macOS XGBoost needs the OpenMP runtime: `brew install libomp`.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from clean_data import FEATURES, RANDOM_STATE, TARGET, clean, load_raw

FIG_DIR = Path("figures/models")
TAB_DIR = Path("outputs/models")
SPLITS = {"80/20": 0.20, "70/30": 0.30}
MODELS = ["Random Forest", "XGBoost"]

RF_C, XGB_C = "#257de0", "#f47230"              # same model colours as diabetes_pipeline.py
MODEL_C = {"Random Forest": RF_C, "XGBoost": XGB_C}
NEG_C, POS_C = "#257de0", "#f47230"
TEXT_1, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
SHORT = {"pregnancies": "Pregnancies", "glucose": "Glucose", "blood_pressure": "Blood pressure",
         "skin_thickness": "Skin thickness", "insulin": "Insulin", "bmi": "BMI",
         "diabetes_pedigree": "Pedigree", "age": "Age"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT_1, "axes.titleweight": "bold",
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def savefig(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / name)
    plt.close(fig)
    print(f"  saved {FIG_DIR / name}")


def save_table(df, name, **kw):
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB_DIR / name, **kw)


# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------
def imputer():
    return IterativeImputer(max_iter=25, random_state=RANDOM_STATE, add_indicator=True)


def baseline_model(name):
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)
    return XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6, random_state=RANDOM_STATE,
                         eval_metric="logloss", n_jobs=1, tree_method="hist")


def tuned_params():
    bp = pd.read_csv("outputs/best_hyperparameters.csv", index_col=0)
    out = {}
    for key, row in bp.iterrows():
        model, split = [s.strip() for s in key.split("|")]
        p = row.dropna().to_dict()
        for k in ["n_estimators", "max_depth", "min_samples_leaf", "min_samples_split", "min_child_weight"]:
            if k in p:
                p[k] = int(float(p[k]))
        out[(split, model)] = p
    return out


def tuned_model(name, params):
    if name == "Random Forest":
        p = dict(params)
        if p.get("max_features") not in ("sqrt", "log2", None):
            p["max_features"] = float(p["max_features"])
        return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **p)
    return XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=1,
                         tree_method="hist", **params)


def pipe(clf):
    return Pipeline([("impute", imputer()), ("model", clf)])


def split(X, y, ts, seed=RANDOM_STATE):
    return train_test_split(X, y, test_size=ts, stratify=y, random_state=seed)


# -----------------------------------------------------------------------------
# Fig 5: split-size stability
# -----------------------------------------------------------------------------
def split_stability(X, y, n_repeats=30):
    rows = []
    for split_name, ts in SPLITS.items():
        for seed in range(n_repeats):
            X_tr, X_te, y_tr, y_te = split(X, y, ts, seed)
            for name in MODELS:
                p = pipe(baseline_model(name)).fit(X_tr, y_tr)
                proba = p.predict_proba(X_te)[:, 1]
                rows.append({"split": split_name, "model": name, "seed": seed,
                             "f1": f1_score(y_te, proba >= 0.5), "roc_auc": roc_auc_score(y_te, proba)})
    res = pd.DataFrame(rows)
    save_table(res, "split_stability_raw.csv", index=False)
    agg = res.groupby(["model", "split"])[["f1", "roc_auc"]].agg(["mean", "std", "min", "max"]).round(3)
    save_table(agg, "split_stability_summary.csv")
    print(agg.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.3))
    rng = np.random.default_rng(0)
    for ax, metric, label in zip(axes, ["f1", "roc_auc"], ["Test F1 (positive class)", "Test ROC-AUC"]):
        for i, split_name in enumerate(SPLITS):
            for j, name in enumerate(MODELS):
                v = res.query("split == @split_name and model == @name")[metric].to_numpy()
                x0 = i + (j - 0.5) * 0.36
                ax.scatter(x0 + rng.uniform(-0.07, 0.07, len(v)), v, s=9, color=MODEL_C[name],
                           alpha=0.55, linewidths=0, label=name if i == 0 else None)
                ax.hlines(v.mean(), x0 - 0.13, x0 + 0.13, color=TEXT_1, lw=1.4, zorder=3)
                ax.text(x0, v.max() + (0.012 if metric == "f1" else 0.007), f"{v.mean():.3f}\n±{v.std():.3f}",
                        ha="center", va="bottom", fontsize=6.5, color=TEXT_2, linespacing=1.0)
        ax.set_xticks(range(len(SPLITS)), [f"{s} split" for s in SPLITS])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylabel(label)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + (hi - lo) * 0.18)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", ncol=2, handletextpad=0.2, markerscale=1.5,
               bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=1.5)
    savefig(fig, "M1_split_stability.png")
    return res


# -----------------------------------------------------------------------------
# Fig 6: convergence of the loss functions
# -----------------------------------------------------------------------------
def xgb_curves(X_tr, y_tr, params, n_rounds=1000):
    """Mean train / validation log-loss per boosting round over 5 stratified folds of the
    training set. The imputer is refitted on each fold's training part (no leakage)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    tr_curves, va_curves = [], []
    for fit_idx, val_idx in cv.split(X_tr, y_tr):
        imp = imputer().fit(X_tr.iloc[fit_idx])
        A, B = imp.transform(X_tr.iloc[fit_idx]), imp.transform(X_tr.iloc[val_idx])
        p = dict(params)
        p["n_estimators"] = n_rounds
        m = XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=1,
                          tree_method="hist", **p)
        m.fit(A, y_tr.iloc[fit_idx], eval_set=[(A, y_tr.iloc[fit_idx]), (B, y_tr.iloc[val_idx])],
              verbose=False)
        ev = m.evals_result()
        tr_curves.append(ev["validation_0"]["logloss"])
        va_curves.append(ev["validation_1"]["logloss"])
    return np.mean(tr_curves, axis=0), np.mean(va_curves, axis=0), np.std(va_curves, axis=0)


def rf_oob_curve(X_tr, y_tr, params, grid):
    """OOB log-loss and OOB error as trees are added (warm start)."""
    A = imputer().fit_transform(X_tr)
    p = {k: v for k, v in params.items() if k != "n_estimators"}
    m = tuned_model("Random Forest", p)
    m.set_params(oob_score=True, warm_start=True, n_estimators=grid[0])
    out = []
    for n in grid:
        m.set_params(n_estimators=n)
        m.fit(A, y_tr)
        prob = np.clip(m.oob_decision_function_[:, 1], 1e-6, 1 - 1e-6)
        ok = ~np.isnan(m.oob_decision_function_[:, 1])
        out.append({"n_trees": n, "oob_logloss": log_loss(y_tr[ok], prob[ok]),
                    "oob_error": 1 - m.oob_score_})
    return pd.DataFrame(out)


def convergence(X, y, params):
    X_tr, X_te, y_tr, y_te = split(X, y, SPLITS["80/20"])
    y_tr = y_tr.reset_index(drop=True)
    X_tr = X_tr.reset_index(drop=True)
    base_p = {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 6}
    tun_p = params[("80/20", "XGBoost")]
    b_tr, b_va, _ = xgb_curves(X_tr, y_tr, base_p)
    t_tr, t_va, t_sd = xgb_curves(X_tr, y_tr, tun_p)
    xgb_tab = pd.DataFrame({"round": np.arange(1, len(t_va) + 1), "baseline_train": b_tr,
                            "baseline_val": b_va, "tuned_train": t_tr, "tuned_val": t_va,
                            "tuned_val_sd": t_sd})
    save_table(xgb_tab.round(4), "xgb_logloss_curves.csv", index=False)

    grid = [25, 50, 75, 100, 150, 200, 300, 400, 500, 700, 1000]
    rf_base = rf_oob_curve(X_tr, y_tr, {"max_features": "sqrt"}, grid)
    rf_tun = rf_oob_curve(X_tr, y_tr, params[("80/20", "Random Forest")], grid)
    rf_tab = rf_base.add_prefix("baseline_").rename(columns={"baseline_n_trees": "n_trees"}).merge(
        rf_tun.add_prefix("tuned_").rename(columns={"tuned_n_trees": "n_trees"}), on="n_trees")
    save_table(rf_tab.round(4), "rf_oob_curves.csv", index=False)

    n_tuned = tun_p["n_estimators"]
    summ = {
        "xgb_baseline_best_round": int(np.argmin(b_va) + 1),
        "xgb_baseline_min_val_logloss": round(float(b_va.min()), 4),
        "xgb_baseline_val_logloss_at_300": round(float(b_va[299]), 4),
        "xgb_baseline_train_logloss_at_300": round(float(b_tr[299]), 4),
        "xgb_tuned_best_round": int(np.argmin(t_va) + 1),
        "xgb_tuned_min_val_logloss": round(float(t_va.min()), 4),
        "xgb_tuned_n_estimators": n_tuned,
        "xgb_tuned_val_logloss_at_n_estimators": round(float(t_va[n_tuned - 1]), 4),
        "xgb_tuned_train_logloss_at_n_estimators": round(float(t_tr[n_tuned - 1]), 4),
        "xgb_tuned_val_logloss_at_1000": round(float(t_va[-1]), 4),
        "rf_tuned_oob_logloss_100": float(rf_tun.set_index("n_trees").loc[100, "oob_logloss"]),
        "rf_tuned_oob_logloss_300": float(rf_tun.set_index("n_trees").loc[300, "oob_logloss"]),
        "rf_tuned_oob_logloss_1000": float(rf_tun.set_index("n_trees").loc[1000, "oob_logloss"]),
        "rf_tuned_oob_error_300": float(rf_tun.set_index("n_trees").loc[300, "oob_error"]),
        "rf_baseline_oob_logloss_300": float(rf_base.set_index("n_trees").loc[300, "oob_logloss"]),
        "rf_baseline_oob_error_300": float(rf_base.set_index("n_trees").loc[300, "oob_error"]),
    }
    save_table(pd.Series(summ).round(4).to_frame("value"), "convergence_summary.csv")
    print(pd.Series(summ).round(4).to_string())

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.45), gridspec_kw={"width_ratios": [1.25, 1]})
    r = xgb_tab["round"]
    a.plot(r, b_tr, color=TEXT_2, lw=1, ls="--", label="Baseline: train")
    a.plot(r, b_va, color=TEXT_2, lw=1.6, label="Baseline: validation")
    a.plot(r, t_tr, color=XGB_C, lw=1, ls="--", label="Tuned: train")
    a.plot(r, t_va, color=XGB_C, lw=1.8, label="Tuned: validation")
    a.fill_between(r, t_va - t_sd, t_va + t_sd, color=XGB_C, alpha=0.15, lw=0)
    bb = summ["xgb_baseline_best_round"]
    a.scatter([bb], [b_va.min()], s=14, color=TEXT_1, zorder=4)
    a.annotate(f"baseline minimum at round {bb}", (bb, b_va.min()), xytext=(130, 0.27),
               fontsize=6.5, color=TEXT_2, arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6))
    a.axvline(n_tuned, color=XGB_C, lw=0.8, ls=":")
    a.text(n_tuned + 12, 0.62, f"tuned\nn_estimators\n= {n_tuned}", fontsize=6.5, color=TEXT_2,
           va="bottom", linespacing=1.0)
    a.set_ylim(0, 1.05)
    a.set_xlim(0, len(r))
    a.set_xlabel("Boosting round")
    a.set_ylabel("Log-loss (5-fold mean)")
    a.set_title("(a) XGBoost: loss per boosting round", loc="left")
    a.grid(True)
    a.set_axisbelow(True)
    a.legend(frameon=False, loc="lower left", ncol=2, fontsize=6.5, columnspacing=0.8, handlelength=1.6)

    b.plot(rf_base["n_trees"], rf_base["oob_logloss"], color=TEXT_2, lw=1.6, marker="o", ms=2.5,
           label="Baseline (full-depth trees)")
    b.plot(rf_tun["n_trees"], rf_tun["oob_logloss"], color=RF_C, lw=1.8, marker="o", ms=2.5,
           label="Tuned (depth ≤ 10, leaf ≥ 8)")
    b.axvline(params[("80/20", "Random Forest")]["n_estimators"], color=RF_C, lw=0.8, ls=":")
    b.set_xscale("log")
    b.set_xticks([25, 100, 300, 1000], ["25", "100", "300", "1000"])
    b.set_xlabel("Number of trees (log scale)")
    b.set_ylabel("Out-of-bag log-loss")
    b.set_title("(b) Random Forest: OOB loss", loc="left")
    b.grid(True)
    b.set_axisbelow(True)
    b.legend(frameon=False, loc="upper right", fontsize=6.5)
    fig.tight_layout(w_pad=1.2)
    savefig(fig, "M2_convergence.png")
    return summ


# -----------------------------------------------------------------------------
# Tuned models: refit, confusion matrices, feature analysis
# -----------------------------------------------------------------------------
def refit_tuned(X, y, params):
    fitted, rows = {}, []
    for split_name, ts in SPLITS.items():
        X_tr, X_te, y_tr, y_te = split(X, y, ts)
        for name in MODELS:
            p = pipe(tuned_model(name, params[(split_name, name)])).fit(X_tr, y_tr)
            proba = p.predict_proba(X_te)[:, 1]
            pred = (proba >= 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
            fitted[(split_name, name)] = (p, X_te, y_te, pred, proba)
            rows.append({"split": split_name, "model": name, "f1": f1_score(y_te, pred),
                         "recall": tp / (tp + fn), "precision": tp / (tp + fp),
                         "train_f1": f1_score(y_tr, p.predict(X_tr)),
                         "TP": tp, "FP": fp, "FN": fn, "TN": tn})
    res = pd.DataFrame(rows).round(4)
    save_table(res, "tuned_refit_check.csv", index=False)
    print(res.to_string(index=False))
    return fitted


def plot_confusion(fitted):
    """Counts come from outputs/tuned_results.csv (the pipeline's own tuned models). The XGBoost
    refit here uses hyperparameters rounded to 4 d.p. in best_hyperparameters.csv and so differs
    slightly (see tuned_refit_check.csv); Random Forest's integer parameters refit exactly."""
    off = pd.read_csv("outputs/tuned_results.csv").set_index(["split", "model"])
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 1.95))
    for ax, (split_name, name) in zip(axes, fitted):
        r = off.loc[(split_name, name)]
        cm = np.array([[r.TN, r.FP], [r.FN, r.TP]]).astype(int)
        share = cm / cm.sum(axis=1, keepdims=True)
        colours = np.array([[NEG_C, "#dddddd"], ["#dddddd", POS_C]])
        for i in range(2):
            for j in range(2):
                ax.add_patch(plt.Rectangle((j, 1 - i), 0.96, 0.96, color=colours[i, j],
                                           alpha=0.25 + 0.6 * share[i, j] if i == j else 0.6, lw=0))
                ax.text(j + 0.48, 1 - i + 0.55, f"{cm[i, j]}", ha="center", va="center",
                        fontsize=9, fontweight="bold", color=TEXT_1)
                ax.text(j + 0.48, 1 - i + 0.25, f"{share[i, j]:.0%}", ha="center", va="center",
                        fontsize=6.5, color=TEXT_1)
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 2)
        ax.set_aspect("equal")
        ax.set_xticks([0.48, 1.48], ["Pred −", "Pred +"])
        ax.set_yticks([1.48, 0.48], ["True −", "True +"] if ax is axes[0] else ["", ""])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        rec = cm[1, 1] / cm[1].sum()
        prec = cm[1, 1] / cm[:, 1].sum()
        ax.set_title(f"{'RF' if name == 'Random Forest' else 'XGB'} · {split_name}\n"
                     f"recall {rec:.2f} · prec. {prec:.2f}", fontsize=7.5)
    fig.tight_layout(w_pad=0.6)
    savefig(fig, "M3_confusion.png")


def feature_analysis(fitted):
    p, X_te, y_te, pred, proba = fitted[("80/20", "Random Forest")]
    names = list(FEATURES) + [f"{FEATURES[i]}_missing" for i in p["impute"].indicator_.features_]
    imp = pd.Series(p["model"].feature_importances_, index=names)
    perm = permutation_importance(p, X_te, y_te, scoring="f1", n_repeats=50, random_state=RANDOM_STATE,
                                  n_jobs=-1)
    pi = pd.DataFrame({"perm_mean": perm.importances_mean, "perm_sd": perm.importances_std},
                      index=FEATURES)
    ind = imp[[n for n in names if n.endswith("_missing")]].sum()
    tab = pd.DataFrame({"impurity": imp[FEATURES]}).join(pi)
    tab["impurity_rank"] = tab["impurity"].rank(ascending=False).astype(int)
    tab["perm_rank"] = tab["perm_mean"].rank(ascending=False).astype(int)
    tab = tab.sort_values("perm_mean", ascending=False)
    save_table(tab.round(4), "importance_impurity_vs_permutation.csv")
    print(tab.round(4).to_string())
    print(f"  sum of 'was missing' indicator importances: {ind:.4f}")

    y_arr = y_te.to_numpy()
    kind = np.select([(y_arr == 1) & (pred == 1), (y_arr == 1) & (pred == 0),
                      (y_arr == 0) & (pred == 1)], ["TP", "FN", "FP"], "TN")
    prof = X_te.assign(group=kind).groupby("group")[FEATURES].median().round(1)
    prof["n"] = pd.Series(kind).value_counts()
    prof["mean_prob"] = pd.Series(proba).groupby(kind).mean().round(3)
    prof = prof.loc[["TP", "FN", "FP", "TN"]]
    save_table(prof, "error_profile_medians.csv")
    print(prof.to_string())

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.55), gridspec_kw={"width_ratios": [1, 1.1]})
    order = tab.sort_values("perm_mean").index
    yy = np.arange(len(order))
    imp_share = tab.loc[order, "impurity"] / tab["impurity"].sum()
    perm_share = tab.loc[order, "perm_mean"].clip(lower=0) / tab["perm_mean"].clip(lower=0).sum()
    a.barh(yy + 0.19, imp_share, height=0.36, color="#bbbbbb", label="Impurity (Gini)")
    a.barh(yy - 0.19, perm_share, height=0.36, color=RF_C, label="Permutation (test F1)")
    a.set_yticks(yy, [SHORT[f] for f in order])
    a.set_xlabel("Share of total importance")
    a.set_title("(a) Two importance measures, tuned RF", loc="left")
    a.grid(axis="x")
    a.set_axisbelow(True)
    a.legend(frameon=False, loc="lower right", fontsize=6.5)

    styles = {"TN": dict(color=NEG_C, marker="o", s=10, alpha=0.35, label="True negative"),
              "TP": dict(color=POS_C, marker="o", s=10, alpha=0.45, label="True positive"),
              "FP": dict(color=NEG_C, marker="x", s=22, alpha=1, label="False positive"),
              "FN": dict(color=POS_C, marker="^", s=22, alpha=1, label="False negative (missed)")}
    g, bmi = X_te["glucose"].to_numpy(), X_te["bmi"].to_numpy()
    for k in ["TN", "TP", "FP", "FN"]:
        m = kind == k
        st = dict(styles[k])
        if st["marker"] != "x":
            st.update(edgecolors="white", linewidths=0.4)
        b.scatter(g[m], bmi[m], **st)
    b.axvline(140, color="#999999", lw=0.7, ls="--")
    b.text(141, np.nanmax(bmi) - 1, "OGTT 140", fontsize=6.5, color=TEXT_2, va="top")
    b.set_xlabel("Glucose (mg/dL)")
    b.set_ylabel("BMI (kg/m²)")
    b.set_title("(b) Where the errors sit (80/20 test set)", loc="left")
    b.grid(True)
    b.set_axisbelow(True)
    b.legend(frameon=False, loc="upper left", fontsize=6, handletextpad=0.1, borderaxespad=0.1,
             ncol=2, columnspacing=0.6)
    lo, hi = b.get_ylim()
    b.set_ylim(lo, hi + (hi - lo) * 0.38)
    fig.tight_layout(w_pad=1.2)
    savefig(fig, "M4_feature_analysis.png")


def main():
    raw = load_raw()
    df, _ = clean(raw, verbose=False)
    X, y = df[FEATURES], df[TARGET]
    params = tuned_params()
    print("=== Fig 5: split stability ===")
    split_stability(X, y)
    print("=== Fig 6: convergence ===")
    convergence(X, y, params)
    print("=== Tuned refit ===")
    fitted = refit_tuned(X, y, params)
    plot_confusion(fitted)
    print("=== Fig 8: features ===")
    feature_analysis(fitted)


if __name__ == "__main__":
    main()
