"""TMCBF Module 7b-8: statistics, tables and figures from results/<dataset>/*.csv.
Usage: python -I analyze.py  (writes results/tables/*.csv and results/figures/*.png)"""
import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import scikit_posthocs as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmcbf import metrics as MT  # noqa

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
TAB = os.path.join(RES, "tables"); FIG = os.path.join(RES, "figures")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
DS = {"kronodroid": "KronoDroid (Android)", "pe": "Brazilian PE (Windows)"}
MODELS = ["Majority", "LR", "LinearSVM", "RF", "LightGBM", "XGBoost", "MLP"]
PROTO_LABEL = {"fixed": "Fixed-Anchor", "expanding": "Expanding", "sliding_W2": "Sliding (W=2)", "sliding_W4": "Sliding (W=4)",
               "sliding_W1": "Sliding (W=1)"}
C = {"fixed": "#c0392b", "expanding": "#2471a3", "sliding": "#229954"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "axes.grid": True, "grid.alpha": 0.25})
OUT = {}


def rd(ds, f):
    p = os.path.join(RES, ds, f)
    return pd.read_csv(p) if os.path.exists(p) else None


def per_order(df):
    return sorted(df.test_period.unique())


def summarise(ds):
    pm = rd(ds, "perf_main.csv")
    main_sl = [p for p in pm.protocol.unique() if p.startswith("sliding")][0]
    rows = []
    for (proto, model), g in pm.groupby(["protocol", "model"]):
        for seed, gs in g.groupby("seed"):
            gs = gs.sort_values("test_period")
            rows.append(dict(protocol=proto, model=model, seed=seed,
                             AUT_F1=MT.aut(gs.f1), AUT_ROC=MT.aut(gs.roc_auc), AUT_PR=MT.aut(gs.pr_auc),
                             mean_TPR1=gs.tpr_at_fpr1.mean(), mean_FPR=gs.fpr.mean(),
                             train_time=gs.train_time_s.sum(), infer_time=gs.infer_time_s.sum()))
    s = pd.DataFrame(rows)
    agg = s.groupby(["protocol", "model"]).agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.drop(columns=["seed_mean", "seed_std"]).reset_index()
    agg.to_csv(os.path.join(TAB, f"{ds}_aut_summary.csv"), index=False)
    # beta_decay for fixed-anchor (mean over seeds per period)
    br = []
    for model, g in pm[pm.protocol == "fixed"].groupby("model"):
        if model == "Majority":
            continue
        m = g.groupby("test_period").agg(f1=("f1", "mean"), roc=("roc_auc", "mean"), months=("months_since_train", "first")).reset_index()
        bf, bra = MT.beta_decay(m.f1, m.months), MT.beta_decay(m.roc, m.months)
        br.append(dict(model=model, beta_F1_per_year=bf["beta_per_year"], F1_ci_low=bf["ci_low"], F1_ci_high=bf["ci_high"], F1_p=bf["p"],
                       beta_ROC_per_year=bra["beta_per_year"], ROC_ci_low=bra["ci_low"], ROC_ci_high=bra["ci_high"], ROC_p=bra["p"],
                       first_period_F1=m.f1.iloc[0], last_period_F1=m.f1.iloc[-1]))
    pd.DataFrame(br).to_csv(os.path.join(TAB, f"{ds}_beta_decay.csv"), index=False)
    return pm, s, agg, main_sl


def friedman_nemenyi(ds, pm, proto):
    g = pm[(pm.protocol == proto) & (pm.model != "Majority")]
    mat = g.groupby(["test_period", "model"]).f1.mean().unstack()  # blocks = periods (seed-averaged)
    mat = mat[[m for m in MODELS if m in mat.columns]]
    fr = stats.friedmanchisquare(*[mat[c].values for c in mat.columns])
    ranks = mat.rank(axis=1, ascending=False).mean()
    nem = sp.posthoc_nemenyi_friedman(mat.values)
    nem.index = nem.columns = mat.columns
    k, N = mat.shape[1], mat.shape[0]
    q = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031}[k]
    cd = q * np.sqrt(k * (k + 1) / (6 * N))
    nem.to_csv(os.path.join(TAB, f"{ds}_nemenyi_{proto}.csv"))
    return dict(chi2=fr.statistic, p=fr.pvalue, k=k, N=N, CD=cd, ranks=ranks.sort_values().to_dict())


def wilcoxon_protocols(ds, pm, main_sl):
    rows = []
    pairs = [("expanding", "fixed"), (main_sl, "fixed"), ("expanding", main_sl)]
    for model in [m for m in MODELS if m != "Majority"]:
        for a, b in pairs:
            A = pm[(pm.protocol == a) & (pm.model == model)].groupby("test_period").f1.mean()
            B = pm[(pm.protocol == b) & (pm.model == model)].groupby("test_period").f1.mean()
            idx = A.index.intersection(B.index)
            d = A[idx] - B[idx]
            w = stats.wilcoxon(A[idx], B[idx], zero_method="wilcox") if (d != 0).any() else None
            rows.append(dict(model=model, A=a, B=b, n_periods=len(idx), median_diff=float(np.median(d)), mean_diff=float(d.mean()),
                             W=w.statistic if w else np.nan, p=w.pvalue if w else 1.0))
    df = pd.DataFrame(rows)
    # Holm correction over all comparisons
    order = np.argsort(df.p.values); m = len(df); adj = np.empty(m); run = 0
    for i, j in enumerate(order):
        run = max(run, min(1, (m - i) * df.p.values[j])); adj[j] = run
    df["p_holm"] = adj
    df.to_csv(os.path.join(TAB, f"{ds}_wilcoxon_protocols.csv"), index=False)
    return df


def drift_analysis(ds):
    d = rd(ds, "drift.csv"); sh = rd(ds, "shap_stability.csv")
    if d is None:
        return None
    pm = rd(ds, "perf_main.csv")
    ref = pm[(pm.protocol == "fixed") & (pm.model == "LightGBM")].groupby("test_period")[["f1", "roc_auc"]].mean()
    d = d.merge(ref, left_on="test_period", right_index=True)
    if sh is not None:
        d = d.merge(sh, on="test_period", how="left")
    d["f1_drop_vs_oracle"] = d.oracle_f1 - d.anchor_f1
    d["iw_gain_f1"] = d.iw_f1 - d.anchor_f1
    d["residual_gap_f1"] = d.oracle_f1 - d.iw_f1
    d.to_csv(os.path.join(TAB, f"{ds}_drift_joined.csv"), index=False)
    sig = ["psi_all", "ks_all", "wass_all", "domain_auc", "domain_auc_benign", "domain_auc_malware", "frozen_AD", "frozen_tau"]
    rows = []
    for s in sig:
        if s in d:
            for tgt in ["anchor_f1", "anchor_roc_auc", "f1_drop_vs_oracle"]:
                r = stats.spearmanr(d[s], d[tgt])
                rows.append(dict(signal=s, target=tgt, rho=r.statistic, p=r.pvalue, n=len(d)))
    c = pd.DataFrame(rows)
    order = np.argsort(c.p.values); m = len(c); adj = np.empty(m); run = 0
    for i, j in enumerate(order):
        run = max(run, min(1, (m - i) * c.p.values[j])); adj[j] = run
    c["p_holm"] = adj
    c.to_csv(os.path.join(TAB, f"{ds}_drift_correlations.csv"), index=False)
    return d, c


# ------------------------------------------------------------------ figures
def fig_curves(ds, pm, main_sl, model="LightGBM", metric="f1", ylabel="F1 (π = 0.10)", fname=None):
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    for proto, col in [("fixed", C["fixed"]), ("expanding", C["expanding"]), (main_sl, C["sliding"])]:
        g = pm[(pm.protocol == proto) & (pm.model == model)].groupby("test_period")[metric].agg(["mean", "std"])
        x = np.arange(len(g))
        ax.plot(x, g["mean"], "-o", ms=3, color=col, label=PROTO_LABEL.get(proto, proto), lw=1.5)
        ax.fill_between(x, g["mean"] - g["std"], g["mean"] + g["std"], color=col, alpha=0.15, lw=0)
    ax.set_xticks(x); ax.set_xticklabels(g.index, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel(ylabel); ax.set_ylim(0, 1.02); ax.legend(frameon=False, ncol=3, loc="lower left", fontsize=8)
    ax.set_title(f"{DS[ds]} — {model}", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, fname or f"{ds}_curves_{model}_{metric}.png")); plt.close(fig)


def fig_aut_bars(ds, agg, main_sl):
    models = [m for m in MODELS if m != "Majority"]
    protos = ["fixed", "expanding", main_sl]
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    w = 0.26
    for i, p in enumerate(protos):
        a = agg[agg.protocol == p].set_index("model").reindex(models)
        ax.bar(np.arange(len(models)) + (i - 1) * w, a.AUT_F1_mean, w, yerr=a.AUT_F1_std, capsize=2,
               color=list(C.values())[i], label=PROTO_LABEL.get(p, p), error_kw=dict(lw=0.7))
    ax.set_xticks(np.arange(len(models))); ax.set_xticklabels(models); ax.set_ylabel("AUT(F1)"); ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper left"); ax.set_title(DS[ds], fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"{ds}_aut_bars.png")); plt.close(fig)


def fig_drift_heat(ds):
    d = rd(ds, "drift.csv")
    if d is None:
        return
    info = json.load(open(os.path.join(RES, ds, "dataset_info.json")))
    groups = list(info["groups"].keys())
    M = d.set_index("test_period")[[f"psi_{g}" for g in groups]].T
    fig, ax = plt.subplots(figsize=(6.6, 0.45 * len(groups) + 1.0))
    im = ax.imshow(M.values, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(range(len(groups))); ax.set_yticklabels(groups, fontsize=8)
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(M.columns, rotation=60, ha="right", fontsize=7)
    cb = fig.colorbar(im, ax=ax, pad=0.01); cb.set_label("mean PSI vs anchor", fontsize=8)
    ax.grid(False); ax.set_title(f"{DS[ds]} — feature-group drift", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"{ds}_drift_heatmap.png")); plt.close(fig)


def fig_decomp(ds, dj):
    if dj is None:
        return
    fig, ax = plt.subplots(figsize=(6.6, 2.6)); x = np.arange(len(dj))
    ax.plot(x, dj.oracle_f1, "-^", ms=3, color="#7f8c8d", label="In-period oracle (5-fold CV)")
    ax.plot(x, dj.iw_f1, "-s", ms=3, color="#8e44ad", label="Anchor + importance weighting")
    ax.plot(x, dj.anchor_f1, "-o", ms=3, color=C["fixed"], label="Anchor (frozen)")
    ax2 = ax.twinx(); ax2.plot(x, dj.domain_auc, ":", color="k", lw=1); ax2.set_ylabel("domain AUC (dotted)", fontsize=8)
    ax2.set_ylim(0.5, 1.0); ax2.grid(False); ax2.spines["right"].set_visible(True)
    ax.set_xticks(x); ax.set_xticklabels(dj.test_period, rotation=60, ha="right", fontsize=7); ax.set_ylim(0, 1.02)
    ax.set_ylabel("F1 (π = 0.10)"); ax.legend(frameon=False, fontsize=7, loc="lower left"); ax.set_title(f"{DS[ds]} — degradation decomposition", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"{ds}_decomposition.png")); plt.close(fig)


def fig_scatter(ds, dj):
    if dj is None:
        return
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.3))
    for ax, s, lab in zip(axs, ["domain_auc", "psi_all", "frozen_AD"], ["domain AUC", "mean PSI", "attribution drift (JSD)"]):
        if s not in dj:
            continue
        ax.scatter(dj[s], dj.anchor_f1, s=14, color=C["fixed"])
        r = stats.spearmanr(dj[s], dj.anchor_f1)
        ax.set_xlabel(lab, fontsize=8); ax.set_title(f"ρ = {r.statistic:.2f} (p = {r.pvalue:.3f})", fontsize=8)
    axs[0].set_ylabel("anchor F1")
    fig.suptitle(DS[ds], fontsize=9); fig.tight_layout(); fig.savefig(os.path.join(FIG, f"{ds}_drift_vs_f1.png")); plt.close(fig)


def fig_shap(ds):
    sh = rd(ds, "shap_stability.csv")
    if sh is None:
        return
    fig, ax = plt.subplots(figsize=(6.6, 2.4)); x = np.arange(len(sh))
    ax.plot(x, sh.frozen_tau, "-o", ms=3, color=C["fixed"], label="Kendall τ (top-20), frozen model")
    ax.plot(x, sh.frozen_topk_overlap, "-s", ms=3, color="#e67e22", label="top-20 overlap, frozen model")
    if "retrain_tau" in sh:
        ax.plot(x, sh.retrain_tau, "-^", ms=3, color=C["expanding"], label="Kendall τ, consecutive retrains")
    ax2 = ax.twinx(); ax2.bar(x, sh.frozen_AD, color="#95a5a6", alpha=0.4, width=0.6); ax2.set_ylabel("AD (bars)", fontsize=8)
    ax2.grid(False); ax2.spines["right"].set_visible(True)
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    ax.set_xticks(x); ax.set_xticklabels(sh.test_period, rotation=60, ha="right", fontsize=7); ax.set_ylim(-0.2, 1.05)
    ax.legend(frameon=False, fontsize=7, loc="lower left"); ax.set_title(f"{DS[ds]} — SHAP attribution stability", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"{ds}_shap_stability.png")); plt.close(fig)


def fig_cd(ds, fn, proto):
    ranks = fn["ranks"]; cd = fn["CD"]; k = len(ranks)
    fig, ax = plt.subplots(figsize=(6.0, 1.6)); ax.set_xlim(1, k); ax.set_ylim(0, 1); ax.invert_xaxis()
    ax.axis("off")
    ax.hlines(0.8, 1, k, color="k", lw=1)
    for r in range(1, k + 1):
        ax.vlines(r, 0.78, 0.82, color="k", lw=1); ax.text(r, 0.86, str(r), ha="center", fontsize=7)
    items = sorted(ranks.items(), key=lambda t: t[1])
    for i, (m, r) in enumerate(items):
        y = 0.6 - 0.11 * (i % 5)
        ax.plot([r, r], [0.8, y], color="k", lw=0.6); ax.text(r, y - 0.07, f"{m} ({r:.2f})", ha="center", fontsize=7)
    ax.hlines(0.95, 1, 1 + cd, color="#c0392b", lw=2); ax.text(1 + cd / 2, 0.98, f"CD = {cd:.2f}", ha="center", fontsize=7, color="#c0392b")
    # cliques: groups whose rank range < CD
    ax.set_title(f"{DS[ds]} — mean F1 rank, {PROTO_LABEL.get(proto, proto)} (Friedman p = {fn['p']:.2g})", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"{ds}_cd_{proto}.png")); plt.close(fig)


def fig_cost(ds, agg, main_sl):
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for p in ["fixed", "expanding", main_sl]:
        a = agg[(agg.protocol == p) & (agg.model != "Majority")]
        col = C["sliding"] if p.startswith("sliding") else C[p]
        ax.scatter(a.train_time_mean, a.AUT_F1_mean, color=col, s=18, label=PROTO_LABEL.get(p, p))
        for _, r in a.iterrows():
            if r.model in ("LightGBM", "RF", "MLP", "LR"):
                ax.annotate(r.model, (r.train_time_mean, r.AUT_F1_mean), fontsize=6, xytext=(2, 2), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("total training time over all periods (s, log)", fontsize=8); ax.set_ylabel("AUT(F1)")
    ax.legend(frameon=False, fontsize=7); ax.set_title(DS[ds], fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, f"{ds}_cost.png")); plt.close(fig)


def sens_tables(ds):
    out = {}
    w = rd(ds, "perf_wsens.csv")
    if w is not None:
        t = w.groupby(["protocol", "seed"]).apply(lambda g: MT.aut(g.sort_values("test_period").f1), include_groups=False).groupby("protocol").agg(["mean", "std"])
        t.to_csv(os.path.join(TAB, f"{ds}_window_sensitivity.csv")); out["wsens"] = t
    a = rd(ds, "perf_ablation.csv")
    if a is not None:
        t = a.groupby(["tag", "protocol", "seed"]).apply(lambda g: MT.aut(g.sort_values("test_period").f1), include_groups=False).groupby(["tag", "protocol"]).agg(["mean", "std"])
        t.to_csv(os.path.join(TAB, f"{ds}_ablation.csv")); out["ablation"] = t
    g = rd(ds, "perf_gran.csv")
    if g is not None:
        t = g.groupby(["tag", "protocol", "seed"]).apply(lambda x: MT.aut(x.sort_values("test_period").f1), include_groups=False).groupby(["tag", "protocol"]).agg(["mean", "std"])
        t.to_csv(os.path.join(TAB, f"{ds}_granularity.csv")); out["gran"] = t
    return out


if __name__ == "__main__":
    for ds in DS:
        if rd(ds, "perf_main.csv") is None:
            continue
        pm, s, agg, main_sl = summarise(ds)
        res = {"friedman": {}}
        for proto in ["fixed", "expanding", main_sl]:
            fn = friedman_nemenyi(ds, pm, proto); res["friedman"][proto] = fn; fig_cd(ds, fn, proto)
        wil = wilcoxon_protocols(ds, pm, main_sl)
        dc = drift_analysis(ds)
        fig_curves(ds, pm, main_sl); fig_curves(ds, pm, main_sl, metric="roc_auc", ylabel="ROC-AUC")
        fig_aut_bars(ds, agg, main_sl); fig_drift_heat(ds); fig_cost(ds, agg, main_sl); fig_shap(ds)
        if dc is not None:
            fig_decomp(ds, dc[0]); fig_scatter(ds, dc[0])
        sens = sens_tables(ds)
        json.dump(res, open(os.path.join(TAB, f"{ds}_stats.json"), "w"), indent=1, default=float)
        print(f"== {ds}: main sliding={main_sl}")
        print(agg[["protocol", "model", "AUT_F1_mean", "AUT_F1_std", "AUT_ROC_mean", "mean_TPR1_mean", "train_time_mean"]].round(3).to_string())
        print(json.dumps(res, indent=1, default=lambda x: round(float(x), 4)))
        print(wil.round(4).to_string())
        if dc is not None:
            print(dc[1].round(3).to_string())
        for k, v in sens.items():
            print(k); print(v.round(3).to_string())
        print(pd.read_csv(os.path.join(TAB, f"{ds}_beta_decay.csv")).round(3).to_string())
