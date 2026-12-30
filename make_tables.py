"""Formats manuscript tables (JSON) directly from results/ so no number is typed by hand."""
import json, os
import numpy as np
import pandas as pd

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
T = os.path.join(R, "tables")
MODELS = ["LR", "LinearSVM", "RF", "LightGBM", "XGBoost", "MLP"]
out = {}
f3 = lambda x: f"{x:.3f}"
fp = lambda p: "<0.001" if p < 0.001 else f"{p:.3f}"

# ---- dataset statistics
rows = [["", "KronoDroid (Android)", "Brazilian PE (Windows)"]]
info = {d: json.load(open(f"{R}/{d}/dataset_info.json")) for d in ["kronodroid", "pe"]}
cnt = {d: pd.read_csv(f"{R}/{d}/period_counts.csv") for d in ["kronodroid", "pe"]}
def share(d):
    c = cnt[d][cnt[d].role == "test"]; s = c.malware / (c.benign + c.malware)
    return f"{100*s.min():.1f}–{100*s.max():.1f}%"
def tot(d, role, col): return f"{int(cnt[d][cnt[d].role == role][col].sum()):,}"
rows += [["Raw records", f"{info['kronodroid']['raw']:,}", f"{info['pe']['raw']:,}"],
         ["After timestamp validation and deduplication", f"{info['kronodroid']['after_dedup']:,}", f"{info['pe']['after_dedup']:,}"],
         ["Used (from first anchor period)", f"{info['kronodroid']['after_start_period_filter']:,}", f"{info['pe']['after_start_period_filter']:,}"],
         ["Timestamp", "HighestModDate (both classes)", "collection day (malware); PE compile time (goodware)"],
         ["Granularity; anchor block", "half-year; 2010H1–2011H2", "quarter; 2013Q1–2013Q4"],
         ["Anchor benign / malware", f"{tot('kronodroid','anchor','benign')} / {tot('kronodroid','anchor','malware')}", f"{tot('pe','anchor','benign')} / {tot('pe','anchor','malware')}"],
         ["Test periods", f"{len(info['kronodroid']['tests'])} (2012H1–2020H1)", f"{len(info['pe']['tests'])} (2014Q1–2015Q4, 2016Q3–Q4)"],
         ["Test benign / malware", f"{tot('kronodroid','test','benign')} / {tot('kronodroid','test','malware')}", f"{tot('pe','test','benign')} / {tot('pe','test','malware')}"],
         ["Natural malware share per test period", share("kronodroid"), share("pe")],
         ["Static features (groups)", "185: permissions 166, permission counts 7, APK metadata 3, components 9",
          "88: header 19, size/entropy 2, import counts 3, imported DLLs 64"]]
out["datasets"] = rows

# ---- main AUT table
def main_rows(ds, sl):
    a = pd.read_csv(f"{T}/{ds}_aut_summary.csv").set_index(["protocol", "model"])
    rr = []
    for m in ["Majority"] + MODELS:
        r = [m]
        for p in ["fixed", "expanding", sl]:
            x = a.loc[(p, m)]
            r.append(f"{x.AUT_F1_mean:.3f} ± {x.AUT_F1_std:.3f}" if x.AUT_F1_std >= 0.0005 else f"{x.AUT_F1_mean:.3f}")
        for p in ["fixed", "expanding", sl]:
            r.append(f3(a.loc[(p, m)].AUT_ROC_mean))
        for p in ["fixed", "expanding", sl]:
            r.append(f3(a.loc[(p, m)].mean_TPR1_mean))
        rr.append(r)
    # bold best per column (excluding Majority)
    for j in range(1, 10):
        vals = [float(rr[i][j].split(" ")[0]) for i in range(1, len(rr))]
        b = int(np.argmax(vals)) + 1; rr[b][j] = f"**{rr[b][j]}**"
    return rr
hdr = ["Model", "AUT(F1) Fixed", "AUT(F1) Expand.", "AUT(F1) Slide", "AUT(ROC) Fixed", "AUT(ROC) Expand.", "AUT(ROC) Slide",
       "TPR@1% Fixed", "TPR@1% Expand.", "TPR@1% Slide"]
out["main_kd"] = [hdr] + main_rows("kronodroid", "sliding_W2")
out["main_pe"] = [hdr] + main_rows("pe", "sliding_W4")

# ---- beta decay
rows = [["Model", "KD β(F1)/yr [95% CI]", "p", "KD β(ROC)/yr", "p", "PE β(F1)/yr [95% CI]", "p"]]
bk = pd.read_csv(f"{T}/kronodroid_beta_decay.csv").set_index("model"); bp = pd.read_csv(f"{T}/pe_beta_decay.csv").set_index("model")
for m in MODELS:
    k, p = bk.loc[m], bp.loc[m]
    rows.append([m, f"{k.beta_F1_per_year:+.3f} [{k.F1_ci_low:+.3f}, {k.F1_ci_high:+.3f}]", fp(k.F1_p),
                 f"{k.beta_ROC_per_year:+.3f}", fp(k.ROC_p), f"{p.beta_F1_per_year:+.3f} [{p.F1_ci_low:+.3f}, {p.F1_ci_high:+.3f}]", fp(p.F1_p)])
out["beta"] = rows

# ---- wilcoxon
rows = [["Model", "KD Exp.−Fixed", "KD Slide−Fixed", "KD Exp.−Slide", "PE Exp.−Fixed", "PE Slide−Fixed", "PE Exp.−Slide"]]
wk = pd.read_csv(f"{T}/kronodroid_wilcoxon_protocols.csv"); wp = pd.read_csv(f"{T}/pe_wilcoxon_protocols.csv")
def cell(w, m, a, b):
    x = w[(w.model == m) & (w.A == a) & (w.B == b)].iloc[0]
    s = f"{x.mean_diff:+.3f} ({fp(x.p_holm)})"
    return f"**{s}**" if x.p_holm < 0.05 else s
for m in MODELS:
    rows.append([m, cell(wk, m, "expanding", "fixed"), cell(wk, m, "sliding_W2", "fixed"), cell(wk, m, "expanding", "sliding_W2"),
                 cell(wp, m, "expanding", "fixed"), cell(wp, m, "sliding_W4", "fixed"), cell(wp, m, "expanding", "sliding_W4")])
out["wilcoxon"] = rows

# ---- drift correlations
names = {"psi_all": "PSI (mean)", "ks_all": "KS (mean)", "wass_all": "Wasserstein (mean)", "domain_auc": "Domain AUC (all)",
         "domain_auc_benign": "Domain AUC (benign)", "domain_auc_malware": "Domain AUC (malware)", "frozen_AD": "Attribution Drift",
         "frozen_tau": "Kendall τ (top-20)"}
rows = [["Indicator", "KD ρ vs F1", "KD ρ vs ROC-AUC", "KD ρ vs recoverable loss", "PE ρ vs F1", "PE ρ vs ROC-AUC", "PE ρ vs recoverable loss"]]
ck = pd.read_csv(f"{T}/kronodroid_drift_correlations.csv"); cp = pd.read_csv(f"{T}/pe_drift_correlations.csv")
def cc(c, s, t):
    x = c[(c.signal == s) & (c.target == t)].iloc[0]
    v = f"{x.rho:+.2f} ({fp(x.p_holm)})"
    return f"**{v}**" if x.p_holm < 0.05 else v
for s, n in names.items():
    rows.append([n] + [cc(ck, s, t) for t in ["anchor_f1", "anchor_roc_auc", "f1_drop_vs_oracle"]] + [cc(cp, s, t) for t in ["anchor_f1", "anchor_roc_auc", "f1_drop_vs_oracle"]])
out["corr"] = rows

# ---- decomposition summary
rows = [["Quantity (LightGBM, mean over test periods)", "KronoDroid", "Brazilian PE"]]
dj = {d: pd.read_csv(f"{T}/{d}_drift_joined.csv") for d in ["kronodroid", "pe"]}
def rng(d, c): return f"{dj[d][c].mean():.3f} [{dj[d][c].min():.3f}, {dj[d][c].max():.3f}]"
for lab, c in [("Domain AUC, anchor vs. period", "domain_auc"), ("Frozen anchor F1", "anchor_f1"), ("Importance-weighted anchor F1", "iw_f1"),
               ("In-period oracle F1 (5-fold CV)", "oracle_f1"), ("Effective sample size of IW weights (fraction)", "iw_ess_frac")]:
    rows.append([lab, rng("kronodroid", c), rng("pe", c)])
rows.append(["Periods in which IW improves F1", f"{(dj['kronodroid'].iw_gain_f1 > 0).sum()} of {len(dj['kronodroid'])}", f"{(dj['pe'].iw_gain_f1 > 0).sum()} of {len(dj['pe'])}"])
out["decomp"] = rows

# ---- SHAP summary
rows = [["Quantity (LightGBM)", "KronoDroid", "Brazilian PE"]]
for lab, c in [("Frozen: Attribution Drift (JSD)", "frozen_AD"), ("Frozen: Kendall τ, top-20", "frozen_tau"), ("Frozen: top-20 overlap", "frozen_topk_overlap"),
               ("Retrain: Attribution Drift (JSD)", "retrain_AD"), ("Retrain: Kendall τ, top-20", "retrain_tau"), ("Retrain: top-20 overlap", "retrain_topk_overlap")]:
    rows.append([lab, rng("kronodroid", c).replace("nan", "–"), rng("pe", c)])
out["shap"] = rows

# ---- sensitivity / ablation
def aut_tab(ds, f):
    return pd.read_csv(f"{T}/{ds}_{f}.csv")
rows = [["Setting (LightGBM)", "KD Fixed", "KD Expanding", "PE Fixed", "PE Expanding"]]
ak = pd.read_csv(f"{T}/kronodroid_aut_summary.csv").set_index(["protocol", "model"]); ap = pd.read_csv(f"{T}/pe_aut_summary.csv").set_index(["protocol", "model"])
rows.append(["Main setting (all features; KD half-year, PE quarter)", f3(ak.loc[("fixed", "LightGBM")].AUT_F1_mean), f3(ak.loc[("expanding", "LightGBM")].AUT_F1_mean),
             f3(ap.loc[("fixed", "LightGBM")].AUT_F1_mean), f3(ap.loc[("expanding", "LightGBM")].AUT_F1_mean)])
abk = aut_tab("kronodroid", "ablation"); abp = aut_tab("pe", "ablation")
def g(t, tag, p):
    x = t[(t.tag == tag) & (t.protocol == p)]
    return f3(x["mean"].iloc[0]) if len(x) else "–"
for tag, lab in [("minus_permissions", "− permissions (KD)"), ("minus_permission_counts", "− permission counts (KD)"),
                 ("minus_apk_metadata", "− APK metadata (KD)"), ("minus_components", "− components (KD)")]:
    rows.append([lab, g(abk, tag, "fixed"), g(abk, tag, "expanding"), "–", "–"])
for tag, lab in [("minus_pe_header", "− PE header (PE)"), ("minus_size_entropy", "− size/entropy (PE)"), ("minus_import_counts", "− import counts (PE)"),
                 ("minus_imported_dlls", "− imported DLLs (PE)")]:
    rows.append([lab, "–", "–", g(abp, tag, "fixed"), g(abp, tag, "expanding")])
gk = aut_tab("kronodroid", "granularity"); gp = aut_tab("pe", "granularity")
rows.append(["Granularity: quarter (KD)", g(gk, "Q", "fixed"), g(gk, "Q", "expanding"), "–", "–"])
rows.append(["Granularity: year (KD)", g(gk, "Y", "fixed"), g(gk, "Y", "expanding"), "–", "–"])
rows.append(["Granularity: half-year (PE)", "–", "–", g(gp, "H", "fixed"), g(gp, "H", "expanding")])
out["sens"] = rows
wk = pd.read_csv(f"{T}/kronodroid_window_sensitivity.csv"); wpe = pd.read_csv(f"{T}/pe_window_sensitivity.csv")
out["wsens"] = {"kd": {r.protocol: f3(r["mean"]) for _, r in wk.iterrows()}, "pe": {r.protocol: f3(r["mean"]) for _, r in wpe.iterrows()}}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "tables", "paper_tables.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(out["wsens"])); print(out["sens"]); print(out["decomp"]); print(out["shap"])
