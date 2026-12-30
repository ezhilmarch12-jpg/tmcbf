"""TMCBF end-to-end experiment runner (Modules 1-7). Usage:
    python -I run_experiments.py <dataset> <stage> [<stage> ...]
dataset in {kronodroid, pe}; stages: prepare tune main wsens gran drift shap ablation boot all
Every stage writes CSV/JSON into results/<dataset>/ and is resumable."""
import json
import os
import sys
import time
import platform
import warnings
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmcbf import data as D, models as M, metrics as MT, protocols as PR, drift as DR, explain as EX  # noqa

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(ROOT, "configs", "tmcbf.json")))


def out(ds, name):
    d = os.path.join(ROOT, "results", ds); os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def log(ds, msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    open(out(ds, "audit_log.txt"), "a").write(line + "\n")


# ------------------------------------------------------------------ data
_CACHE = {}


def load(ds, freq=None):
    c = CFG[ds]; freq = freq or c["freq"]
    key = (ds, freq)
    if key in _CACHE:
        return _CACHE[key]
    if ds == "kronodroid":
        X, meta, groups, lg = D.load_kronodroid(c["path"], c["min_year"], c["max_year"])
    else:
        X, meta, groups, lg = D.load_brazilian_pe(c["path"], c["min_year"], c["max_year"])
    per = D.assign_periods(meta.timestamp_utc, freq).values
    start = c["start_period"][freq]
    keep = per >= start
    X, meta, per = X[keep].reset_index(drop=True), meta[keep].reset_index(drop=True), per[keep]
    lg["after_start_period_filter"] = int(keep.sum())
    allp = sorted(set(per))
    n_anchor = c["n_anchor"][freq]
    # test periods need enough samples of both classes to evaluate (min_per_class)
    cnt = pd.crosstab(per, meta.label)
    ok = [p for p in allp[n_anchor:] if cnt.loc[p].get(0, 0) >= c["min_per_class"] and cnt.loc[p].get(1, 0) >= c["min_per_class"]]
    gidx = {g: [X.columns.get_loc(f) for f in fs] for g, fs in groups.items()}
    r = dict(X=X, meta=meta, per=per, allp=allp, n_anchor=n_anchor, tests=ok, groups=groups, gidx=gidx, log=lg, freq=freq)
    _CACHE[key] = r
    return r


def months_after(train_end_period, test_period, freq):
    def end(p):
        if freq == "H":
            y, h = int(p[:4]), int(p[-1]); return pd.Timestamp(year=y, month=6 if h == 1 else 12, day=28)
        if freq == "Q":
            y, q = int(p[:4]), int(p[-1]); return pd.Timestamp(year=y, month=3 * q, day=28)
        if freq == "Y":
            return pd.Timestamp(year=int(p), month=12, day=28)
    def mid(p):
        e = end(p); span = {"H": 3, "Q": 1.5, "Y": 6}[freq]
        return e - pd.DateOffset(months=int(span))
    return (mid(test_period) - end(train_end_period)).days / 30.44


def make_splits(R, protocol, W=None):
    """Splits restricted to evaluable test periods; a split whose training window lacks a class is skipped."""
    allp, n = R["allp"], R["n_anchor"]
    res = []
    for tr, tp in PR.splits(allp, n, protocol, W):
        if tp not in R["tests"]:
            continue
        mtr = np.isin(R["per"], tr); mte = R["per"] == tp
        if R["meta"].label[mtr].nunique() < 2:
            continue
        assert PR.check_c1(R["meta"].timestamp_utc[mtr], R["meta"].timestamp_utc[mte])
        res.append((tr, tp, mtr, mte))
    return res


# ------------------------------------------------------------------ stages
def stage_prepare(ds):
    R = load(ds)
    h = D.split_manifest(R["meta"], pd.Series(R["per"]), out(ds, "split_manifest.csv"))
    cnt = pd.crosstab(pd.Series(R["per"], name="period"), R["meta"].label.rename("label"))
    cnt.columns = ["benign", "malware"]; cnt["role"] = ["anchor" if p in R["allp"][:R["n_anchor"]] else
                                                        ("test" if p in R["tests"] else "train-only") for p in cnt.index]
    cnt.to_csv(out(ds, "period_counts.csv"))
    info = dict(R["log"], manifest_sha256=h, n_features=R["X"].shape[1], groups={g: len(v) for g, v in R["groups"].items()},
                periods=R["allp"], anchor=R["allp"][:R["n_anchor"]], tests=R["tests"], python=platform.python_version())
    json.dump(info, open(out(ds, "dataset_info.json"), "w"), indent=1, default=str)
    log(ds, f"prepared: {info['after_dedup']} samples, {info['n_features']} features, {len(R['tests'])} test periods")


def stage_tune(ds):
    R = load(ds); X, y, per = R["X"].values, R["meta"].label.values, R["per"]
    A = R["allp"][:R["n_anchor"]]
    tr, va = np.isin(per, A[:-1]), per == A[-1]
    best = {}
    rows = []
    for name, grid in M.GRIDS.items():
        sc = []
        for hp in grid:
            m = M.build(name, 0, **hp).fit(X[tr], y[tr])
            s, yh = M.scores(m, X[va]); e = MT.evaluate(y[va], s, yh, CFG["pi"])
            sc.append(e["pr_auc"]); rows.append(dict(model=name, **hp, val_pr_auc=e["pr_auc"], val_roc_auc=e["roc_auc"]))
        best[name] = grid[int(np.argmax(sc))]
    best["Majority"] = {}
    pd.DataFrame(rows).to_csv(out(ds, "tuning.csv"), index=False)
    json.dump(best, open(out(ds, "best_hparams.json"), "w"), indent=1)
    log(ds, f"tuned on validation period {A[-1]}: {best}")


def hparams(ds):
    return json.load(open(out(ds, "best_hparams.json")))


def run_grid(ds, protocols, models, seeds, fname, R=None, feat_idx=None, tag=None):
    R = R or load(ds); X, y = R["X"].values, R["meta"].label.values
    if feat_idx is not None:
        X = X[:, feat_idx]
    path = out(ds, fname)
    done = set()
    if os.path.exists(path):
        old = pd.read_csv(path)
        done = set(zip(old.protocol, old.model, old.seed, old.test_period, old.get("tag", pd.Series([""] * len(old))).fillna("")))
    hp = hparams(ds)
    for (proto, W) in protocols:
        pname = proto if W is None else f"sliding_W{W}"
        sp = make_splits(R, proto, W)
        for seed in seeds:
            for name in models:
                if all((pname, name, seed, tp, tag or "") in done for _, tp, _, _ in sp):
                    continue
                rows = []
                fitted = None
                for tr, tp, mtr, mte in sp:
                    t0 = time.time()
                    if proto == "fixed" and fitted is not None:
                        m, ttrain = fitted
                    else:
                        m = M.build(name, seed, **hp[name]).fit(X[mtr], y[mtr]); ttrain = time.time() - t0
                        if proto == "fixed":
                            fitted = (m, ttrain)
                    t1 = time.time(); s, yh = M.scores(m, X[mte]); tinf = time.time() - t1
                    e = MT.evaluate(y[mte], s, yh, CFG["pi"])
                    rows.append(dict(protocol=pname, model=name, seed=seed, test_period=tp, train_periods=f"{tr[0]}..{tr[-1]}",
                                     n_train=int(mtr.sum()), train_mal_frac=float(y[mtr].mean()),
                                     months_since_train=months_after(tr[-1], tp, R["freq"]),
                                     train_time_s=ttrain if (proto != "fixed" or tp == sp[0][1]) else 0.0,
                                     infer_time_s=tinf, tag=tag or "", **e))
                pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
                log(ds, f"{fname}: {pname} {name} seed={seed} done ({len(rows)} periods)")


def stage_main(ds):
    c = CFG[ds]
    run_grid(ds, [("fixed", None), ("expanding", None), ("sliding", c["W_main"])],
             list(M.MODEL_FAMILIES), CFG["seeds"], "perf_main.csv")


def stage_wsens(ds):
    run_grid(ds, [("sliding", w) for w in CFG[ds]["W_grid"]], ["LightGBM"], CFG["seeds"], "perf_wsens.csv")


def stage_gran(ds):
    for f in CFG[ds]["gran_freqs"]:
        R = load(ds, f)
        run_grid(ds, [("fixed", None), ("expanding", None)], ["LightGBM"], CFG["seeds"][:3], "perf_gran.csv", R=R, tag=f)


def stage_ablation(ds):
    R = load(ds)
    for g, idx in R["gidx"].items():
        keep = [j for j in range(R["X"].shape[1]) if j not in set(idx)]
        run_grid(ds, [("fixed", None), ("expanding", None)], ["LightGBM"], CFG["seeds"][:3], "perf_ablation.csv",
                 R=R, feat_idx=keep, tag=f"minus_{g}")


def stage_boot(ds):
    R = load(ds); X, y = R["X"].values, R["meta"].label.values; hp = hparams(ds)
    rows = []
    for proto in ["fixed", "expanding"]:
        fitted = None
        for tr, tp, mtr, mte in make_splits(R, proto):
            if proto == "expanding" or fitted is None:
                fitted = M.build("LightGBM", 0, **hp["LightGBM"]).fit(X[mtr], y[mtr])
            s, yh = M.scores(fitted, X[mte])
            for met in ["f1", "roc_auc", "pr_auc"]:
                lo, hi = MT.bootstrap_ci(y[mte], s, yh, met, B=CFG["bootstrap_B"], pi=CFG["pi"])
                rows.append(dict(protocol=proto, test_period=tp, metric=met, value=MT.evaluate(y[mte], s, yh, CFG["pi"])[met], lo=lo, hi=hi))
    pd.DataFrame(rows).to_csv(out(ds, "bootstrap_ci.csv"), index=False)
    log(ds, "bootstrap CIs done")


def stage_drift(ds):
    """Drift between anchor block and each test period + covariate/concept decomposition."""
    R = load(ds); X, y, per = R["X"].values, R["meta"].label.values, R["per"]; hp = hparams(ds)
    A = R["allp"][:R["n_anchor"]]; ma = np.isin(per, A)
    names = list(R["X"].columns)
    base = M.build("LightGBM", 0, **hp["LightGBM"]).fit(X[ma], y[ma])
    rows, featrows = [], []
    for tp in R["tests"]:
        mt = per == tp
        agg, arr = DR.feature_drift(X[ma], X[mt], R["gidx"])
        row = dict(test_period=tp)
        for g, (psi, ks, wd) in agg.items():
            row.update({f"psi_{g}": psi, f"ks_{g}": ks, f"wass_{g}": wd})
        row["domain_auc"] = DR.domain_auc(X[ma], X[mt])
        row["domain_auc_benign"] = DR.domain_auc(X[ma & (y == 0)], X[mt & (y == 0)])
        row["domain_auc_malware"] = DR.domain_auc(X[ma & (y == 1)], X[mt & (y == 1)])
        # performance of frozen anchor model
        s, yh = M.scores(base, X[mt]); e = MT.evaluate(y[mt], s, yh, CFG["pi"])
        row.update(anchor_roc_auc=e["roc_auc"], anchor_f1=e["f1"], anchor_pr_auc=e["pr_auc"])
        # covariate-shift correction: importance-weighted anchor model
        w = DR.importance_weights(X[ma], X[mt])
        iw = M.build("LightGBM", 0, **hp["LightGBM"]); iw.fit(X[ma], y[ma], lgbmclassifier__sample_weight=w)
        s2, yh2 = M.scores(iw, X[mt]); e2 = MT.evaluate(y[mt], s2, yh2, CFG["pi"])
        row.update(iw_roc_auc=e2["roc_auc"], iw_f1=e2["f1"], iw_pr_auc=e2["pr_auc"], iw_ess_frac=float(w.sum() ** 2 / (w ** 2).sum() / len(w)))
        # in-period oracle (5-fold CV within the test period): upper reference with access to target labels
        from sklearn.model_selection import StratifiedKFold
        so = np.zeros(mt.sum()); yo = y[mt]; Xo = X[mt]
        for trn, tst in StratifiedKFold(5, shuffle=True, random_state=0).split(Xo, yo):
            mo = M.build("LightGBM", 0, **hp["LightGBM"]).fit(Xo[trn], yo[trn]); so[tst] = M.scores(mo, Xo[tst])[0]
        eo = MT.evaluate(yo, so, (so >= 0.5).astype(int), CFG["pi"])
        row.update(oracle_roc_auc=eo["roc_auc"], oracle_f1=eo["f1"], oracle_pr_auc=eo["pr_auc"])
        # label-conditional check: anchor-model error rate on benign/malware separately
        row.update(anchor_fpr=e["fpr"], anchor_recall=e["recall"])
        rows.append(row)
        for j, nm in enumerate(names):
            featrows.append(dict(test_period=tp, feature=nm, psi=arr[j, 0], ks=arr[j, 1], wass=arr[j, 2]))
        log(ds, f"drift {tp}: domainAUC={row['domain_auc']:.3f} anchorF1={e['f1']:.3f} iwF1={e2['f1']:.3f} oracleF1={eo['f1']:.3f}")
    pd.DataFrame(rows).to_csv(out(ds, "drift.csv"), index=False)
    pd.DataFrame(featrows).to_csv(out(ds, "drift_features.csv"), index=False)


def stage_shap(ds):
    R = load(ds); X, y, per = R["X"].values, R["meta"].label.values, R["per"]; hp = hparams(ds)
    A = R["allp"][:R["n_anchor"]]; ma = np.isin(per, A)
    rows = []
    t0 = time.time()
    base = M.build("LightGBM", 0, **hp["LightGBM"]).fit(X[ma], y[ma])
    ref = EX.profile(base, X[ma]); tref = time.time() - t0
    prof = {"anchor_ref": ref}
    prev_model, prev_tp = None, None
    for tr, tp, mtr, mte in make_splits(R, "expanding"):
        t1 = time.time(); a = EX.profile(base, X[mte]); tsh = time.time() - t1
        tau, rho, ov = EX.rank_stability(ref, a, CFG["shap_topk"])
        row = dict(test_period=tp, frozen_AD=EX.attribution_drift(ref, a), frozen_tau=tau, frozen_rho=rho,
                   frozen_topk_overlap=ov, shap_time_s=tsh)
        m = M.build("LightGBM", 0, **hp["LightGBM"]).fit(X[mtr], y[mtr])
        b = EX.profile(m, X[mte])
        if prev_model is not None:
            bp = EX.profile(prev_model, X[mte])
            tau2, rho2, ov2 = EX.rank_stability(bp, b, CFG["shap_topk"])
            row.update(retrain_AD=EX.attribution_drift(bp, b), retrain_tau=tau2, retrain_rho=rho2, retrain_topk_overlap=ov2)
        prof[f"frozen_{tp}"] = a; prof[f"expanding_{tp}"] = b
        prev_model, prev_tp = m, tp
        rows.append(row)
        log(ds, f"shap {tp}: AD={row['frozen_AD']:.4f} tau={tau:.3f}")
    pd.DataFrame(rows).to_csv(out(ds, "shap_stability.csv"), index=False)
    pd.DataFrame(prof, index=R["X"].columns).to_csv(out(ds, "shap_profiles.csv"))


STAGES = dict(prepare=stage_prepare, tune=stage_tune, main=stage_main, wsens=stage_wsens, gran=stage_gran,
              drift=stage_drift, shap=stage_shap, ablation=stage_ablation, boot=stage_boot)

if __name__ == "__main__":
    ds = sys.argv[1]
    st = sys.argv[2:]
    if st == ["all"]:
        st = list(STAGES)
    for s in st:
        t = time.time(); STAGES[s](ds); log(ds, f"stage {s} finished in {time.time() - t:.1f}s")
