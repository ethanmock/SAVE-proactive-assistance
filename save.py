#!/usr/bin/env python3
"""SAVE decision layer -- the five-rung ladder, shared by all three domains.

This module is domain-agnostic: it contains no dataset IO. Each domain script
(ft_run / casas_run / ac_run) loads its decision points and calls into here.

A decision point is a dict with:
    cluster / ts / split / plen / D / step_conf (<=K_MAX) / feat (point feature
    dict) / step_feat (list of per-step feature dicts).
Reward: r(K) = min(K, D) - c_undo * (K - min(K, D)); K=0 -> 0. D is the
prefix-match depth (labeled per domain by that domain's scale).

The ladder (all rungs that carry a threshold share one preregistered threshold
grid, selected on validation):
  external opponents: flat-K / always / aggconf-gate (all|1 step) /
                      step-conf gate + fixed K (the prior strong opponent)
  rung 1 SAVE-P: c_i>tau leading run, capped
  rung 2 Platt calibration -> product>t
  rung 3 learned gate -> fixed K
  rung 4 direct reward r_hat(K|x), K*=argmax_{K in {0,1,2}}
  rung 5 SAVE-H hazard -> q_hat_k = prod(h_hat_i) > t
Search space (pre-enumerated): LR C in {0.1,1,10}; HistGB (depth,lr,iters) in
{2,3}x{0.05,0.08}x{150,300}; four feature tiers ((1) confidence family
(2) + recurrence/execution semantics (3) + repeatability/context incl. per-step
retrieval-action agreement retr_act (4) + per-cluster calibration); data
augmentation aux (other arms' logged predictions of the same episode, flagged
t3_is_aux) in {on, off}. Rungs 3/4/5 share the feature matrix and augmentation
(fair: the only difference is structure). Hyperparameters within a family are
picked by OOF log-loss; tier/family/augmentation by OOF policy net; ties break to
the simpler option. OOF is always GroupKFold(cluster); inference is only on real
points. CI: cluster bootstrap B=2000, seed=SEED (per-cluster sums, numpy), paired
differences.
"""
import math
from collections import defaultdict

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

K_MAX = 4
CAP = 2
SEED = 20260710
B_BOOT = 2000
TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97]
THRS = [round(0.05 * i, 2) for i in range(1, 20)]
SEARCH_CAP = 250_000
LR_GRID = [0.1, 1.0, 10.0]
GB_GRID = [(d, lr, it) for d in (2, 3) for lr in (0.05, 0.08) for it in (150, 300)]
N_STEP_COLS = 13  # c,i,cprev,cmean,cmin,dc | rep,is_rep,on_page,v_click,v_type,v_scroll | retr_act
TIER_STEP = {1: 6, 2: 12, 3: 13, 4: 13}


def reward(K, D, c_undo):
    if K <= 0:
        return 0.0
    hit = min(K, D)
    return hit - c_undo * (K - hit)


def theta(c_undo):
    return c_undo / (1.0 + c_undo)


def tier_point_keys(feat_keys, tier):
    if tier <= 2:
        return []
    if tier == 3:
        return [k for k in feat_keys if not k.startswith("t4_")]
    return list(feat_keys)


def _step_vec(p, i, pkeys):
    sc = p["step_conf"]
    c = sc[i]
    cprev = sc[i - 1] if i > 0 else c
    pref = sc[: i + 1]
    sf = p["step_feat"][i] if p.get("step_feat") and i < len(p["step_feat"]) else {}
    vb = sf.get("verb", "")
    v = [c, i + 1, cprev, sum(pref) / len(pref), min(pref), c - cprev,
         sf.get("rep_prefix", 0), sf.get("is_rep_prev", 0), sf.get("on_page", -1.0),
         1.0 if vb == "click" else 0.0, 1.0 if vb == "type" else 0.0,
         1.0 if vb == "scroll" else 0.0, sf.get("retr_act", 0.0)]
    v += [p["feat"].get(k, 0.0) for k in pkeys]
    return v


def step_matrix(points, feat_keys, tier, at_risk_only):
    ncol = TIER_STEP[tier]
    pkeys = tier_point_keys(feat_keys, tier)
    rows, ys, groups, index = [], [], [], []
    for pi, p in enumerate(points):
        n = min(p["plen"], K_MAX, len(p["step_conf"]))
        lim = min(p["D"] + 1, n) if at_risk_only else n
        for i in range(lim):
            v = _step_vec(p, i, pkeys)
            rows.append(v[:ncol] + v[N_STEP_COLS:])
            ys.append(1 if p["D"] >= i + 1 else 0)
            groups.append(p["cluster"])
            index.append((pi, i))
    return (np.array(rows, dtype=float), np.array(ys, dtype=int),
            np.array(groups, dtype=object), index)


def point_matrix(points, feat_keys, tier=4):
    pkeys = tier_point_keys(feat_keys, tier)
    ncol = TIER_STEP[tier]
    rows = []
    for p in points:
        v = (_step_vec(p, 0, pkeys) if p["step_conf"]
             else [0.0] * (N_STEP_COLS + len(pkeys)))
        rows.append(v[:ncol] + v[N_STEP_COLS:] + [min(p["plen"], 12)])
    return np.array(rows, dtype=float)


def _clf(spec):
    if spec[0] == "lr":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=5000, C=spec[1]))
    d, lr, it = spec[1:]
    return HistGradientBoostingClassifier(random_state=SEED, max_depth=d,
                                          max_iter=it, learning_rate=lr,
                                          min_samples_leaf=50)


def _reg():
    return HistGradientBoostingRegressor(random_state=SEED, max_depth=3,
                                         max_iter=200, learning_rate=0.08,
                                         min_samples_leaf=50)


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def hazards_to_K(h_list, th, cap=CAP):
    K, q = 0, 1.0
    for h in h_list:
        q *= h
        if q > th and (cap is None or K < cap):
            K += 1
        else:
            break
    return K


def stepfloor_K(sc, tau, cap=CAP):
    K = 0
    for c in sc:
        if c > tau and (cap is None or K < cap):
            K += 1
        else:
            break
    return K


def _logit(c):
    c = min(max(c, 1e-6), 1 - 1e-6)
    return math.log(c / (1 - c))


def _aux_by_cluster(aux):
    d = defaultdict(list)
    for a in aux or []:
        d[a["cluster"]].append(a)
    return d


# ---------------- cross-fit (point-level held-out, all-step prediction) ------

def crossfit_step_probs(val, feat_keys, tier, spec, aux=None, n_splits=5):
    """GroupKFold(cluster): each fold trains on at-risk rows (real + that fold's
    aux), then predicts all-step probabilities on the held-out real points."""
    clusters = np.array([p["cluster"] for p in val], dtype=object)
    uniq = np.unique(clusters)
    auxc = _aux_by_cluster(aux)
    gkf = GroupKFold(n_splits=min(n_splits, len(uniq)))
    h_oof = {}
    ll_y, ll_p = [], []
    pidx = np.arange(len(val))
    for tr_c, te_c in gkf.split(pidx, groups=clusters):
        tr_pts = [val[i] for i in tr_c]
        if auxc:
            tr_cl = {val[i]["cluster"] for i in tr_c}
            for c in tr_cl:
                tr_pts += auxc.get(c, [])
        te_pts = [val[i] for i in te_c]
        Xtr, ytr, _, _ = step_matrix(tr_pts, feat_keys, tier, True)
        m = _clf(spec)
        m.fit(Xtr, ytr)
        Xte, _, _, idx = step_matrix(te_pts, feat_keys, tier, False)
        if not len(Xte):
            continue
        pr = m.predict_proba(Xte)[:, 1]
        per = defaultdict(list)
        for (pl, i), q in zip(idx, pr):
            per[pl].append((i, q))
        for pl, lst in per.items():
            h_oof[int(te_c[pl])] = [q for _, q in sorted(lst)]
        for (pl, i), q in zip(idx, pr):
            p = te_pts[pl]
            if i < min(p["D"] + 1, min(p["plen"], K_MAX, len(p["step_conf"]))):
                ll_y.append(1 if p["D"] >= i + 1 else 0)
                ll_p.append(q)
    return h_oof, logloss(np.array(ll_y), np.array(ll_p))


def _spec_search(points, feat_keys, tier, quick):
    """Within-family hyperparameters by subsampled OOF log-loss. Returns
    {"lr": best_lr_spec, "gb": best_gb_spec}."""
    Xs, ys, gs, _ = step_matrix(points, feat_keys, tier, True)
    if len(ys) > SEARCH_CAP:
        rng = np.random.default_rng(SEED)
        ids = rng.choice(len(ys), size=SEARCH_CAP, replace=False)
        Xs, ys, gs = Xs[ids], ys[ids], gs[ids]
    gkf = GroupKFold(n_splits=min(5, len(np.unique(gs))))
    splits = list(gkf.split(Xs, ys, gs))
    out = {}
    fams = {"lr": [("lr", C) for C in LR_GRID],
            "gb": [("gb", d, lr, it) for d, lr, it in GB_GRID]}
    if quick:
        fams = {"lr": [("lr", 1.0)], "gb": [("gb", 3, 0.08, 300), ("gb", 2, 0.05, 150)]}
    for fam, specs in fams.items():
        best, bll = None, 1e9
        for spec in specs:
            oof = np.full(len(ys), np.nan)
            for tr, te in splits:
                m = _clf(spec)
                m.fit(Xs[tr], ys[tr])
                oof[te] = m.predict_proba(Xs[te])[:, 1]
            ll = logloss(ys, oof)
            if ll < bll - 1e-6:
                bll, best = ll, spec
        out[fam] = best
    return out


def select_hazard(val, feat_keys, c_undo, aux=None, quick=False):
    """Full combination tier x family x augmentation: within-family hyperparams
    by log-loss, across combinations by OOF policy net (best threshold on the
    grid per combination). Returns (best_combo dict, h_oof, all_diag)."""
    th0 = theta(c_undo)
    grid = sorted(set(TAUS + [round(th0, 3)]))
    tiers = (2, 4) if quick else (1, 2, 3, 4)
    augs = (False, True) if aux else (False,)
    best = None
    diag = {}
    for tier in tiers:
        specs = _spec_search(val + (aux or []), feat_keys, tier, quick)
        for fam in ("lr", "gb"):
            for aug in augs:
                h_oof, ll = crossfit_step_probs(val, feat_keys, tier, specs[fam],
                                                aux if aug else None)
                bt, bn = None, -1e9
                for t in grid:
                    Ks = [hazards_to_K(h_oof.get(i, []), t) for i in range(len(val))]
                    nets, _ = evaluate(val, Ks, c_undo)
                    if nets.mean() > bn:
                        bn, bt = float(nets.mean()), t
                key = f"tier{tier}_{fam}_aug{int(aug)}"
                diag[key] = {"logloss": round(ll, 4), "t": bt, "val_net": round(bn, 4)}
                cand = {"tier": tier, "fam": fam, "aug": aug, "spec": list(specs[fam]),
                        "t": bt, "val_net": round(bn, 4), "logloss": round(ll, 4)}
                # tie tolerance 1e-4, break to simpler (earlier is simpler:
                # ascending tier / lr before gb / aug off before on)
                if best is None or cand["val_net"] > best[0]["val_net"] + 1e-4:
                    best = (cand, h_oof)
    return best[0], best[1], diag


# ---------------- evaluation / bootstrap ----------------

def evaluate(points, Ks, c_undo):
    nets = np.array([reward(K, p["D"], c_undo) for K, p in zip(Ks, points)])
    act = float(np.mean([1.0 if K > 0 else 0.0 for K in Ks])) if len(Ks) else 0.0
    return nets, act


def cluster_bootstrap(points, nets_by, B=B_BOOT, seed=SEED):
    clusters = sorted({p["cluster"] for p in points})
    cidx = {c: i for i, c in enumerate(clusters)}
    names = list(nets_by)
    S = np.zeros((len(clusters), len(names)))
    N = np.zeros(len(clusters))
    for j, p in enumerate(points):
        i = cidx[p["cluster"]]
        N[i] += 1
        for k, name in enumerate(names):
            S[i, k] += nets_by[name][j]
    rng = np.random.default_rng(seed)
    draws_idx = rng.integers(0, len(clusters), size=(B, len(clusters)))
    sums = S[draws_idx].sum(axis=1)
    cnts = N[draws_idx].sum(axis=1)[:, None]
    means = sums / cnts
    cis, draws = {}, {}
    for k, name in enumerate(names):
        d = np.sort(means[:, k])
        cis[name] = (float(np.mean(nets_by[name])),
                     float(d[int(0.025 * B)]), float(d[int(0.975 * B)]))
        draws[name] = means[:, k]
    return cis, draws


def diff_ci(draws, nets_by, a, b):
    d = np.sort(draws[a] - draws[b])
    B = len(d)
    return (float(np.mean(nets_by[a]) - np.mean(nets_by[b])),
            float(d[int(0.025 * B)]), float(d[int(0.975 * B)]))


# ================= domain-level orchestration =================

def _systematic_sub(points, frac):
    """Cluster-stratified systematic subsample (deterministic, keeps the time
    series uniform)."""
    if not frac or frac >= 1.0:
        return points
    step = max(1, int(round(1.0 / frac)))
    byc = defaultdict(list)
    for p in points:
        byc[p["cluster"]].append(p)
    out = []
    for c in sorted(byc):
        out += byc[c][::step]
    return out


def run_validation(val, feat_keys, c_undo, aux=None, quick=False, select_frac=None):
    th0 = theta(c_undo)
    grid = sorted(set(TAUS + [round(th0, 3)]))
    cfg = {"c_undo": c_undo, "theta": th0, "n_val": len(val)}

    val_sel = _systematic_sub(val, select_frac)
    aux_sel = _systematic_sub(aux, select_frac) if aux else None
    combo, h_oof, diag = select_hazard(val_sel, feat_keys, c_undo, aux_sel, quick)
    cfg["save_h"] = combo
    cfg["save_h_diag"] = diag
    cfg["select_frac"] = select_frac
    if val_sel is not val:
        # re-cross-fit the selected combination on the full val (threshold and
        # the honest val estimate are fixed on the full set)
        h_oof, ll = crossfit_step_probs(val, feat_keys, combo["tier"],
                                        tuple(combo["spec"]),
                                        aux if combo.get("aug") else None)
        bt, bn = None, -1e9
        for t in grid:
            Ks = [hazards_to_K(h_oof.get(i, []), t) for i in range(len(val))]
            nets, _ = evaluate(val, Ks, c_undo)
            if nets.mean() > bn:
                bn, bt = float(nets.mean()), t
        combo["t"], combo["val_net"], combo["logloss"] = bt, round(bn, 4), round(ll, 4)

    curve = []
    for t in grid:
        Ks = [hazards_to_K(h_oof.get(i, []), t) for i in range(len(val))]
        nets, _ = evaluate(val, Ks, c_undo)
        curve.append([t, round(float(nets.mean()), 4)])
    cfg["h2_curve"] = curve

    bs = (-1e9, None)
    for tau in grid:
        Ks = [stepfloor_K(p["step_conf"], tau) for p in val]
        nets, _ = evaluate(val, Ks, c_undo)
        if nets.mean() > bs[0]:
            bs = (float(nets.mean()), tau)
    cfg["save_p"] = {"tau": bs[1], "val_net": round(bs[0], 4)}

    # rung 2 Platt (single feature logit(c), calibration-only rung)
    Xs, ys, _, _ = step_matrix(val, feat_keys, 1, True)
    lg = np.array([[_logit(c)] for c in Xs[:, 0]])
    pl = LogisticRegression(max_iter=5000)
    pl.fit(lg, ys)
    a = float(pl.coef_[0][0])
    b = float(pl.intercept_[0])
    cfg["platt"] = {"a": round(a, 4), "b": round(b, 4)}

    def platt_h(p):
        return [1 / (1 + math.exp(-(a * _logit(c) + b))) for c in p["step_conf"][:K_MAX]]
    bs = (-1e9, None)
    for t in grid:
        Ks = [hazards_to_K(platt_h(p), t) for p in val]
        nets, _ = evaluate(val, Ks, c_undo)
        if nets.mean() > bs[0]:
            bs = (float(nets.mean()), t)
    cfg["platt"]["t"] = bs[1]
    cfg["platt"]["val_net"] = round(bs[0], 4)

    # rung 3 gate / rung 4 direct reward (tier-4 point matrix; training includes
    # aux, OOF evaluation only on real points)
    train_pts = val + (aux or [])
    Xp_tr = point_matrix(train_pts, feat_keys)
    Xp = point_matrix(val, feat_keys)
    yp_tr = np.array([1 if p["D"] >= 1 else 0 for p in train_pts])
    clusters = np.array([p["cluster"] for p in val], dtype=object)
    auxc = _aux_by_cluster(aux)
    gkf = GroupKFold(n_splits=min(5, len(np.unique(clusters))))
    oof_g = {k: np.full(len(val), np.nan) for k in ("lr", "gbdt")}
    oof_r = {K: np.full(len(val), np.nan) for K in (1, 2)}
    for tr, te in gkf.split(np.arange(len(val)), groups=clusters):
        tr_pts = [val[i] for i in tr]
        tr_cl = {p["cluster"] for p in tr_pts}
        for c in tr_cl:
            tr_pts += auxc.get(c, [])
        Xtr = point_matrix(tr_pts, feat_keys)
        ytr = np.array([1 if p["D"] >= 1 else 0 for p in tr_pts])
        for k, spec in (("lr", ("lr", 1.0)), ("gbdt", ("gb", 3, 0.08, 200))):
            m = _clf(spec)
            m.fit(Xtr, ytr)
            oof_g[k][te] = m.predict_proba(Xp[te])[:, 1]
        for K in (1, 2):
            yr = np.array([reward(K, p["D"], c_undo) for p in tr_pts])
            m = _reg()
            m.fit(Xtr, yr)
            oof_r[K][te] = m.predict(Xp[te])
    yp = np.array([1 if p["D"] >= 1 else 0 for p in val])
    llg = {k: logloss(yp, o) for k, o in oof_g.items()}
    g_kind = min(llg, key=llg.get)
    bg = (-1e9, None, None)
    for thr in THRS:
        for K in (1, 2):
            Ks = [(K if oof_g[g_kind][i] > thr else 0) for i in range(len(val))]
            nets, _ = evaluate(val, Ks, c_undo)
            if nets.mean() > bg[0]:
                bg = (float(nets.mean()), thr, K)
    cfg["gate"] = {"kind": g_kind, "thr": bg[1], "K": bg[2], "val_net": round(bg[0], 4)}
    Ks = [max([(0.0, 0)] + [(oof_r[K][i], K) for K in (1, 2)])[1] for i in range(len(val))]
    nets, _ = evaluate(val, Ks, c_undo)
    cfg["direct_reward"] = {"val_net": round(float(nets.mean()), 4)}

    # external opponents
    ext = {}
    for K in (1, 2, 3):
        Ks = [min(K, p["plen"]) for p in val]
        nets, _ = evaluate(val, Ks, c_undo)
        ext[f"flat{K}"] = {"val_net": round(float(nets.mean()), 4)}
    Ks = [min(p["plen"], 12) for p in val]
    nets, _ = evaluate(val, Ks, c_undo)
    ext["always"] = {"val_net": round(float(nets.mean()), 4)}
    for mode in ("aggconf_full", "aggconf_1"):
        bs = (-1e9, None)
        for tau in grid:
            Ks = [((min(p["plen"], 12) if mode == "aggconf_full" else 1)
                   if p["feat"].get("t3_conf", 0) > tau else 0) for p in val]
            nets, _ = evaluate(val, Ks, c_undo)
            if nets.mean() > bs[0]:
                bs = (float(nets.mean()), tau)
        ext[mode] = {"tau": bs[1], "val_net": round(bs[0], 4)}
    bs = (-1e9, None, None)
    for tau in grid:
        for K in (1, 2):
            Ks = [(min(K, p["plen"]) if (p["step_conf"] and p["step_conf"][0] > tau) else 0)
                  for p in val]
            nets, _ = evaluate(val, Ks, c_undo)
            if nets.mean() > bs[0]:
                bs = (float(nets.mean()), tau, K)
    ext["strong_gateK"] = {"tau": bs[1], "K": bs[2], "val_net": round(bs[0], 4)}
    cfg["externals"] = ext

    pool = {"save_p": cfg["save_p"]["val_net"], **{k: v["val_net"] for k, v in ext.items()}}
    cfg["best_external"] = max(pool, key=pool.get)
    cfg["best_external_val_net"] = pool[cfg["best_external"]]
    return cfg, h_oof


def validate_thresholds_for_cundo(val, h_oof, c_undo):
    """For P4: the hazard model is frozen; only the threshold / opponent operating
    point are re-selected."""
    th0 = theta(c_undo)
    grid = sorted(set(TAUS + [round(th0, 3)]))
    bs = (-1e9, None)
    for t in grid:
        Ks = [hazards_to_K(h_oof.get(i, []), t) for i in range(len(val))]
        nets, _ = evaluate(val, Ks, c_undo)
        if nets.mean() > bs[0]:
            bs = (float(nets.mean()), t)
    out = {"save_h_t": bs[1], "save_h_val_net": round(bs[0], 4)}
    pool, params = {}, {}
    bsv = (-1e9, None)
    for tau in grid:
        Ks = [stepfloor_K(p["step_conf"], tau) for p in val]
        nets, _ = evaluate(val, Ks, c_undo)
        if nets.mean() > bsv[0]:
            bsv = (float(nets.mean()), tau)
    pool["save_p"], params["save_p"] = bsv[0], {"tau": bsv[1]}
    for K in (1, 2, 3):
        Ks = [min(K, p["plen"]) for p in val]
        nets, _ = evaluate(val, Ks, c_undo)
        pool[f"flat{K}"], params[f"flat{K}"] = float(nets.mean()), {}
    Ks = [min(p["plen"], 12) for p in val]
    nets, _ = evaluate(val, Ks, c_undo)
    pool["always"], params["always"] = float(nets.mean()), {}
    for mode in ("aggconf_full", "aggconf_1"):
        bsv = (-1e9, None)
        for tau in grid:
            Ks = [((min(p["plen"], 12) if mode == "aggconf_full" else 1)
                   if p["feat"].get("t3_conf", 0) > tau else 0) for p in val]
            nets, _ = evaluate(val, Ks, c_undo)
            if nets.mean() > bsv[0]:
                bsv = (float(nets.mean()), tau)
        pool[mode], params[mode] = bsv[0], {"tau": bsv[1]}
    bsv = (-1e9, None, None)
    for tau in grid:
        for K in (1, 2):
            Ks = [(min(K, p["plen"]) if (p["step_conf"] and p["step_conf"][0] > tau) else 0)
                  for p in val]
            nets, _ = evaluate(val, Ks, c_undo)
            if nets.mean() > bsv[0]:
                bsv = (float(nets.mean()), tau, K)
    pool["strong_gateK"], params["strong_gateK"] = bsv[0], {"tau": bsv[1], "K": bsv[2]}
    best = max(pool, key=pool.get)
    out["best_external"] = best
    out["best_external_params"] = params[best]
    out["best_external_val_net"] = round(pool[best], 4)
    return out


def external_K(test, name, params):
    if name == "save_p":
        return [stepfloor_K(p["step_conf"], params["tau"]) for p in test]
    if name.startswith("flat"):
        K = int(name[-1])
        return [min(K, p["plen"]) for p in test]
    if name == "always":
        return [min(p["plen"], 12) for p in test]
    if name == "aggconf_full":
        return [(min(p["plen"], 12) if p["feat"].get("t3_conf", 0) > params["tau"] else 0)
                for p in test]
    if name == "aggconf_1":
        return [(1 if p["feat"].get("t3_conf", 0) > params["tau"] else 0) for p in test]
    if name == "strong_gateK":
        return [(min(params["K"], p["plen"])
                 if (p["step_conf"] and p["step_conf"][0] > params["tau"]) else 0)
                for p in test]
    raise ValueError(name)


def frozen_policies(val, test, feat_keys, cfg, c_undo, aux=None):
    tier, spec = cfg["save_h"]["tier"], tuple(cfg["save_h"]["spec"])
    train_pts = val + (aux or [] if cfg["save_h"].get("aug") else [])
    Xtr, ytr, _, _ = step_matrix(train_pts, feat_keys, tier, True)
    m_hz = _clf(spec)
    m_hz.fit(Xtr, ytr)
    Xte, _, _, idx = step_matrix(test, feat_keys, tier, False)
    pr = m_hz.predict_proba(Xte)[:, 1] if len(Xte) else np.array([])
    h_te = defaultdict(list)
    for (pi, i), q in zip(idx, pr):
        h_te[pi].append((i, q))
    h_te = {pi: [q for _, q in sorted(v)] for pi, v in h_te.items()}

    a, b = cfg["platt"]["a"], cfg["platt"]["b"]

    def platt_h(p):
        return [1 / (1 + math.exp(-(a * _logit(c) + b))) for c in p["step_conf"][:K_MAX]]

    train_pts34 = val + (aux or [])
    Xp_tr = point_matrix(train_pts34, feat_keys)
    yp = np.array([1 if p["D"] >= 1 else 0 for p in train_pts34])
    m_gate = _clf(("lr", 1.0) if cfg["gate"]["kind"] == "lr" else ("gb", 3, 0.08, 200))
    m_gate.fit(Xp_tr, yp)
    Xp_te = point_matrix(test, feat_keys)
    g_te = m_gate.predict_proba(Xp_te)[:, 1]
    r_te = {}
    for K in (1, 2):
        yr = np.array([reward(K, p["D"], c_undo) for p in train_pts34])
        m = _reg()
        m.fit(Xp_tr, yr)
        r_te[K] = m.predict(Xp_te)

    ext = cfg["externals"]
    out = {
        "_h_te": h_te,
        "save_h": [hazards_to_K(h_te.get(i, []), cfg["save_h"]["t"])
                   for i in range(len(test))],
        "save_h_uncap": [hazards_to_K(h_te.get(i, []), cfg["save_h"]["t"], cap=K_MAX)
                         for i in range(len(test))],
        "save_p": external_K(test, "save_p", {"tau": cfg["save_p"]["tau"]}),
        "platt_product": [hazards_to_K(platt_h(p), cfg["platt"]["t"]) for p in test],
        "gate_fixedK": [(cfg["gate"]["K"] if g_te[i] > cfg["gate"]["thr"] else 0)
                        for i in range(len(test))],
        "direct_reward": [max([(0.0, 0)] + [(r_te[K][i], K) for K in (1, 2)])[1]
                          for i in range(len(test))],
        "flat1": external_K(test, "flat1", {}),
        "flat2": external_K(test, "flat2", {}),
        "flat3": external_K(test, "flat3", {}),
        "always": external_K(test, "always", {}),
        "aggconf_full": external_K(test, "aggconf_full", ext["aggconf_full"]),
        "aggconf_1": external_K(test, "aggconf_1", ext["aggconf_1"]),
        "strong_gateK": external_K(test, "strong_gateK", ext["strong_gateK"]),
        "oracle": [min(p["D"], CAP) for p in test],
    }
    return out


GATE_POLICIES = ["save_p", "platt_product", "gate_fixedK", "direct_reward",
                 "flat1", "flat2", "flat3", "always",
                 "aggconf_full", "aggconf_1", "strong_gateK"]


def frozen_outputs(test, Ks_by, h_te, p4_cfgs, extra_fields=()):
    """Per-point artifacts (for annotation sampling / recomputation; nets are
    recoverable from K+D) plus the uncapped report item."""
    dump = []
    for i, p in enumerate(test):
        row = {"i": i, "cluster": str(p["cluster"]), "ts": str(p.get("ts")),
               "D": p["D"], "plen": p["plen"]}
        for f in extra_fields:
            row[f] = p.get(f)
        row["Ks"] = {m: int(Ks[i]) for m, Ks in Ks_by.items()}
        row["h"] = [round(float(x), 4) for x in h_te.get(i, [])]
        dump.append(row)
    rep = {}
    for c_str, pc in (p4_cfgs or {}).items():
        c = float(c_str)
        Ku = [hazards_to_K(h_te.get(i, []), pc["save_h_t"], cap=K_MAX)
              for i in range(len(test))]
        Kc = [hazards_to_K(h_te.get(i, []), pc["save_h_t"]) for i in range(len(test))]
        nu, _ = evaluate(test, Ku, c)
        nc, _ = evaluate(test, Kc, c)
        rep[f"save_h_c{c_str}"] = {"uncapped": round(float(nu.mean()), 4),
                                   "capped": round(float(nc.mean()), 4)}
    return dump, rep


def run_frozen_test(val, test, feat_keys, cfg, c_undo, p4_cfgs=None, aux=None):
    Ks_by = frozen_policies(val, test, feat_keys, cfg, c_undo, aux)
    h_te = Ks_by.pop("_h_te")
    nets_by, act_by = {}, {}
    for name, Ks in Ks_by.items():
        nets, act = evaluate(test, Ks, c_undo)
        nets_by[name] = nets
        act_by[name] = act
    cis, draws = cluster_bootstrap(test, nets_by)
    tbl = {k: {"net": round(v[0], 4), "ci": [round(v[1], 4), round(v[2], 4)],
               "act": round(act_by[k], 3)} for k, v in cis.items()}
    bext = cfg["best_external"]
    p1 = cis["save_h"][1] > 0
    d2 = diff_ci(draws, nets_by, "save_h", bext)
    p2 = d2[1] > 0
    p2b = all(cis["save_h"][0] >= cis[m][0] - 1e-9 for m in GATE_POLICIES)
    p3_pairs = {m: diff_ci(draws, nets_by, "save_h", m)
                for m in ("platt_product", "gate_fixedK", "direct_reward")}
    p3 = all(v[0] >= 0 or v[2] > 0 for v in p3_pairs.values())
    gates = {"P1": bool(p1), "P2": bool(p2), "P2b": bool(p2b), "P3": bool(p3),
             "P2_vs": bext, "P2_diff": [round(x, 4) for x in d2],
             "P3_diffs": {m: [round(x, 4) for x in v] for m, v in p3_pairs.items()}}
    if p4_cfgs:
        p4, ok = {}, True
        for c_str, pc in p4_cfgs.items():
            c = float(c_str)
            Ks_h = [hazards_to_K(h_te.get(i, []), pc["save_h_t"]) for i in range(len(test))]
            Ks_o = external_K(test, pc["best_external"], pc["best_external_params"])
            nh, _ = evaluate(test, Ks_h, c)
            no, _ = evaluate(test, Ks_o, c)
            d = float(nh.mean() - no.mean())
            p4[c_str] = {"diff": round(d, 4), "vs": pc["best_external"],
                         "save_h": round(float(nh.mean()), 4),
                         "opp": round(float(no.mean()), 4)}
            ok = ok and d >= 0
        ok = ok and d2[0] >= 0  # c_undo=1 main-table diff must also be >= 0
        gates["P4"] = bool(ok)
        gates["P4_detail"] = p4
    gates["TIER1"] = bool(gates["P1"] and gates["P2"] and gates["P2b"] and gates["P3"]
                          and gates.get("P4", True))
    gates["TIER2"] = bool(gates["P1"] and gates["P2b"] and gates["P3"]
                          and gates.get("P4", True))
    # secondary endpoint: flips positive over every external opponent
    ext_pols = ["save_p", "flat1", "flat2", "flat3", "always",
                "aggconf_full", "aggconf_1", "strong_gateK"]
    gates["EXTERNAL_FLIP"] = bool(
        gates["P1"] and gates["P3"]
        and all(cis["save_h"][0] >= cis[m][0] - 1e-9 for m in ext_pols))
    return tbl, gates, nets_by, Ks_by, h_te
